import json
import logging
import multiprocessing as mp
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import litellm
from litellm.types.utils import ModelResponse
from pydantic import BaseModel, Field

from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    extract_textual_command_candidates,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from minisweagent.models.utils.anthropic_utils import _reorder_anthropic_thinking_blocks
from minisweagent.models.utils.cache_control import set_cache_control
from minisweagent.models.utils.deadline_tool_fusion import build_deadline_preserving_fused_bash_command
from minisweagent.models.utils.message_sanitization import is_internal_control_message, strip_message_metadata
from minisweagent.models.utils.openai_multimodal import expand_multimodal_content
from minisweagent.models.utils.retry import retry

logger = logging.getLogger("litellm_model")


IMAGE_BLOCK_CHARS = 6000  # roughly the text-equivalent context cost of one screenshot

class TransientModelRequestError(RuntimeError):
    """Temporary upstream/model request failure that should be retried."""


class PermanentModelRequestError(RuntimeError):
    """Non-retryable upstream/model request failure."""


class ContentPolicyModelRequestError(PermanentModelRequestError):
    """Non-recoverable provider policy or invalid-prompt rejection."""


class ProviderOutputFilteredError(ContentPolicyModelRequestError):
    """Provider generated no usable output and permits bounded continuation."""


def _default_timeout_backend() -> Literal["thread", "process"]:
    configured = os.getenv("MSWEA_MODEL_TIMEOUT_BACKEND", "").lower()
    return "process" if configured in {"process", "subprocess"} else "thread"


def _default_internal_retry_attempts() -> int:
    return int(os.getenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "10"))


def _litellm_query_process_worker(
    output_queue: mp.Queue,
    *,
    model_name: str,
    model_kwargs: dict[str, Any],
    litellm_model_registry: str | None,
    request_timeout_seconds: float,
    messages: list[dict[str, Any]],
    kwargs: dict[str, Any],
) -> None:
    """Run one LiteLLM request in a child process so the parent can hard-timeout it."""
    try:
        if litellm_model_registry and Path(litellm_model_registry).is_file():
            litellm.utils.register_model(json.loads(Path(litellm_model_registry).read_text()))
        all_kwargs = model_kwargs | kwargs
        all_kwargs.setdefault("custom_llm_provider", "openai")
        all_kwargs.setdefault("timeout", request_timeout_seconds)
        response = litellm.completion(
            model=model_name,
            messages=messages,
            tools=[BASH_TOOL],
            **all_kwargs,
        )
        output_queue.put(("ok", response.model_dump()))
    except BaseException as exc:  # noqa: BLE001
        output_queue.put(("error", exc.__class__.__module__, exc.__class__.__name__, str(exc)))


class LitellmModelConfig(BaseModel):
    model_name: str
    """Model name. Highly recommended to include the provider in the model name, e.g., `anthropic/claude-sonnet-4-5-20250929`."""
    model_kwargs: dict[str, Any] = {}
    """Additional arguments passed to the API."""
    request_timeout_seconds: float = float(os.getenv("MSWEA_MODEL_TIMEOUT_SECONDS", "300"))
    """Per-request timeout passed to LiteLLM so hanging upstream calls fail instead of wedging a worker."""
    timeout_backend: Literal["thread", "process"] = Field(default_factory=_default_timeout_backend)
    """Host timeout implementation. ``process`` can terminate a timed-out provider request."""
    internal_retry_attempts: int = Field(
        default_factory=_default_internal_retry_attempts,
        ge=1,
    )
    """Total attempts inside one model query. Agent-level transient retries remain a separate trajectory step."""
    max_actions_per_response: int = Field(default=0, ge=0)
    """Maximum tool actions executed from one response. Zero preserves the legacy unlimited behavior."""
    fuse_parallel_bash_tool_calls: bool = False
    """Fuse 2-4 valid bash calls into one deadline-bounded environment action when the action limit is one."""
    retry_timeout_multiplier: float = float(os.getenv("MSWEA_MODEL_RETRY_TIMEOUT_MULTIPLIER", "1.0"))
    """Multiplier applied to the request timeout on later retry attempts."""
    retry_timeout_max_seconds: float = float(os.getenv("MSWEA_MODEL_RETRY_TIMEOUT_MAX_SECONDS", "0"))
    """Optional hard cap for retry-expanded request timeouts. Non-positive disables the cap."""
    content_policy_retry_attempts: int = int(os.getenv("MSWEA_CONTENT_POLICY_RETRY_ATTEMPTS", "1"))
    """Additional full-query retries after a provider-side prompt-policy block."""
    content_policy_retry_sleep_seconds: float = float(os.getenv("MSWEA_CONTENT_POLICY_RETRY_SLEEP_SECONDS", "2"))
    """Delay between full-query retries after a provider-side prompt-policy block."""
    max_message_chars: int = int(os.getenv("MSWEA_MODEL_MAX_MESSAGE_CHARS", "120000"))
    """Maximum characters retained in a single outbound message content payload."""
    max_total_message_chars: int = int(os.getenv("MSWEA_MODEL_MAX_TOTAL_MESSAGE_CHARS", "650000"))
    """Maximum total characters retained across outbound message contents."""
    litellm_model_registry: Path | str | None = os.getenv("LITELLM_MODEL_REGISTRY_PATH")
    """Model registry for cost tracking and model metadata. See the local model guide (https://mini-swe-agent.com/latest/models/local_models/) for more details."""
    set_cache_control: Literal["default_end"] | None = None
    """Set explicit cache control markers, for example for Anthropic models"""
    cost_tracking: Literal["default", "ignore_errors"] = os.getenv("MSWEA_COST_TRACKING", "default")
    """Cost tracking mode for this model. Can be "default" or "ignore_errors" (ignore errors/missing cost info)"""
    format_error_template: str = "{{ error }}"
    """Template used when the LM's output is not in the expected format."""
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""
    multimodal_regex: str = ""
    """Regex to extract multimodal content. Empty string disables multimodal processing."""


class LitellmModel:
    abort_exceptions: list[type[Exception]] = [
        litellm.exceptions.UnsupportedParamsError,
        litellm.exceptions.NotFoundError,
        litellm.exceptions.PermissionDeniedError,
        litellm.exceptions.BadRequestError,
        litellm.exceptions.ContentPolicyViolationError,
        litellm.exceptions.ContextWindowExceededError,
        litellm.exceptions.AuthenticationError,
        PermanentModelRequestError,
        KeyboardInterrupt,
    ]

    def __init__(self, *, config_class: Callable = LitellmModelConfig, **kwargs):
        self.config = config_class(**kwargs)
        self._last_tool_fusion_count = 0
        self._last_tool_fusion_original_commands: list[str] = []
        if self.config.litellm_model_registry and Path(self.config.litellm_model_registry).is_file():
            litellm.utils.register_model(json.loads(Path(self.config.litellm_model_registry).read_text()))

    def _query(self, messages: list[dict[str, str]], **kwargs):
        try:
            all_kwargs = self.config.model_kwargs | kwargs

            # Force LiteLLM onto the OpenAI-compatible path for models served behind such an endpoint.
            all_kwargs.setdefault("custom_llm_provider", "openai")
            all_kwargs.setdefault("timeout", self.config.request_timeout_seconds)

            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=[BASH_TOOL],
                **all_kwargs,
            )
        except litellm.exceptions.BadRequestError as e:
            if self._is_provider_output_filter_error(e):
                raise ProviderOutputFilteredError(str(e)) from e
            if self._is_content_policy_error(e):
                raise ContentPolicyModelRequestError(str(e)) from e
            if self._is_retryable_bad_request(e):
                raise TransientModelRequestError(str(e)) from e
            raise
        except litellm.exceptions.AuthenticationError as e:
            if self._is_retryable_authentication_error(e):
                raise TransientModelRequestError(str(e)) from e
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e
        except Exception as e:
            if self._is_provider_output_filter_error(e):
                raise ProviderOutputFilteredError(str(e)) from e
            if self._is_content_policy_error(e):
                raise ContentPolicyModelRequestError(str(e)) from e
            if self._is_retryable_request_exception(e):
                raise TransientModelRequestError(str(e)) from e
            raise

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        prepared = [strip_message_metadata(msg) for msg in messages if not is_internal_control_message(msg)]
        prepared = self._bound_messages_for_context(prepared)
        prepared = _reorder_anthropic_thinking_blocks(prepared)
        return set_cache_control(prepared, mode=self.config.set_cache_control)

    def _shorten_text(self, text: str, *, max_chars: int) -> str:
        if max_chars <= 0:
            return ""
        if len(text) <= max_chars:
            return text
        marker = f"\n...[truncated {len(text) - max_chars} chars]...\n"
        keep = max(0, max_chars - len(marker))
        head = keep // 2
        tail = keep - head
        return text[:head].rstrip() + marker + text[-tail:].lstrip()

    def _content_char_len(self, content: Any) -> int:
        if isinstance(content, str):
            return len(content)
        if isinstance(content, list):
            return sum(self._content_char_len(item) for item in content)
        if isinstance(content, dict):
            if content.get("type") == "image_url":
                return IMAGE_BLOCK_CHARS  # base64 payload is not text; count an image as a fixed budget
            return sum(self._content_char_len(value) for value in content.values())
        return len(str(content or ""))

    def _bound_content(self, content: Any, *, max_chars: int) -> Any:
        if max_chars < 0:
            return content
        if max_chars == 0:
            if isinstance(content, list):
                return []
            if isinstance(content, dict):
                bounded = dict(content)
                if "text" in bounded:
                    bounded["text"] = ""
                return bounded
            if isinstance(content, str):
                return ""
            return content
        if isinstance(content, str):
            return self._shorten_text(content, max_chars=max_chars)
        if isinstance(content, list):
            remaining = max_chars
            bounded = []
            for item in content:
                if remaining <= 0:
                    bounded.append({"type": "text", "text": "\n...[additional content blocks truncated]..."})
                    break
                item_len = self._content_char_len(item)
                bounded_item = self._bound_content(item, max_chars=min(item_len, remaining))
                bounded.append(bounded_item)
                remaining -= self._content_char_len(bounded_item)
            return bounded
        if isinstance(content, dict):
            bounded = dict(content)
            if isinstance(bounded.get("text"), str):
                bounded["text"] = self._shorten_text(bounded["text"], max_chars=max_chars)
            return bounded
        return content

    def _bound_messages_for_context(self, messages: list[dict]) -> list[dict]:
        per_message_limit = int(self.config.max_message_chars or 0)
        total_limit = int(self.config.max_total_message_chars or 0)
        if per_message_limit <= 0 and total_limit <= 0:
            return messages

        bounded: list[dict] = []
        for message in messages:
            copied = dict(message)
            if "content" in copied and per_message_limit > 0:
                copied["content"] = self._bound_content(copied.get("content"), max_chars=per_message_limit)
            bounded.append(copied)

        if total_limit <= 0:
            return bounded
        total = sum(self._content_char_len(message.get("content")) for message in bounded)
        if total <= total_limit or len(bounded) <= 2:
            return bounded

        prefix = bounded[:2]
        prefix_chars = sum(self._content_char_len(message.get("content")) for message in prefix)
        marker = {
            "role": "user",
            "content": "[Earlier interaction messages were omitted to fit the model context budget.]",
        }
        marker_chars = self._content_char_len(marker["content"])
        if prefix_chars + marker_chars > total_limit:
            remaining_prefix_budget = max(0, total_limit - marker_chars)
            adjusted_prefix: list[dict] = []
            for index, message in enumerate(prefix):
                remaining_slots = max(1, len(prefix) - index)
                allowed = max(0, remaining_prefix_budget // remaining_slots)
                copied = dict(message)
                copied["content"] = self._bound_content(copied.get("content"), max_chars=allowed)
                adjusted_prefix.append(copied)
                remaining_prefix_budget -= self._content_char_len(copied.get("content"))
            prefix = adjusted_prefix
            prefix_chars = sum(self._content_char_len(message.get("content")) for message in prefix)
        suffix_budget = max(0, total_limit - prefix_chars - marker_chars)
        suffix: list[dict] = []
        suffix_chars = 0
        for message in reversed(bounded[2:]):
            message_chars = self._content_char_len(message.get("content"))
            if suffix and suffix_chars + message_chars > suffix_budget:
                break
            if not suffix and message_chars > suffix_budget and suffix_budget > 0:
                copied = dict(message)
                copied["content"] = self._bound_content(copied.get("content"), max_chars=suffix_budget)
                suffix.append(copied)
                suffix_chars += self._content_char_len(copied.get("content"))
                break
            if suffix_chars + message_chars <= suffix_budget:
                suffix.append(message)
                suffix_chars += message_chars
        suffix.reverse()
        while suffix and suffix[0].get("role") == "tool":
            suffix.pop(0)  # a tool result whose tool call was omitted is rejected by the API
        omitted = len(bounded) - len(prefix) - len(suffix)
        if omitted <= 0:
            return prefix + suffix
        marker["content"] = f"[{omitted} earlier interaction messages omitted to fit the model context budget.]"
        return prefix + [marker] + suffix

    def _effective_request_timeout_seconds(self, attempt_number: int) -> float:
        timeout_seconds = float(self.config.request_timeout_seconds or 0)
        if timeout_seconds <= 0:
            return 0.0

        multiplier = float(self.config.retry_timeout_multiplier or 1.0)
        if attempt_number > 1 and multiplier > 1.0:
            timeout_seconds *= multiplier ** (attempt_number - 1)

        max_timeout_seconds = float(self.config.retry_timeout_max_seconds or 0)
        if max_timeout_seconds > 0:
            timeout_seconds = min(timeout_seconds, max_timeout_seconds)
        return timeout_seconds

    def _query_with_host_timeout(
        self, messages: list[dict[str, str]], *, timeout_seconds: float | None = None, **kwargs
    ):
        timeout_seconds = float(self.config.request_timeout_seconds if timeout_seconds is None else timeout_seconds)
        if timeout_seconds <= 0:
            return self._query(messages, **kwargs)
        if self.config.timeout_backend == "process":
            return self._query_with_process_timeout(messages, timeout_seconds=timeout_seconds, **kwargs)

        result_holder: dict[str, Any] = {}
        error_holder: dict[str, BaseException] = {}

        def _target() -> None:
            try:
                result_holder["response"] = self._query(messages, timeout=timeout_seconds, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                error_holder["error"] = exc

        worker = threading.Thread(target=_target, name="mswea-litellm-query", daemon=True)
        worker.start()
        worker.join(timeout_seconds)

        if worker.is_alive():
            raise TransientModelRequestError(f"Model query exceeded host-side timeout after {int(timeout_seconds)}s")
        if "error" in error_holder:
            raise error_holder["error"]
        return result_holder["response"]

    def _query_with_process_timeout(self, messages: list[dict[str, str]], *, timeout_seconds: float, **kwargs):
        # Executor steps run in a watchdog thread. Forking a multithreaded
        # Python process can inherit locked runtime state, so use spawn there;
        # retain the cheaper fork path for direct/main-thread callers.
        use_fork = (
            threading.current_thread() is threading.main_thread()
            and threading.active_count() == 1
            and "fork" in mp.get_all_start_methods()
        )
        ctx = mp.get_context("fork" if use_fork else "spawn")
        output_queue: mp.Queue = ctx.Queue(maxsize=1)
        process = ctx.Process(
            target=_litellm_query_process_worker,
            kwargs={
                "output_queue": output_queue,
                "model_name": self.config.model_name,
                "model_kwargs": dict(self.config.model_kwargs),
                "litellm_model_registry": (
                    str(self.config.litellm_model_registry) if self.config.litellm_model_registry else None
                ),
                "request_timeout_seconds": timeout_seconds,
                "messages": messages,
                "kwargs": kwargs,
            },
            daemon=True,
        )
        deadline = time.monotonic() + timeout_seconds
        frame: tuple[Any, ...] | None = None
        try:
            process.start()
            # Read while the child is alive. Joining first can deadlock when a
            # ModelResponse exceeds the multiprocessing pipe buffer: the child
            # cannot finish flushing its queue frame until the parent drains it.
            while frame is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransientModelRequestError(
                        f"Model query exceeded process-side timeout after {int(timeout_seconds)}s"
                    )
                try:
                    frame = output_queue.get(timeout=min(0.1, remaining))
                except queue.Empty as exc:
                    if process.is_alive():
                        continue
                    try:
                        frame = output_queue.get(timeout=min(2.0, remaining))
                    except queue.Empty:
                        raise TransientModelRequestError(
                            f"Model query process exited without returning a response (exitcode={process.exitcode})"
                        ) from exc
            process.join(5)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
            output_queue.close()
            output_queue.join_thread()
        status, *payload = frame
        if status == "ok":
            return ModelResponse(**payload[0])
        module_name, class_name, message = payload
        if module_name.startswith("litellm") and class_name in {exc.__name__ for exc in self.abort_exceptions}:
            probe = RuntimeError(message)
            if class_name in {"BadRequestError", "ContentPolicyViolationError"} and self._is_provider_output_filter_error(
                probe
            ):
                raise ProviderOutputFilteredError(message)
            if class_name in {"BadRequestError", "ContentPolicyViolationError"} and self._is_content_policy_error(
                probe
            ):
                raise ContentPolicyModelRequestError(message)
            if class_name == "BadRequestError" and self._is_retryable_bad_request(probe):
                raise TransientModelRequestError(message)
            if class_name == "AuthenticationError" and self._is_retryable_authentication_error(probe):
                raise TransientModelRequestError(message)
            raise PermanentModelRequestError(message)
        raise TransientModelRequestError(message)

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        prepared_messages = self._prepare_messages_for_api(messages)
        remaining_content_policy_retries = max(0, int(self.config.content_policy_retry_attempts or 0))

        while True:
            try:
                for attempt in retry(
                    logger=logger,
                    abort_exceptions=self.abort_exceptions,
                    attempts=self.config.internal_retry_attempts,
                ):
                    with attempt:
                        timeout_seconds = self._effective_request_timeout_seconds(attempt.retry_state.attempt_number)
                        response = self._query_with_host_timeout(
                            prepared_messages,
                            timeout_seconds=timeout_seconds,
                            **kwargs,
                        )
                break
            except Exception as exc:
                if not self._is_content_policy_error(exc) or remaining_content_policy_retries <= 0:
                    raise
                logger.warning(
                    "Retrying provider-blocked prompt for %s (%s retry%s left)",
                    self.config.model_name,
                    remaining_content_policy_retries,
                    "" if remaining_content_policy_retries == 1 else "ies",
                )
                remaining_content_policy_retries -= 1
                sleep_seconds = max(0.0, float(self.config.content_policy_retry_sleep_seconds or 0.0))
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        message = response.choices[0].message.model_dump()
        actions = self._parse_actions(response)
        fused_tool_call_count = int(self._last_tool_fusion_count)
        if fused_tool_call_count:
            tool_calls = list(message.get("tool_calls") or [])
            if not tool_calls:
                raise RuntimeError("Fused tool-call response lost its assistant tool-call envelope")
            fused_call = dict(tool_calls[0])
            fused_function = dict(fused_call.get("function") or {})
            fused_function["name"] = "bash"
            fused_function["arguments"] = json.dumps({"command": actions[0]["command"]})
            fused_call["function"] = fused_function
            message["tool_calls"] = [fused_call]
        message["extra"] = {
            "actions": actions,
            "response": response.model_dump(),
            "tool_call_fusion_applied": fused_tool_call_count > 0,
            "fused_tool_call_count": fused_tool_call_count,
            "fused_original_commands": list(self._last_tool_fusion_original_commands),
            **cost_output,
            "timestamp": time.time(),
        }
        return message

    def _calculate_cost(self, response) -> dict[str, float]:
        try:
            cost = litellm.cost_calculator.completion_cost(response, model=self.config.model_name)
            if cost <= 0.0:
                raise ValueError(f"Cost must be > 0.0, got {cost}")
        except Exception as e:
            cost = 0.0
            if self.config.cost_tracking != "ignore_errors":
                msg = (
                    f"Error calculating cost for model {self.config.model_name}: {e}, perhaps it's not registered? "
                    "You can ignore this issue from your config file with cost_tracking: 'ignore_errors' or "
                    "globally with export MSWEA_COST_TRACKING='ignore_errors'. "
                    "Alternatively check the 'Cost tracking' section in the documentation at "
                    "https://klieret.short.gy/mini-local-models. "
                    " Still stuck? Please open a github issue at https://github.com/SWE-agent/mini-swe-agent/issues/new/choose!"
                )
                logger.critical(msg)
                raise RuntimeError(msg) from e
        return {"cost": cost}

    def _parse_actions(self, response) -> list[dict]:
        """Parse tool calls from the response. Raises FormatError if unknown tool."""
        self._last_tool_fusion_count = 0
        self._last_tool_fusion_original_commands = []
        tool_calls = response.choices[0].message.tool_calls or []
        if not tool_calls:
            content = response.choices[0].message.content or ""
            fallback_candidates = extract_textual_command_candidates(content)
            if len(fallback_candidates) == 1:
                return [{"command": fallback_candidates[0]}]
        if (
            self.config.fuse_parallel_bash_tool_calls
            and self.config.max_actions_per_response == 1
            and 2 <= len(tool_calls) <= 4
        ):
            parsed = parse_toolcall_actions(
                tool_calls,
                format_error_template=self.config.format_error_template,
                max_actions=0,
            )
            commands = [str(action.get("command") or "") for action in parsed]
            fused_command = build_deadline_preserving_fused_bash_command(commands)
            if fused_command:
                self._last_tool_fusion_count = len(commands)
                self._last_tool_fusion_original_commands = list(commands)
                return [{"command": fused_command, "tool_call_id": parsed[0]["tool_call_id"]}]
        return parse_toolcall_actions(
            tool_calls,
            format_error_template=self.config.format_error_template,
            max_actions=self.config.max_actions_per_response,
        )

    def format_message(self, **kwargs) -> dict:
        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into tool result messages."""
        actions = message.get("extra", {}).get("actions", [])
        return format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }

    def _is_retryable_bad_request(self, error: Exception) -> bool:
        return self._contains_transient_marker(error)

    def _is_retryable_authentication_error(self, error: Exception) -> bool:
        if os.getenv("MSWEA_RETRY_AUTH_ENDPOINT_ERRORS", "1") != "1":
            return False
        return self._contains_transient_marker(error) or self._contains_auth_endpoint_marker(error)

    def _is_retryable_request_exception(self, error: Exception) -> bool:
        timeout_types = tuple(
            exc
            for exc in (
                getattr(litellm.exceptions, "APITimeoutError", None),
                getattr(litellm.exceptions, "Timeout", None),
                getattr(litellm.exceptions, "ServiceUnavailableError", None),
                getattr(litellm.exceptions, "APIConnectionError", None),
                getattr(litellm.exceptions, "InternalServerError", None),
            )
            if isinstance(exc, type)
        )
        if timeout_types and isinstance(error, timeout_types):
            return True
        return self._contains_transient_marker(error)

    def _is_content_policy_error(self, error: Exception) -> bool:
        content_policy_error = getattr(litellm.exceptions, "ContentPolicyViolationError", None)
        if isinstance(content_policy_error, type) and isinstance(error, content_policy_error):
            return True
        text = " ".join(
            part.strip()
            for part in [
                str(error),
                getattr(error, "message", ""),
                getattr(getattr(error, "__cause__", None), "args", [""])[0]
                if getattr(error, "__cause__", None)
                else "",
            ]
            if part
        ).lower()
        content_policy_markers = [
            "contentpolicyviolationerror",
            "content policy violation",
            "output blocked by content filtering policy",
            "blocked by content filter",
            "invalid prompt: your prompt was flagged",
            "potentially violating our usage policy",
            "code: invalid_prompt",
            "code': '-4321'",
            '"code": "-4321"',
        ]
        return any(marker in text for marker in content_policy_markers)

    @staticmethod
    def _is_provider_output_filter_error(error: Exception) -> bool:
        text = " ".join(
            part.strip()
            for part in [
                str(error),
                getattr(error, "message", ""),
                getattr(getattr(error, "__cause__", None), "args", [""])[0]
                if getattr(error, "__cause__", None)
                else "",
            ]
            if part
        ).lower()
        return "output blocked by content filtering policy" in text

    def _contains_transient_marker(self, error: Exception) -> bool:
        text = " ".join(
            part.strip()
            for part in [
                str(error),
                getattr(error, "message", ""),
                getattr(getattr(error, "__cause__", None), "args", [""])[0]
                if getattr(error, "__cause__", None)
                else "",
            ]
            if part
        ).lower()
        transient_markers = [
            "connection reset by peer",
            "connection reset",
            "read tcp",
            "server disconnected",
            "remote end closed",
            "upstream connect error",
            "temporarily unavailable",
            "gateway timeout",
            "timed out",
            "timeout",
            "eof",
            "connection refused",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway timeout",
        ]
        return any(marker in text for marker in transient_markers)

    def _contains_auth_endpoint_marker(self, error: Exception) -> bool:
        text = " ".join(
            part.strip()
            for part in [
                str(error),
                getattr(error, "message", ""),
                getattr(getattr(error, "__cause__", None), "args", [""])[0]
                if getattr(error, "__cause__", None)
                else "",
            ]
            if part
        ).lower()
        auth_endpoint_markers = [
            "invalid subscription key or wrong api endpoint",
            "wrong api endpoint",
            "code': '-4399'",
            '"code": "-4399"',
            "code: -4399",
        ]
        return any(marker in text for marker in auth_endpoint_markers)
