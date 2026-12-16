import logging
import os
import platform
import re
import shlex
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from minisweagent.environments.rg_fallback import (
    extract_rg_receipts,
    guard_command_with_rg_fallback,
    new_rg_receipt_nonce,
)
from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge

_TRANSIENT_DOCKER_ERROR_MARKERS = (
    "context deadline exceeded",
    "tls handshake timeout",
    "i/o timeout",
    "temporary failure",
    "connection reset",
    "toomanyrequests",
    "failed commit on ref",
    "commit failed",
    "database is locked",
    "pulling fs layer",
    "download complete",
)

# Serialize registry pulls across worker threads. Parallel implicit pulls against
# Docker Hub have been flaky for large SWE-bench batches.
_DOCKER_PULL_SEMAPHORE = threading.Semaphore(1)


def _shell_command_segments(command: str) -> list[str]:
    segments: list[str] = []
    current: list[str] = []
    quote = ""
    escaped = False
    for char in str(command or ""):
        if escaped:
            current.append(char)
            escaped = False
            continue
        if char == "\\":
            current.append(char)
            escaped = True
            continue
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
            continue
        if char in {";", "&", "|", "\n"}:
            segment = "".join(current).strip()
            if segment:
                segments.append(segment)
            current = []
            continue
        current.append(char)
    segment = "".join(current).strip()
    if segment:
        segments.append(segment)
    return segments


def _shell_command_substitutions(command: str) -> list[str]:
    substitutions: list[str] = []
    text = str(command or "")
    index = 0
    quote = ""
    escaped = False
    while index + 1 < len(text):
        char = text[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if char == "\\":
            escaped = True
            index += 1
            continue
        if quote == "'":
            if char == "'":
                quote = ""
            index += 1
            continue
        if quote == '"':
            if char == '"':
                quote = ""
                index += 1
                continue
        elif char in {"'", '"'}:
            quote = char
            index += 1
            continue

        if char == "$" and text[index + 1] == "(":
            start = index + 2
            cursor = start
            depth = 1
            nested_quote = ""
            nested_escaped = False
            while cursor < len(text) and depth > 0:
                nested_char = text[cursor]
                if nested_escaped:
                    nested_escaped = False
                    cursor += 1
                    continue
                if nested_char == "\\":
                    nested_escaped = True
                    cursor += 1
                    continue
                if nested_quote:
                    if nested_char == nested_quote:
                        nested_quote = ""
                    cursor += 1
                    continue
                if nested_char in {"'", '"'}:
                    nested_quote = nested_char
                    cursor += 1
                    continue
                if nested_char == "$" and cursor + 1 < len(text) and text[cursor + 1] == "(":
                    depth += 1
                    cursor += 2
                    continue
                if nested_char == ")":
                    depth -= 1
                    if depth == 0:
                        break
                cursor += 1
            if depth == 0:
                nested = text[start:cursor].strip()
                if nested:
                    substitutions.append(nested)
                index = cursor + 1
                continue
        index += 1
    return substitutions


def _strip_command_wrappers(tokens: list[str]) -> list[str]:
    tokens = list(tokens)
    while tokens:
        if tokens[0] == "timeout":
            tokens = tokens[1:]
            while tokens and tokens[0].startswith("-"):
                tokens = tokens[1:]
            if tokens:
                tokens = tokens[1:]
            continue
        if tokens[0] == "sudo":
            tokens = tokens[1:]
            while tokens and tokens[0].startswith("-"):
                tokens = tokens[1:]
            continue
        break
    return tokens


def _is_recursive_grep_option(token: str) -> bool:
    if token in {"-r", "-R", "--recursive", "--dereference-recursive"}:
        return True
    if token.startswith("--"):
        return False
    return token.startswith("-") and any(char in token[1:] for char in ("r", "R"))


_INNER_GO_TEST_TIMEOUT_RE = re.compile(
    r"(?P<head>\btimeout\s+(?:(?:-k|--kill-after)\s+\S+\s+)?)(?P<seconds>\d+)"
    r"(?P<rest>\s+(?:env\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*go\s+test\b)"
)


def cap_inner_go_test_timeouts(command: str, outer_timeout: int) -> str:
    """Keep model-supplied `timeout N go test` inside the action timeout."""
    try:
        cap = int(outer_timeout or 0) - 10
    except Exception:
        cap = 0
    if cap <= 0:
        return command
    cap = max(30, cap)

    def replace(match: re.Match[str]) -> str:
        try:
            requested = int(match.group("seconds"))
        except Exception:
            return match.group(0)
        if requested <= cap:
            return match.group(0)
        return f"{match.group('head')}{cap}{match.group('rest')}"

    return _INNER_GO_TEST_TIMEOUT_RE.sub(replace, str(command or ""))


def unbounded_filesystem_search_reason(command: str) -> str:
    """Reject repo-agent commands that recursively search from filesystem root."""
    for nested_command in _shell_command_substitutions(command):
        if nested_reason := unbounded_filesystem_search_reason(nested_command):
            return nested_reason

    for segment in _shell_command_segments(command):
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        tokens = _strip_command_wrappers(tokens)
        if not tokens:
            continue

        if tokens[0] in {"bash", "sh"} and any(token in {"-c", "-lc"} for token in tokens[1:]):
            for index, token in enumerate(tokens[1:], start=1):
                if token in {"-c", "-lc"} and index + 1 < len(tokens):
                    nested_reason = unbounded_filesystem_search_reason(tokens[index + 1])
                    if nested_reason:
                        return nested_reason
                    break

        if tokens[0] == "find" and len(tokens) > 1 and tokens[1] == "/":
            return "Blocked unsafe unbounded search: `find /` scans the whole container. Use `find /app ...`, `rg --files`, or `cd /app && rg ... .` instead."

        if tokens[0] != "grep" or not any(_is_recursive_grep_option(token) for token in tokens[1:]):
            continue
        if "/" in tokens[1:]:
            return "Blocked unsafe unbounded search: recursive `grep ... /` scans the whole container. Use `cd /app && rg ... .` or grep specific repo paths instead."

        broad_root_tokens = {".", "/app", "/testbed", "src", "lib", "packages", "applications", "test", "tests"}
        broad_roots = [token.rstrip("/") or token for token in tokens[1:] if (token.rstrip("/") or token) in broad_root_tokens]
        if broad_roots:
            roots = ", ".join(sorted(set(broad_roots)))
            return (
                "Blocked broad recursive grep over repo root directories "
                f"({roots}). Use `rg -n PATTERN <narrow-path>` or grep a specific file/subdirectory instead."
            )
    return ""


try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback.
    fcntl = None


def _split_env_list(value: str) -> list[str]:
    return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]


@contextmanager
def _serialized_docker_pull(lock_path: str):
    """Serialize registry pulls across both threads and worker processes."""
    with _DOCKER_PULL_SEMAPHORE:
        if fcntl is None:
            yield
            return

        path = Path(lock_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


class DockerEnvironmentConfig(BaseModel):
    image: str
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = {}
    """Environment variables to set in the container."""
    forward_env: list[str] = []
    """Environment variables to forward to the container.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    timeout: int = 30
    """Timeout for executing commands in the container."""
    executable: str = os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker")
    """Path to the docker/container executable."""
    run_args: list[str] = ["--rm"]
    """Additional arguments to pass to the docker/container executable.
    Default is ["--rm"], which removes the container after it exits.
    """
    container_timeout: str = os.getenv("MSWEA_DOCKER_CONTAINER_TIMEOUT", "8h")
    """Max duration to keep container running. Uses the same format as the sleep command."""
    pull_timeout: int = 120
    """Timeout in seconds for pulling images."""
    start_retries: int = 3
    """How often to retry `docker run` when image pulls or registry resolution fail transiently."""
    start_retry_sleep: float = 10.0
    """Seconds to sleep between container start retries."""
    pull_mirror_prefixes: list[str] = _split_env_list(os.getenv("MSWEA_DOCKER_PULL_MIRROR_PREFIXES", ""))
    """Optional registry prefixes to try when pulling Docker Hub images fails.

    Example: MSWEA_DOCKER_PULL_MIRROR_PREFIXES=docker.1ms.run/swebench
    maps docker.io/swebench/foo:tag to docker.1ms.run/swebench/foo:tag and
    tags the pulled image back to the original name.
    """
    prefer_pull_mirrors: bool = os.getenv("MSWEA_DOCKER_PULL_PREFER_MIRROR", "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    """Try configured pull mirrors before Docker Hub instead of only as fallback."""
    pull_lock_path: str = os.getenv("MSWEA_DOCKER_PULL_LOCK", "/tmp/minisweagent-docker-pull.lock")
    """Cross-process lock path used to serialize large registry pulls."""
    interpreter: list[str] = ["bash", "-lc"]
    """Interpreter to use to execute commands. Default is ["bash", "-lc"].
    The actual command will be appended as argument to this. Override this to e.g., modify shell flags
    (e.g., to remove the `-l` flag to disable login shell) or to use python instead of bash to interpret commands.
    """
    install_web_fetch_helper: bool = False
    """If true, install built-in web helper scripts in the container."""
    web_fetch_helper_path: str = "/usr/local/bin/mswea-web-fetch"
    """Destination path for the built-in web fetch helper script."""
    restart_lost_container_once: bool = True
    """Restart and retry once when docker reports that the backing container disappeared."""


class DockerEnvironment:
    def __init__(
        self,
        *,
        config_class: type = DockerEnvironmentConfig,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        """This class executes bash commands in a Docker container using direct docker commands.
        See `DockerEnvironmentConfig` for keyword arguments.
        """
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.container_id: str | None = None
        self._ephemeral_image_tags: list[str] = []
        self.config = config_class(**kwargs)
        self._start_container()

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    @staticmethod
    def _is_transient_docker_error(stderr: str) -> bool:
        lowered = (stderr or "").lower()
        return any(marker in lowered for marker in _TRANSIENT_DOCKER_ERROR_MARKERS)

    def _image_exists_locally(self) -> bool:
        inspect_cmd = [self.config.executable, "image", "inspect", self.config.image]
        try:
            subprocess.run(
                inspect_cmd,
                capture_output=True,
                text=True,
                timeout=min(self.config.pull_timeout, 30),
                check=True,
            )
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def _candidate_pull_refs(self) -> list[str]:
        image = self.config.image
        candidates = [image]
        mirror_candidates: list[str] = []

        if image.startswith("docker.io/swebench/"):
            image_tail = image.removeprefix("docker.io/swebench/")
        elif image.startswith("swebench/"):
            image_tail = image.removeprefix("swebench/")
        else:
            image_tail = ""

        if image_tail:
            for prefix in self.config.pull_mirror_prefixes:
                if not prefix:
                    continue
                mirror_candidates.append(f"{prefix}/{image_tail}")

        ordered = mirror_candidates + candidates if self.config.prefer_pull_mirrors else candidates + mirror_candidates
        deduped: list[str] = []
        for candidate in ordered:
            if candidate not in deduped:
                deduped.append(candidate)
        return deduped

    def _tag_image(self, source: str) -> None:
        if source == self.config.image:
            return
        tag_cmd = [self.config.executable, "tag", source, self.config.image]
        self.logger.debug("Tagging pulled mirror image with command: %s", shlex.join(tag_cmd))
        subprocess.run(
            tag_cmd,
            capture_output=True,
            text=True,
            timeout=min(self.config.pull_timeout, 60),
            check=True,
        )

    def _ensure_image_available(self) -> None:
        if self._image_exists_locally():
            return

        with _serialized_docker_pull(self.config.pull_lock_path):
            if self._image_exists_locally():
                return

            attempts = max(1, self.config.start_retries)
            last_error: Exception | None = None
            saw_transient_error = False
            candidates = self._candidate_pull_refs()

            for attempt in range(1, attempts + 1):
                for candidate in candidates:
                    pull_cmd = [self.config.executable, "pull", candidate]
                    self.logger.debug("Pulling image with command: %s", shlex.join(pull_cmd))
                    try:
                        subprocess.run(
                            pull_cmd,
                            capture_output=True,
                            text=True,
                            timeout=self.config.pull_timeout,
                            check=True,
                        )
                        self._tag_image(candidate)
                        self.logger.info("Pulled image %s via %s", self.config.image, candidate)
                        return
                    except subprocess.TimeoutExpired as exc:
                        last_error = exc
                        saw_transient_error = True
                        self.logger.warning(
                            "Timed out pulling image %s after %ss via %s (attempt %s/%s)",
                            self.config.image,
                            self.config.pull_timeout,
                            candidate,
                            attempt,
                            attempts,
                        )
                    except subprocess.CalledProcessError as exc:
                        last_error = exc
                        stderr = (exc.stderr or exc.stdout or "").strip()
                        is_transient = self._is_transient_docker_error(stderr)
                        saw_transient_error = saw_transient_error or is_transient
                        self.logger.warning(
                            "Failed to pull image %s via %s (attempt %s/%s): %s",
                            self.config.image,
                            candidate,
                            attempt,
                            attempts,
                            stderr or exc,
                        )
                        if not is_transient and candidate == self.config.image and len(candidates) == 1:
                            raise RuntimeError(
                                f"Failed to pull image {self.config.image}: {stderr or exc}"
                            ) from exc

                if attempt < attempts:
                    time.sleep(self.config.start_retry_sleep)

            if isinstance(last_error, subprocess.CalledProcessError):
                stderr = (last_error.stderr or last_error.stdout or "").strip()
                if saw_transient_error or self._is_transient_docker_error(stderr):
                    raise RuntimeError(
                        f"Registry/network error while pulling image {self.config.image} after {attempts} attempts "
                        f"from candidates {candidates}: "
                        f"{stderr or last_error}"
                    ) from last_error
                raise RuntimeError(
                    f"Failed to pull image {self.config.image} after {attempts} attempts from candidates {candidates}: "
                    f"{stderr or last_error}"
                ) from last_error
            if isinstance(last_error, subprocess.TimeoutExpired):
                raise RuntimeError(
                    f"Timed out pulling image {self.config.image} after {attempts} attempts from candidates {candidates}"
                ) from last_error
            raise RuntimeError(f"Failed to pull image {self.config.image}")

    def _start_container(self):
        """Start the Docker container and return the container ID."""
        attempts = max(1, self.config.start_retries)
        last_error: Exception | None = None

        self._ensure_image_available()

        for attempt in range(1, attempts + 1):
            container_name = f"minisweagent-{uuid.uuid4().hex[:8]}"
            cmd = [
                self.config.executable,
                "run",
                "-d",
                "--name",
                container_name,
                "-w",
                self.config.cwd,
                *self.config.run_args,
                self.config.image,
                "sleep",
                self.config.container_timeout,
            ]
            self.logger.debug(f"Starting container with command: {shlex.join(cmd)}")
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.config.pull_timeout,  # docker pull might take a while
                    check=True,
                )
                self.logger.info(f"Started container {container_name} with ID {result.stdout.strip()}")
                self.container_id = result.stdout.strip()
                if self.config.install_web_fetch_helper:
                    self._install_web_helpers()
                return
            except subprocess.TimeoutExpired as exc:
                last_error = exc
                self.logger.warning(
                    "Timed out starting container for image %s after %ss (attempt %s/%s)",
                    self.config.image,
                    self.config.pull_timeout,
                    attempt,
                    attempts,
                )
            except subprocess.CalledProcessError as exc:
                last_error = exc
                stderr = (exc.stderr or exc.stdout or "").strip()
                self.logger.warning(
                    "Failed to start container for image %s (attempt %s/%s): %s",
                    self.config.image,
                    attempt,
                    attempts,
                    stderr or exc,
                )
                if not self._is_transient_docker_error(stderr):
                    raise RuntimeError(
                        f"Failed to start container for image {self.config.image}: {stderr or exc}"
                    ) from exc

            if attempt < attempts:
                time.sleep(self.config.start_retry_sleep)

        if isinstance(last_error, subprocess.CalledProcessError):
            stderr = (last_error.stderr or last_error.stdout or "").strip()
            if self._is_transient_docker_error(stderr):
                raise RuntimeError(
                    f"Registry/network error while starting container for image {self.config.image} after "
                    f"{attempts} attempts: {stderr or last_error}"
                ) from last_error
            raise RuntimeError(
                f"Failed to start container for image {self.config.image} after {attempts} attempts: {stderr or last_error}"
            ) from last_error
        if isinstance(last_error, subprocess.TimeoutExpired):
            raise RuntimeError(
                f"Timed out starting container for image {self.config.image} after {attempts} attempts"
            ) from last_error
        raise RuntimeError(f"Failed to start container for image {self.config.image}")

    def _install_web_helpers(self) -> None:
        """Install the built-in web helper scripts into the running container."""
        assert self.container_id, "Container not started"
        assets_dir = Path(__file__).resolve().parent / "assets"
        helper_targets = {
            assets_dir / "mswea_web_fetch.py": Path(self.config.web_fetch_helper_path),
            assets_dir / "mswea_web_search.py": Path(self.config.web_fetch_helper_path).with_name(
                "mswea-web-search"
            ),
        }

        for helper_src, target_path in helper_targets.items():
            if not helper_src.is_file():
                self.logger.warning(f"Web helper not found at {helper_src}, skipping install.")
                continue

            try:
                subprocess.run(
                    [
                        self.config.executable,
                        "cp",
                        str(helper_src),
                        f"{self.container_id}:{target_path}",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    [
                        self.config.executable,
                        "exec",
                        self.container_id,
                        "chmod",
                        "+x",
                        str(target_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.logger.debug(f"Installed web helper at {target_path}")
            except subprocess.CalledProcessError as exc:
                self.logger.warning(
                    "Failed to install web helper %s: %s",
                    helper_src.name,
                    exc.stderr.strip() if exc.stderr else str(exc),
                )

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the Docker container and return the result as a dict."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd
        assert self.container_id, "Container not started"
        command = cap_inner_go_test_timeouts(command, int(timeout or self.config.timeout or 0))
        if reason := unbounded_filesystem_search_reason(command):
            return {
                "output": reason + "\n",
                "returncode": 2,
                "exception_info": "",
                "extra": {"blocked_unbounded_filesystem_search": True},
            }

        rg_receipt_nonce = new_rg_receipt_nonce()
        command, rg_fallback_guarded = guard_command_with_rg_fallback(
            command,
            receipt_nonce=rg_receipt_nonce,
        )
        output = self._execute_once(command, cwd=cwd, timeout=timeout)
        if self.config.restart_lost_container_once and self._is_lost_container_output(output):
            old_container_id = self.container_id
            self.logger.warning(
                "Docker container %s disappeared; restarting image %s and retrying command once.",
                old_container_id,
                self.config.image,
            )
            self.container_id = None
            self._start_container()
            retry_output = self._execute_once(command, cwd=cwd, timeout=timeout)
            retry_output.setdefault("extra", {})
            retry_output["extra"] = {
                **(retry_output.get("extra") or {}),
                "restarted_lost_container": True,
                "previous_container_id": old_container_id,
            }
            if retry_output.get("exception_info"):
                retry_output["exception_info"] = (
                    str(retry_output.get("exception_info") or "")
                    + f" Retried once after lost container {old_container_id}."
                ).strip()
            output = retry_output
        if rg_fallback_guarded:
            output, rg_receipts = extract_rg_receipts(output, receipt_nonce=rg_receipt_nonce)
            output.setdefault("extra", {})
            output["extra"] = {
                **(output.get("extra") or {}),
                "rg_fallback_guarded": True,
                "rg_receipts": list(rg_receipts),
                "rg_receipt_count": len(rg_receipts),
                "used_rg_fallback": any(
                    receipt["backend"] in {"python3", "python"} for receipt in rg_receipts
                ),
            }
        self._check_finished(output)
        return output

    def _execute_once(self, command: str, *, cwd: str, timeout: int | None = None) -> dict[str, Any]:
        effective_timeout = int(timeout or self.config.timeout or 0)
        runtime_command = self._wrap_command_with_container_timeout(command, effective_timeout)
        host_timeout = effective_timeout + 10 if effective_timeout > 0 else None
        cmd = [self.config.executable, "exec", "-w", cwd]
        for key in self.config.forward_env:
            if (value := os.getenv(key)) is not None:
                cmd.extend(["-e", f"{key}={value}"])
        for key, value in self.config.env.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.extend([self.container_id, *self.config.interpreter, runtime_command])

        try:
            result = subprocess.run(
                cmd,
                text=True,
                timeout=host_timeout,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
            lowered = str(result.stdout or "").lower()
            if "no such container" in lowered or "container" in lowered and "is not running" in lowered:
                output["exception_info"] = "Docker container became unavailable during command execution."
                output["extra"] = {
                    "exception_type": "DockerEnvironmentLost",
                    "environment_lost": True,
                    "environment_issue": "container_missing",
                    "container_id": self.container_id,
                }
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        return output

    def _wrap_command_with_container_timeout(self, command: str, timeout: int) -> str:
        if timeout <= 0 or len(self.config.interpreter) != 2:
            return command
        shell, flag = self.config.interpreter
        if flag not in {"-c", "-lc"}:
            return command
        quoted_shell = shlex.quote(shell)
        quoted_flag = shlex.quote(flag)
        quoted_command = shlex.quote(command)
        return (
            "if command -v timeout >/dev/null 2>&1; then "
            f"exec timeout -k 5s {timeout}s {quoted_shell} {quoted_flag} {quoted_command}; "
            "else "
            f"exec {quoted_shell} {quoted_flag} {quoted_command}; "
            "fi"
        )

    def _is_lost_container_output(self, output: dict[str, Any]) -> bool:
        extra = output.get("extra") or {}
        if extra.get("environment_lost") or extra.get("environment_issue") == "container_missing":
            return True
        text = f"{output.get('output', '')}\n{output.get('exception_info', '')}".lower()
        return "no such container" in text or ("container" in text and "is not running" in text)

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                },
                result=output,
            )

    def cleanup(self):
        """Stop and remove the Docker container."""
        if getattr(self, "container_id", None) is not None:  # if init fails early, container_id might not be set
            cmd = [self.config.executable, "rm", "-f", self.container_id]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.container_id = None
        while self._ephemeral_image_tags:
            image_tag = self._ephemeral_image_tags.pop()
            cmd = [self.config.executable, "image", "rm", "-f", image_tag]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def fork(self):
        assert self.container_id, "Container not started"
        image_tag = f"minisweagent-snapshot:{uuid.uuid4().hex[:12]}"
        subprocess.run(
            [self.config.executable, "commit", self.container_id, image_tag],
            check=True,
            capture_output=True,
            text=True,
            timeout=self.config.pull_timeout,
        )
        forked = self.__class__(**{**self.config.model_dump(), "image": image_tag})
        forked._ephemeral_image_tags.append(image_tag)
        return forked

    def __del__(self):
        """Cleanup container when object is destroyed."""
        self.cleanup()
