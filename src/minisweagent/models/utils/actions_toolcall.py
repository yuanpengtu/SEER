"""Parse actions & format observations with toolcalls"""

import json
import re
import time

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError
from minisweagent.models.utils.openai_multimodal import expand_multimodal_content

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                }
            },
            "required": ["command"],
        },
    },
}

_FENCED_COMMAND_RE = re.compile(r"```(?:mswea_bash_command|bash)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_COMMAND_JSON_RE = re.compile(r'\{\s*"command"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', re.DOTALL)
_SUBMISSION_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def extract_textual_command_candidates(content: str) -> list[str]:
    candidates: list[str] = []
    if not isinstance(content, str) or not content.strip():
        return candidates

    submission_command = _submission_text_to_command(content)
    if submission_command:
        candidates.append(submission_command)

    for match in _FENCED_COMMAND_RE.findall(content):
        command = match.strip()
        if command:
            candidates.append(command)

    for match in _COMMAND_JSON_RE.findall(content):
        try:
            command = json.loads(f'"{match}"')
        except Exception:
            continue
        if isinstance(command, str) and command.strip():
            candidates.append(command.strip())

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            deduped.append(candidate)
    return deduped


def _submission_text_to_command(content: str) -> str:
    marker_index = content.find(_SUBMISSION_MARKER)
    if marker_index >= 0:
        submission = content[marker_index:].strip()
    else:
        diff_index = content.find("diff --git ")
        if diff_index < 0:
            return ""
        submission = f"{_SUBMISSION_MARKER}\n{content[diff_index:].strip()}"
        # Treat bare textual diffs as submissions only when no prose precedes the
        # diff. If there is explanatory text, ask for a real tool call instead.
        if content[:diff_index].strip():
            return ""
    if "diff --git " not in submission:
        return ""
    delimiter = "MSWEA_TEXT_SUBMISSION"
    while delimiter in submission:
        delimiter += "_END"
    return f"cat <<'{delimiter}'\n{submission}\n{delimiter}"


def parse_toolcall_actions(
    tool_calls: list,
    *,
    format_error_template: str,
    max_actions: int = 0,
) -> list[dict]:
    """Parse tool calls from the response. Raises FormatError if unknown tool or invalid args."""
    if not tool_calls:
        raise FormatError(
            {
                "role": "user",
                "content": Template(format_error_template, undefined=StrictUndefined).render(
                    error="No tool calls found in the response. Every response MUST include at least one tool call."
                ),
                "extra": {"interrupt_type": "FormatError"},
            }
        )
    if max_actions > 0 and len(tool_calls) > max_actions:
        raise FormatError(
            {
                "role": "user",
                "content": Template(format_error_template, undefined=StrictUndefined).render(
                    error=(
                        f"Received {len(tool_calls)} tool calls, but at most {max_actions} may be executed per response. "
                        "Combine the work into one non-interactive bash command."
                    )
                ),
                "extra": {"interrupt_type": "FormatError"},
            }
        )
    actions = []
    for tool_call in tool_calls:
        error_msg = ""
        args = {}
        try:
            args = json.loads(tool_call.function.arguments)
        except Exception as e:
            error_msg = f"Error parsing tool call arguments: {e}. "
        if tool_call.function.name != "bash":
            error_msg += f"Unknown tool '{tool_call.function.name}'."
        if "command" not in args:
            error_msg += "Missing 'command' argument in bash tool call."
        if error_msg:
            raise FormatError(
                {
                    "role": "user",
                    "content": Template(format_error_template, undefined=StrictUndefined).render(
                        error=error_msg.strip()
                    ),
                    "extra": {"interrupt_type": "FormatError"},
                }
            )
        actions.append({"command": args["command"], "tool_call_id": tool_call.id})
    return actions


def format_toolcall_observation_messages(
    *,
    actions: list[dict],
    outputs: list[dict],
    observation_template: str,
    template_vars: dict | None = None,
    multimodal_regex: str = "",
) -> list[dict]:
    """Format execution outputs into tool result messages."""
    not_executed = {"output": "", "returncode": -1, "exception_info": "action was not executed"}
    padded_outputs = outputs + [not_executed] * (len(actions) - len(outputs))
    results = []
    for action, output in zip(actions, padded_outputs):
        content = Template(observation_template, undefined=StrictUndefined).render(
            output=output, **(template_vars or {})
        )
        msg = {
            "content": content,
            "extra": {
                "raw_output": output.get("output", ""),
                "returncode": output.get("returncode"),
                "timestamp": time.time(),
                "exception_info": output.get("exception_info"),
                **output.get("extra", {}),
            },
        }
        if "tool_call_id" in action:
            msg["tool_call_id"] = action["tool_call_id"]
            msg["role"] = "tool"
        else:
            msg["role"] = "user"  # human issued commands
        if multimodal_regex:
            msg = expand_multimodal_content(msg, pattern=multimodal_regex)
        results.append(msg)
    return results
