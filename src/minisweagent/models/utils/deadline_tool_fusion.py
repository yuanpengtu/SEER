from __future__ import annotations

DEADLINE_PRESERVING_TOOL_FUSION_MAX_CHARS = 32_000


def build_deadline_preserving_fused_bash_command(commands: list[str]) -> str:
    """Fuse 2-4 bash commands while preserving the first nonzero exit status."""

    if not (
        2 <= len(commands) <= 4
        and all(type(command) is str and command for command in commands)  # noqa: E721
        and not any("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command for command in commands)
    ):
        return ""
    fused_lines = ["__mswea_fused_status=0"]
    for index, command in enumerate(commands, start=1):
        fused_lines.extend(
            [
                f"printf '\\n[mswea fused bash {index}/{len(commands)}]\\n' >&2",
                "(",
                command,
                ")",
                "__mswea_fused_rc=$?",
                (
                    'if [ "$__mswea_fused_rc" -ne 0 ] && [ "$__mswea_fused_status" -eq 0 ]; '
                    'then __mswea_fused_status="$__mswea_fused_rc"; fi'
                ),
            ]
        )
    fused_lines.append('exit "$__mswea_fused_status"')
    fused_command = "\n".join(fused_lines)
    if len(fused_command) > DEADLINE_PRESERVING_TOOL_FUSION_MAX_CHARS:
        return ""
    return fused_command
