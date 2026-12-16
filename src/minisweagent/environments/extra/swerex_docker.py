import asyncio
import subprocess
from typing import Any

from pydantic import BaseModel

_SWEREX_IMPORT_ERROR: ImportError | None = None
try:
    from swerex.deployment.docker import DockerDeployment
    from swerex.runtime.abstract import Command as RexCommand
except ImportError as exc:
    DockerDeployment = None
    RexCommand = None
    _SWEREX_IMPORT_ERROR = exc

from minisweagent.environments.rg_fallback import (
    extract_rg_receipts,
    guard_command_with_rg_fallback,
    new_rg_receipt_nonce,
)
from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge


class SwerexDockerEnvironmentConfig(BaseModel):
    image: str
    cwd: str = "/"
    """Working directory in which to execute commands."""
    timeout: int = 30
    """Timeout for executing commands in the container."""
    deployment_extra_kwargs: dict[str, Any] = {}
    """Extra kwargs to pass to DockerDeployment."""


class SwerexDockerEnvironment:
    def __init__(self, **kwargs):
        """Execute commands in Docker via SWE-ReX, with a docker CLI fallback when SWE-ReX is unavailable."""
        self.config = SwerexDockerEnvironmentConfig(**kwargs)
        self._use_docker_cli_fallback = DockerDeployment is None or RexCommand is None
        self.deployment = None
        if not self._use_docker_cli_fallback:
            self.deployment = DockerDeployment(image=self.config.image, **self.config.deployment_extra_kwargs)
            asyncio.run(self.deployment.start())

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the environment and return the raw output."""
        command = action.get("command", "")
        rg_receipt_nonce = new_rg_receipt_nonce()
        command, rg_fallback_guarded = guard_command_with_rg_fallback(
            command,
            receipt_nonce=rg_receipt_nonce,
        )
        try:
            if self._use_docker_cli_fallback:
                output = self._execute_with_docker_cli(command, cwd or self.config.cwd, timeout or self.config.timeout)
            else:
                result = asyncio.run(
                    self.deployment.runtime.execute(
                        RexCommand(
                            command=command,
                            shell=True,
                            check=False,
                            cwd=cwd or self.config.cwd,
                            timeout=timeout or self.config.timeout,
                            merge_output_streams=True,
                        )
                    )
                )
                output = {"output": result.stdout, "returncode": result.exit_code, "exception_info": ""}
        except Exception as e:
            output = {
                "output": str(e) if str(e) else "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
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

    def _execute_with_docker_cli(self, command: str, cwd: str, timeout: int) -> dict[str, Any]:
        docker_cmd = ["docker", "run", "--rm", "-w", cwd, self.config.image, "bash", "-lc", command]
        return self._run_docker_cli(docker_cmd, timeout=timeout)

    def _run_docker_cli(self, docker_cmd: list[str], *, timeout: int) -> dict[str, Any]:
        try:
            result = subprocess.run(
                docker_cmd,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            return {
                "output": output,
                "returncode": -1,
                "exception_info": f"Command timed out after {timeout} seconds.",
                "extra": {"exception_type": type(exc).__name__, "exception": str(exc)},
            }
        except FileNotFoundError as exc:
            detail = "docker CLI not found"
            if _SWEREX_IMPORT_ERROR is not None:
                detail = f"{detail}; SWE-ReX import also failed: {_SWEREX_IMPORT_ERROR}"
            return {
                "output": "",
                "returncode": -1,
                "exception_info": detail,
                "extra": {"exception_type": type(exc).__name__, "exception": str(exc)},
            }

        return {"output": result.stdout or "", "returncode": result.returncode, "exception_info": ""}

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

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
