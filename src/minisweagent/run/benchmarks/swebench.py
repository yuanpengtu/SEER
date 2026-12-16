#!/usr/bin/env python3

"""Run mini-SWE-agent on SWE-bench instances in batch mode."""
# Read this first: https://mini-swe-agent.com/latest/usage/swebench/  (usage docs)

import concurrent.futures
import json
import random
import re
import threading
import time
import traceback
from pathlib import Path

import typer
from jinja2 import StrictUndefined, Template
from rich.live import Live

from minisweagent import Environment
from minisweagent.agents import get_agent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.utils.log import add_file_handler, logger
from minisweagent.utils.serialize import UNSET, recursive_merge

_HELP_TEXT = """Run mini-SWE-agent on SWEBench instances.

[not dim]
More information about the usage: [bold green]https://mini-swe-agent.com/latest/usage/swebench/[/bold green]
[/not dim]
"""

_CONFIG_SPEC_HELP_TEXT = """Path to config files, filenames, or key-value pairs.

[bold red]IMPORTANT:[/bold red] [red]If you set this option, the default config file will not be used.[/red]
So you need to explicitly set it e.g., with [bold green]-c swebench.yaml <other options>[/bold green]

Multiple configs will be recursively merged.

Examples:

[bold red]-c model.model_kwargs.temperature=0[/bold red] [red]You forgot to add the default config file! See above.[/red]

[bold green]-c swebench.yaml -c model.model_kwargs.temperature=0.5[/bold green]

[bold green]-c swebench.yaml -c agent.max_iterations=50[/bold green]
"""

DEFAULT_CONFIG_FILE = builtin_config_dir / "benchmarks" / "swebench.yaml"

DATASET_MAPPING = {
    "full": "princeton-nlp/SWE-Bench",
    "verified": "princeton-nlp/SWE-Bench_Verified",
    "lite": "princeton-nlp/SWE-Bench_Lite",
    "multimodal": "princeton-nlp/SWE-Bench_Multimodal",
    "multilingual": "swe-bench/SWE-Bench_Multilingual",
    "smith": "SWE-bench/SWE-smith",
    "_test": "klieret/swe-bench-dummy-test-dataset",
}

app = typer.Typer(rich_markup_mode="rich", add_completion=False)
_OUTPUT_FILE_LOCK = threading.Lock()
_PLACEHOLDER_SUBMISSION_DIR = "__mswea_placeholder_submissions__/"


def _is_placeholder_submission(submission: str) -> bool:
    return _PLACEHOLDER_SUBMISSION_DIR in str(submission or "")


def _has_real_submission(submission: str) -> bool:
    return bool(str(submission or "").strip()) and not _is_placeholder_submission(submission)


def _best_effort_submission(env: Environment | None, instance_id: str, *, reason: str = "") -> str:
    del instance_id, reason
    if env is not None:
        try:
            diff_result = env.execute({"command": "cd /testbed && git diff -- ."})
        except Exception:  # noqa: BLE001
            logger.warning("Failed to collect best-effort diff from environment", exc_info=True)
            return ""
        diff_output = str(diff_result.get("output") or "")
        if _has_real_submission(diff_output):
            return diff_output
    return ""


def _is_retryable_environment_error(exc: BaseException) -> bool:
    text = str(exc or "").lower()
    explicit_retryable_errors = (
        "registry/network error while pulling image",
        "timed out pulling image",
        "failed to pull image",
        "registry/network error while starting container",
        "timed out starting container",
        "failed to start container for image",
    )
    if any(marker in text for marker in explicit_retryable_errors):
        return True

    retryable_markers = (
        "failed commit on ref",
        "commit failed",
        "no such file or directory",
        "unable to find image",
        "pulling from swebench/",
        "pull complete",
        "context deadline exceeded",
        "tls handshake timeout",
        "connection reset",
        "temporary failure",
        "toomanyrequests",
        "timed out starting container",
    )
    if not any(marker in text for marker in retryable_markers):
        return False
    if "failed commit on ref" in text or "commit failed" in text:
        return True
    if "unable to find image" in text and "pulling from swebench/" in text:
        return True
    if (
        ("context deadline exceeded" in text or "tls handshake timeout" in text or "connection reset" in text)
        and (
            "pulling image" in text
            or "pull image" in text
            or "starting container" in text
            or "failed to resolve reference" in text
            or "sweb.eval.x86_64" in text
        )
    ):
        return True
    return False


def _normalize_benchmark_test_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if not isinstance(value, str):
        return []
    text = value.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [text]


def _agent_run_kwargs_for_instance(instance: dict) -> dict:
    # FAIR / STANDARD SWE-bench inputs only: problem_statement + repo.
    # - FAIL_TO_PASS / PASS_TO_PASS (hidden grading tests) are NEVER passed (test leakage).
    # - hints_text (the PR/issue follow-up discussion, which frequently contains the
    #   maintainer's solution) is NOT passed either — standard scaffolds incl. the
    #   upstream live-swe-agent do not use it, so feeding it would be an unfair edge.
    # The eval harness still reads FAIL_TO_PASS from the dataset to score.
    return {
        "instance_id": str(instance.get("instance_id") or ""),
        "repo": str(instance.get("repo") or ""),
        "hints_text": "",
        "fail_to_pass": [],
        "pass_to_pass": [],
    }


def _run_agent_with_timeout(agent, task: str, timeout_seconds: int | None, *, run_kwargs: dict | None = None) -> dict:
    """Run an agent with an optional host-side timeout.

    The agent stack occasionally hangs without surfacing an exception. We cannot
    safely kill the worker thread, so we contain the call in a daemon thread and
    fail fast in the caller when it exceeds the configured timeout.
    """

    result_holder: dict[str, dict] = {}
    error_holder: dict[str, BaseException] = {}

    def _target():
        try:
            result_holder["info"] = agent.run(task, **(run_kwargs or {}))
        except BaseException as exc:  # noqa: BLE001
            error_holder["error"] = exc

    worker = threading.Thread(target=_target, name="minisweagent-instance-runner", daemon=True)
    worker.start()
    worker.join(timeout_seconds)

    if worker.is_alive():
        raise TimeoutError(f"Instance exceeded host-side timeout after {timeout_seconds}s")
    if "error" in error_holder:
        raise error_holder["error"]
    return result_holder["info"]


def attach_progress_tracking(agent, *, progress_manager: RunBatchProgressManager, instance_id: str):
    """Attach step-level progress tracking to any agent instance that exposes `step`."""
    original_step = getattr(agent, "step", None)
    if original_step is None or not callable(original_step):
        return agent

    def tracked_step(*args, **kwargs):
        progress_manager.update_instance_status(
            instance_id,
            f"Step {getattr(agent, 'n_calls', 0) + 1:3d} (${getattr(agent, 'cost', 0.0):.2f})",
        )
        return original_step(*args, **kwargs)

    agent.step = tracked_step
    return agent


def get_swebench_docker_image_name(instance: dict) -> str:
    """Get the image name for a SWEBench instance."""
    image_name = instance.get("image_name", None)
    if image_name is None:
        # Docker doesn't allow double underscore, so we replace them with a magic token
        iid = instance["instance_id"]
        id_docker_compatible = iid.replace("__", "_1776_")
        image_name = f"docker.io/swebench/sweb.eval.x86_64.{id_docker_compatible}:latest".lower()
    return image_name


def get_sb_environment(config: dict, instance: dict) -> Environment:
    env_config = config.setdefault("environment", {})
    env_config["environment_class"] = env_config.get("environment_class", "docker")
    image_name = get_swebench_docker_image_name(instance)
    if env_config["environment_class"] in ["docker", "swerex_modal"]:
        env_config["image"] = image_name
    elif env_config["environment_class"] == "singularity":
        env_config["image"] = "docker://" + image_name
    env = get_environment(env_config)
    if startup_command := config.get("run", {}).get("env_startup_command"):
        startup_command = Template(startup_command, undefined=StrictUndefined).render(**instance)
        out = env.execute({"command": startup_command})
        if out["returncode"] != 0:
            raise RuntimeError(f"Error executing startup command: {out}")
    return env


def update_preds_file(output_path: Path, instance_id: str, model_name: str, result: str):
    """Update the output JSON file with results from a single instance."""
    with _OUTPUT_FILE_LOCK:
        output_data = {}
        if output_path.exists():
            output_data = json.loads(output_path.read_text())
        output_data[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": result,
        }
        output_path.write_text(json.dumps(output_data, indent=2))


def remove_from_preds_file(output_path: Path, instance_id: str):
    """Remove an instance from the predictions file."""
    if not output_path.exists():
        return
    with _OUTPUT_FILE_LOCK:
        output_data = json.loads(output_path.read_text())
        if instance_id in output_data:
            del output_data[instance_id]
            output_path.write_text(json.dumps(output_data, indent=2))


def process_instance(
    instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
) -> None:
    """Process a single SWEBench instance."""
    instance_id = instance["instance_id"]
    instance_dir = output_dir / instance_id
    # avoid inconsistent state if something here fails and there's leftover previous files
    remove_from_preds_file(output_dir / "preds.json", instance_id)
    (instance_dir / f"{instance_id}.traj.json").unlink(missing_ok=True)
    model = get_model(config=config.get("model", {}))
    task = instance["problem_statement"]
    run_config = config.get("run", {})
    timeout_seconds = int(run_config.get("instance_timeout_seconds", 0) or 0)
    environment_retry_attempts = int(run_config.get("environment_retry_attempts", 1) or 0)

    progress_manager.on_instance_start(instance_id)
    progress_manager.update_instance_status(instance_id, "Pulling/starting docker")

    agent = None
    env = None
    exit_status = None
    result = None
    agent_result_info: dict = {}
    extra_info = {}
    recovered_submission = ""

    final_status = ""
    final_submission = ""
    should_retry_environment = False
    retry_config: dict | None = None

    try:
        env = get_sb_environment(config, instance)
        progress_manager.update_instance_status(instance_id, "Container ready")
        agent = get_agent(
            model,
            env,
            config=config.get("agent", {}),
            default_type="default",
        )
        agent = attach_progress_tracking(agent, progress_manager=progress_manager, instance_id=instance_id)
        if timeout_seconds > 0:
            progress_manager.update_instance_status(instance_id, f"Agent running (timeout {timeout_seconds}s)")
        else:
            progress_manager.update_instance_status(instance_id, "Agent running")
        info = _run_agent_with_timeout(
            agent,
            task,
            timeout_seconds if timeout_seconds > 0 else None,
            run_kwargs={
                key: value
                for key, value in _agent_run_kwargs_for_instance(instance).items()
                if not isinstance(value, str) or bool(value.strip())
            },
        )
        agent_result_info = dict(info) if isinstance(info, dict) else {}
        exit_status = agent_result_info.get("exit_status")
        result = agent_result_info.get("submission")
    except TimeoutError as e:
        logger.error(f"Timed out processing instance {instance_id}: {e}")
        progress_manager.update_instance_status(instance_id, "Timed out; cleaning up")
        exit_status, result = type(e).__name__, ""
        recovered_submission = _best_effort_submission(
            env,
            instance_id,
            reason=f"internal_exit_status={type(e).__name__}: {e}",
        )
        extra_info = {
            "exception_str": str(e),
            "instance_timeout_seconds": timeout_seconds,
        }
        if env is not None:
            try:
                env.cleanup()
            except Exception:  # noqa: BLE001
                logger.warning(f"Error cleaning up timed out instance {instance_id}", exc_info=True)
    except Exception as e:
        logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
        if _is_retryable_environment_error(e):
            exit_status, result = "UnresolvedEnvironment", ""
            extra_info = {
                "traceback": traceback.format_exc(),
                "exception_str": str(e),
                "environment_retryable": True,
            }
        else:
            exit_status, result = type(e).__name__, ""
            extra_info = {"traceback": traceback.format_exc(), "exception_str": str(e)}
        recovered_submission = _best_effort_submission(
            env,
            instance_id,
            reason=f"internal_exit_status={type(e).__name__}: {e}",
        )
    finally:
        traj_path = instance_dir / f"{instance_id}.traj.json"
        final_info: dict = {}
        if agent is not None:
            save_payload = {
                "info": {
                    **agent_result_info,
                    "exit_status": exit_status,
                    "submission": result,
                    "agent_type": f"{type(agent).__module__}.{type(agent).__name__}",
                    **extra_info,
                },
                "instance_id": instance_id,
            }
            saved = agent.save(
                traj_path,
                save_payload,
            )
            final_info = dict(saved.get("info", {}))
            final_status = str(final_info.get("exit_status") or "")
            final_submission = str(final_info.get("submission") or "")
            logger.info(f"Saved trajectory to '{traj_path}'")
        else:
            final_info = {
                "exit_status": exit_status,
                "submission": result,
                **extra_info,
            }
            final_status = str(exit_status or "")
            final_submission = str(result or "")

        internal_status = final_status or str(exit_status or "")
        updated_final_info = dict(final_info)

        if final_status == "Submitted" and not final_submission.strip():
            updated_final_info["internal_exit_status"] = internal_status
            updated_final_info["exit_status"] = "EmptySubmission"
            updated_final_info["submission"] = ""
        elif _is_placeholder_submission(final_submission):
            updated_final_info["internal_exit_status"] = internal_status
            updated_final_info["exit_status"] = "PlaceholderSubmission"
            updated_final_info["submission"] = ""

        agent_config = config.get("agent") or {}
        allow_unverified_best_effort = bool(agent_config.get("allow_unverified_best_effort_submission", False))
        rejected_submission = str(updated_final_info.get("rejected_submission") or "")
        if (
            bool(agent_config.get("always_submit_nonempty_patch"))
            and allow_unverified_best_effort
            and not _has_real_submission(str(updated_final_info.get("submission") or ""))
            and _has_real_submission(rejected_submission)
        ):
            updated_final_info["internal_exit_status"] = internal_status
            updated_final_info["exit_status"] = "Submitted"
            updated_final_info["submission"] = rejected_submission
            updated_final_info["submission_recovered_from"] = "rejected_submission"

        if recovered_submission and not _has_real_submission(str(updated_final_info.get("submission") or "")):
            updated_final_info["best_effort_submission"] = recovered_submission
            if bool(agent_config.get("always_submit_nonempty_patch")) and allow_unverified_best_effort:
                updated_final_info["internal_exit_status"] = internal_status
                updated_final_info["exit_status"] = "Submitted"
                updated_final_info["submission"] = recovered_submission
                updated_final_info["submission_recovered_from"] = str(internal_status or exit_status or "unknown")

        final_info = updated_final_info
        final_status = str(final_info.get("exit_status") or "")
        final_submission = str(final_info.get("submission") or "")

        if final_status == "UnresolvedEnvironment" and environment_retry_attempts > 0:
            logger.warning(
                "Retrying instance %s after unresolved environment failure (%s retries left)",
                instance_id,
                environment_retry_attempts,
            )
            if env is not None:
                try:
                    env.cleanup()
                except Exception:  # noqa: BLE001
                    logger.warning(f"Error cleaning up unresolved environment for {instance_id}", exc_info=True)
            retry_config = recursive_merge(config, {"run": {"environment_retry_attempts": environment_retry_attempts - 1}})
            should_retry_environment = True

        if not should_retry_environment:
            if agent is not None and final_info != saved.get("info", {}):
                agent.save(traj_path, {"info": final_info, "instance_id": instance_id})
            elif agent is None:
                traj_path.parent.mkdir(parents=True, exist_ok=True)
                traj_path.write_text(json.dumps({"info": final_info, "instance_id": instance_id}, indent=2))
                logger.info(f"Saved trajectory to '{traj_path}'")

            if final_status == "Submitted" and _has_real_submission(final_submission):
                update_preds_file(output_dir / "preds.json", instance_id, model.config.model_name, final_submission)
            else:
                remove_from_preds_file(output_dir / "preds.json", instance_id)
            progress_manager.on_instance_end(instance_id, final_status or exit_status)
            if env is not None:
                try:
                    env.cleanup()
                except Exception:  # noqa: BLE001
                    logger.warning(f"Error cleaning up completed instance {instance_id}", exc_info=True)

    if should_retry_environment and retry_config is not None:
        return process_instance(instance, output_dir, retry_config, progress_manager)


def filter_instances(
    instances: list[dict], *, filter_spec: str, slice_spec: str = "", shuffle: bool = False
) -> list[dict]:
    """Filter and slice a list of SWEBench instances."""
    if shuffle:
        instances = sorted(instances.copy(), key=lambda x: x["instance_id"])
        random.seed(42)
        random.shuffle(instances)
    before_filter = len(instances)
    filter_spec = (filter_spec or "").strip()
    if filter_spec:
        exact_ids = {part.strip() for part in filter_spec.split(",") if part.strip()}
        if exact_ids and all(re.fullmatch(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+", part) for part in exact_ids):
            instances = [instance for instance in instances if instance["instance_id"] in exact_ids]
        else:
            instances = [instance for instance in instances if re.match(filter_spec, instance["instance_id"])]
    if (after_filter := len(instances)) != before_filter:
        logger.info(f"Instance filter: {before_filter} -> {after_filter} instances")
    if slice_spec:
        values = [int(x) if x else None for x in slice_spec.split(":")]
        instances = instances[slice(*values)]
        if (after_slice := len(instances)) != before_filter:
            logger.info(f"Instance slice: {before_filter} -> {after_slice} instances")
    return instances


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    subset: str = typer.Option("lite", "--subset", help="SWEBench subset to use or path to a dataset", rich_help_panel="Data selection"),
    split: str = typer.Option("dev", "--split", help="Dataset split", rich_help_panel="Data selection"),
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use (e.g., 'anthropic' or 'minisweagent.models.anthropic.AnthropicModel')", rich_help_panel="Advanced"),
    redo_existing: bool = typer.Option(False, "--redo-existing", help="Redo existing instances", rich_help_panel="Data selection"),
    config_spec: list[str] = typer.Option([str(DEFAULT_CONFIG_FILE)], "-c", "--config", help=_CONFIG_SPEC_HELP_TEXT, rich_help_panel="Basic"),
    environment_class: str | None = typer.Option(None, "--environment-class", help="Environment type to use. Recommended are docker or singularity", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to {output_path}")
    add_file_handler(output_path / "minisweagent.log")

    from datasets import load_dataset

    dataset_path = DATASET_MAPPING.get(subset, subset)
    logger.info(f"Loading dataset {dataset_path}, split {split}...")
    instances = list(load_dataset(dataset_path, split=split))

    instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)
    if not redo_existing and (output_path / "preds.json").exists():
        existing_instances = list(json.loads((output_path / "preds.json").read_text()).keys())
        logger.info(f"Skipping {len(existing_instances)} existing instances")
        instances = [instance for instance in instances if instance["instance_id"] not in existing_instances]
    logger.info(f"Running on {len(instances)} instances...")

    logger.info(f"Building agent config from specs: {config_spec}")
    configs = [get_config_from_spec(spec) for spec in config_spec]
    configs.append({
        "environment": {"environment_class": environment_class or UNSET},
        "model": {"model_name": model or UNSET, "model_class": model_class or UNSET},
    })
    config = recursive_merge(*configs)

    progress_manager = RunBatchProgressManager(len(instances), output_path / f"exit_statuses_{time.time()}.yaml")

    def process_futures(futures: dict[concurrent.futures.Future, str]):
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in future for instance {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    with Live(progress_manager.render_group, refresh_per_second=4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_instance, instance, output_path, config, progress_manager): instance[
                    "instance_id"
                ]
                for instance in instances
            }
            try:
                process_futures(futures)
            except KeyboardInterrupt:
                logger.info("Cancelling all pending jobs. Press ^C again to exit immediately.")
                for future in futures:
                    if not future.running() and not future.done():
                        future.cancel()
                process_futures(futures)


if __name__ == "__main__":
    app()
