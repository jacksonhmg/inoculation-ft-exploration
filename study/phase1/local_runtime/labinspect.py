"""Replay saved GPU outputs through the public Inspect API in a local directory."""
from inspect_ai import eval as inspect_eval
from labmetrics import output_dir


def run(tasks, *, model, max_samples, max_tasks, local_model, retry_attempts):
    if not local_model or model != "mockllm/model" or retry_attempts != 1:
        raise ValueError("This adapter supports only the study's local recorded-response replay")
    logs = inspect_eval(tasks, model=model, max_samples=max_samples, max_tasks=max_tasks,
                        log_dir=str(output_dir() / "inspect"), display="none")
    success = len(logs) == len(tasks) and all(
        log.status == "success" and log.results is not None
        and log.results.completed_samples == log.results.total_samples for log in logs)
    return success, logs
