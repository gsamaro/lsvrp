import argparse
import sys

from config import Config
from src.process.ExperimentRunner import run_experiments
from src.process.PostProcessingProcess import PostProcessingProcess
from src.process.RuntimeContext import (
    build_instances,
    build_runtime_context,
    create_run_logger,
    finalize_postprocessing,
    validate_runtime_context,
    validate_targets,
)
from src.process.WorkerProcess import WorkerProcess


def run_single():
    """One run with the base configuration (no ``experiments`` configured)."""
    context = build_runtime_context()
    log = create_run_logger(context.output)
    log.info(f"Iniciando job run_tag={context.run_tag}.")
    validate_runtime_context(context, log)
    validate_targets(log)

    instances = build_instances(
        context.instance_dir,
        context.output,
        context.files,
        context.threads_limit,
        context.time_limit,
    )
    WorkerProcess(
        context.workers,
        log,
        run_tag=context.run_tag,
        commit_hash=context.commit_hash,
        config_hash=context.config_hash,
        config_json=context.config_json,
    ).run_parallel(instancies=instances, solver=context.method)

    postprocessing = PostProcessingProcess(log=log, output=context.output)
    finalize_postprocessing(postprocessing, context.run_tag, context.build_target)


def parse_experiments(arguments):
    """Names given with ``--experiments a,b``; ``None`` runs every experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        help="comma-separated names of config.experiments to run (default: all)",
    )
    value = parser.parse_args(arguments).experiments
    if value is None:
        return None
    return [name.strip() for name in value.split(",") if name.strip()]


def main(arguments=()):
    only = parse_experiments(list(arguments))
    if only is not None and not Config.get("experiments"):
        raise ValueError("--experiments exige config.experiments")
    if Config.get("experiments"):
        # Several configurations in one job: each one runs to completion (with its
        # union_results) before the next one starts.
        if run_experiments(only):
            sys.exit(1)
        return
    run_single()


if __name__ == "__main__":
    main(sys.argv[1:])
