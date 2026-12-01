import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha1, sha256

import re

from config import Config
from src.helpers.TargetsLoader import (
    load_targets_by_file,
    normalize_instance_file_key,
)
from src.log.Logger import Logger


@dataclass(frozen=True)
class RuntimeContext:
    run_tag: str
    threads_limit: object
    time_limit: int
    workers: object
    output: str
    instance_dir: str
    files: object
    method: str
    build_target: bool
    multiobjective: bool
    commit_hash: str = "000000"
    config_hash: str = ""
    config_json: str = ""


def _get_git_commit_hash6():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()[:6]
    except Exception:
        return "000000"


def _build_run_tag(now: datetime, commit_hash=None):
    date_part = now.strftime("%Y-%m-%d")
    commit_part = (commit_hash or _get_git_commit_hash6())[:6]
    ts_part = sha1(now.astimezone().isoformat().encode("utf-8")).hexdigest()[:6]
    return f"{date_part}-{commit_part}-{ts_part}"


def _build_config_metadata(config=Config):
    config_json = json.dumps(
        config.snapshot(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    config_hash = sha256(config_json.encode("utf-8")).hexdigest()
    return config_hash, config_json


def build_runtime_context(config=Config, now=None):
    config_hash, config_json = _build_config_metadata(config)
    threads_limit = config.get_nested("solver", "threadsLimit")
    if threads_limit == "None":
        threads_limit = None
    commit_hash = _get_git_commit_hash6()

    return RuntimeContext(
        run_tag=_build_run_tag(now or datetime.now(), commit_hash=commit_hash),
        threads_limit=threads_limit,
        time_limit=int(config.get_nested("solver", "timeLimit")),
        workers=config.get_nested("workers", "num"),
        output=config.get_nested("instance", "output"),
        instance_dir=config.get_nested("instance", "dir"),
        files=config.get_nested("instance", "files"),
        method=config.get_nested("solver", "method"),
        build_target=config.get_nested("postprocessing", "build_target"),
        multiobjective=config.get_nested("solver", "multiobjective"),
        commit_hash=commit_hash,
        config_hash=config_hash,
        config_json=config_json,
    )


def create_run_logger(output):
    log_dir = os.path.join(output, "logs")
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    return Logger(log_dir=log_dir, log_file="Worker_0.log", worker_id=0, task=0)


def validate_runtime_context(context, log):
    if context.build_target and context.multiobjective:
        log.error("Build target not supported for multiobjective.")
        raise RuntimeError("Build target not supported for multiobjective.")


def _instance_periods(path, name):
    """Periods declared in the instance file, or in its name when it declares none.

    The name is not reliable: ``PRP1_C5_P2_V1_T2_S1.dat`` has three periods.
    """
    with open(path, encoding="utf-8", errors="replace") as handle:
        declared = re.search(r"Number of Periods\s*=\s*(\d+)", handle.read(2000))
    found = declared or re.search(r"_T(\d+)_", name)
    return int(found.group(1)) if found else None


def validate_targets(log=None):
    """Fail before any queue time is spent when the goal targets are unusable.

    The multiobjective model needs one target row per period of every instance. A
    missing ``targets.xlsx`` is only a warning of the loader, so every task would
    start and then fail. Does nothing outside the multiobjective run.
    """
    if not Config.get_nested("solver", "multiobjective", default=False):
        return
    if Config.get_nested("postprocessing", "build_target", default=False):
        return
    output = Config.get_nested("postprocessing", "output")
    path = os.path.join(output, "targets.xlsx") if output else ""
    targets = load_targets_by_file(path, log=log) if path else {}
    if not targets:
        raise RuntimeError(f"targets.xlsx ausente ou vazio: {path or 'sem pasta'}")
    instance_dir = Config.get_nested("instance", "dir")
    incomplete = []
    for data, name in list_instance_files(
        instance_dir, Config.get_nested("instance", "files")
    ):
        key = normalize_instance_file_key(f"{instance_dir}{data}/{name}")
        periods = _instance_periods(f"{instance_dir}{data}/{name}", name)
        rows = targets.get(key, [])
        if not rows or (periods and len(rows) != periods):
            incomplete.append(name)
    if incomplete:
        raise RuntimeError(
            f"{path} não cobre {len(incomplete)} instância(s) com todos os períodos: "
            f"{', '.join(incomplete[:5])}"
        )


def is_supported_prp_file(file_name):
    """Keep the experiment scope limited to PRP instances 1 through 30."""
    if not file_name.startswith("PRP"):
        return True

    instance_part = file_name[3:].split("_", 1)[0]
    if not instance_part.isdigit():
        return True

    return int(instance_part) < 31


def list_instance_files(instance_dir, files):
    """``(data folder, file name)`` of every eligible instance; creates nothing."""
    selected = []
    for selection in files:
        if ".dat" in selection:
            data, file_name = selection.split("/", 1)
            candidates = [file_name]
        else:
            data = selection
            candidates = [
                file_name
                for file_name in os.listdir(instance_dir + data)
                if os.path.isfile(os.path.join(instance_dir + data, file_name))
            ]

        for file_name in candidates:
            if is_supported_prp_file(file_name):
                selected.append((data, file_name))
    return selected


def build_instances(instance_dir, output, files, num_threads, time_limit):
    instances = []
    for data, file_name in list_instance_files(instance_dir, files):
        output_file = f"{output}{data}/{file_name[:-4]}/"
        os.makedirs(output_file, exist_ok=True)
        instances.append(
            {
                "file": f"{instance_dir}{data}/{file_name}",
                "output": output_file,
                "numThreads": num_threads,
                "timeLimit": time_limit,
            }
        )
    return instances


def finalize_postprocessing(
    postprocessing, run_tag, build_target, experiment=None, fingerprint=None
):
    if hasattr(postprocessing.log, "info"):
        postprocessing.log.info("Iniciando union results")
    extra = {}
    if experiment is not None:
        extra = {"experiment": experiment, "experiment_fingerprint": fingerprint}
    union_path = postprocessing.union_results(
        run_tag=run_tag, build_target=build_target, **extra
    )
    if build_target:
        if not union_path:
            postprocessing.log.error(
                "Falha na consolidação; targets não serão gerados."
            )
            raise RuntimeError("Falha na consolidação antes da geração de targets.")
        postprocessing.build_target(union_results_path=union_path)
    return union_path
