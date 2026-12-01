import contextlib
import json
import os
import traceback
from concurrent.futures import as_completed

from config import Config
from src.helpers.TargetsLoader import load_targets_by_file
from src.log.Logger import Logger
from src.process.InstanceProcess import InstanceProcess

try:
    from mpi4py.futures import MPIPoolExecutor

    MPI_BOOL = True
except ImportError:
    MPI_BOOL = False

from constants import WEIGHTS_OPTIMIZE, WEIGHTS_TARGET, ALPHA


class WorkerProcess:

    def __init__(
        self,
        numWorkers=1,
        log: Logger = None,
        run_tag=None,
        commit_hash=None,
        config_hash=None,
        config_json=None,
    ):
        self.numWorkers = numWorkers
        self.log: Logger = log
        self.targets_by_file = None
        self.run_tag = run_tag
        self.commit_hash = commit_hash
        self.config_hash = config_hash
        self.config_json = config_json

    def _ensure_targets_loaded(self):
        if self.targets_by_file is not None:
            return

        post_out = Config.get_nested("postprocessing", "output")
        if not post_out:
            self.targets_by_file = {}
            return

        targets_path = os.path.join(post_out, "targets.xlsx")
        self.targets_by_file = load_targets_by_file(targets_path, log=self.log)

    def _resolve_weights(self):
        if Config.get_nested("postprocessing", "build_target"):
            return WEIGHTS_TARGET
        return WEIGHTS_OPTIMIZE

    def _resolve_alphas(self):
        """``solver.alphas`` of the experiment, or ``constants.ALPHA`` when unset."""
        return Config.get_nested("solver", "alphas") or ALPHA

    def _available_mpi_workers(self):
        pbs_np = os.environ.get("PBS_NP")
        if pbs_np:
            return int(pbs_np)

        pbs_nodefile = os.environ.get("PBS_NODEFILE")
        if pbs_nodefile and os.path.exists(pbs_nodefile):
            with open(pbs_nodefile, "r", encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())

        for env_name in ("SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
            value = os.environ.get(env_name)
            if value:
                return int(value)

        return None

    def _resolve_num_workers(self, total_tasks):
        configured = self.numWorkers
        if isinstance(configured, str):
            configured = configured.strip().lower()

        if configured in ("auto", "max", "all", 0, "0", None):
            available = self._available_mpi_workers()
            if available is None:
                available = os.cpu_count() or 1
            return max(1, min(int(available), total_tasks))

        return max(1, min(int(configured), total_tasks))

    def _format_weight(self, weight):
        if weight is None:
            return "[]"

        formatted = []
        for value in weight:
            if isinstance(value, float):
                formatted.append(f"{value:g}")
            else:
                formatted.append(str(value))
        return "[" + ", ".join(formatted) + "]"

    def _build_task_context(self, instancie, weight, alpha, task_number=None):
        context = {
            "file": instancie["file"],
            "weight": self._format_weight(weight),
            "alpha": alpha,
            "run_tag": self.run_tag,
            "commit_hash": self.commit_hash,
            "config_hash": self.config_hash,
            "config_json": self.config_json,
        }
        if task_number is not None:
            context["task_number"] = task_number

        context["label"] = (
            f"arquivo: {context['file']} | "
            f"peso: {context['weight']} | "
            f"alpha: {context['alpha']}"
        )
        return context

    def count_tasks(self, instancies):
        """Tasks ``run_parallel`` would create for ``instancies`` (instance x weight x alpha)."""
        return len(instancies) * len(self._resolve_weights()) * len(self._resolve_alphas())

    def create_executor(self, total_tasks):
        """One ``MPIPoolExecutor`` to be shared by every experiment of a job.

        Returns ``None`` without ``mpi4py`` (the sequential fallback is used).
        """
        if not MPI_BOOL:
            return None
        return MPIPoolExecutor(max_workers=self._resolve_num_workers(total_tasks))

    def run_parallel(self, instancies=[], solver="GUROBY", executor=None):
        self.log.info(">> Iniciando processamento paralelo.")
        self._ensure_targets_loaded()
        weights = self._resolve_weights()
        alphas = self._resolve_alphas()
        tasks = []
        task_number = 1
        for instancie in instancies:
            for weight in weights:
                for alpha in alphas:
                    tasks.append(
                        {
                            "log": self.log,
                            "instancie": instancie,
                            "weight": weight,
                            "targets_by_file": self.targets_by_file,
                            "alpha": alpha,
                            "task_number": task_number,
                        }
                    )
                    task_number += 1

        if not tasks:
            self.log.info(">> Nenhuma tarefa para processar.")
            return

        if MPI_BOOL:
            max_workers = self._resolve_num_workers(len(tasks))
            self.log.info(
                f">> Iniciando processamento paralelo com MPI usando {max_workers} workers."
            )
            future_contexts = {}
            # A shared executor (several experiments in one job) is not shut down here.
            pool_context = (
                contextlib.nullcontext(executor)
                if executor is not None
                else MPIPoolExecutor(max_workers=max_workers)
            )
            with pool_context as executor:
                for task in tasks:
                    context = self._build_task_context(
                        task["instancie"],
                        task["weight"],
                        task["alpha"],
                        task_number=task["task_number"],
                    )
                    future = executor.submit(
                        process_safely,
                        task["log"],
                        task["instancie"],
                        solver,
                        task["weight"],
                        task["targets_by_file"],
                        task["alpha"],
                        context,
                    )
                    future_contexts[future] = context

                for future in as_completed(future_contexts):
                    try:
                        task_error = future.result()
                        if task_error:
                            context = future_contexts[future]
                            self.log.error(
                                f"Erro em tarefa MPI ({context['label']}): "
                                f"{task_error['error_type']}: "
                                f"{task_error['error_message']}: "
                                f"stack: {task_error['traceback']}"
                            )
                    except Exception as e:
                        context = future_contexts[future]
                        self.log.error(
                            f"Erro em tarefa MPI ({context['label']}): {e}: stack: {traceback.format_exc()}"
                        )
        else:
            self.log.warning("mpi4py indisponível; executando tarefas sequencialmente.")
            for task in tasks:
                context = self._build_task_context(
                    task["instancie"],
                    task["weight"],
                    task["alpha"],
                    task_number=task["task_number"],
                )
                task_error = process_safely(
                    task["log"],
                    task["instancie"],
                    solver,
                    task["weight"],
                    task["targets_by_file"],
                    task["alpha"],
                    context,
                )
                if task_error:
                    self.log.error(
                        f"Erro em tarefa ({context['label']}): "
                        f"{task_error['error_type']}: "
                        f"{task_error['error_message']}: "
                        f"stack: {task_error['traceback']}"
                    )
        self.log.info(">> Fim do processamento paralelo.")

    def run_callables(self, function, payloads, labels=None, executor=None):
        """Run ``function(payload)`` for every payload, in MPI workers or sequentially.

        ``function`` must be a module-level callable that returns a value and never
        raises (as ``process_safely`` does). Returns ``[(index, result)]`` in
        completion order, where ``result`` is the returned value or, if the task
        itself failed to run, ``{"error": "<message>"}``. A shared ``executor`` is
        not shut down here.
        """
        total = len(payloads)
        labels = labels or [str(index) for index in range(total)]
        results = []
        if not total:
            return results
        if MPI_BOOL:
            max_workers = self._resolve_num_workers(total)
            self.log.info(
                f">> Iniciando {total} tarefas com MPI usando {max_workers} workers."
            )
            pool_context = (
                contextlib.nullcontext(executor)
                if executor is not None
                else MPIPoolExecutor(max_workers=max_workers)
            )
            with pool_context as pool:
                futures = {
                    pool.submit(function, payload): index
                    for index, payload in enumerate(payloads)
                }
                for done, future in enumerate(as_completed(futures), 1):
                    index = futures[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"error": f"{type(error).__name__}: {error}"}
                    results.append((index, result))
                    self.log.info(f">> [{done}/{total}] {labels[index]}")
        else:
            self.log.warning("mpi4py indisponível; executando tarefas sequencialmente.")
            for done, (index, payload) in enumerate(enumerate(payloads), 1):
                results.append((index, function(payload)))
                self.log.info(f">> [{done}/{total}] {labels[index]}")
        return results


_applied_config_hash = None


def _apply_task_config(context):
    """Install the experiment configuration carried by the task.

    MPI workers are persistent processes that only know ``config.json``; the task
    context carries the resolved configuration of its experiment (``config_json``).
    """
    global _applied_config_hash
    config_json = (context or {}).get("config_json")
    if not config_json:
        return
    config_hash = context.get("config_hash")
    if config_hash and config_hash == _applied_config_hash:
        return
    Config.replace(json.loads(config_json))
    _applied_config_hash = config_hash


def process(log, instancie, solver, w, targets_by_file, alpha, context=None):
    _apply_task_config(context)
    context_label = context["label"] if context else instancie["file"]
    log.debug(f">> Processando instância ({context_label}).")
    InstanceProcess(
        instancie["file"],
        instancie["output"],
        timeLimit=instancie["timeLimit"],
        numThreads=instancie["numThreads"],
        log=log,
        solver=solver,
        weight=w,
        targets_by_file=targets_by_file,
        alpha=alpha,
        task_context=context,
    ).process()


def process_safely(log, instancie, solver, w, targets_by_file, alpha, context=None):
    """Execute uma tarefa sem propagar exceções não desserializáveis pelo MPI."""

    try:
        process(log, instancie, solver, w, targets_by_file, alpha, context)
    except Exception as error:
        return {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
    return None
