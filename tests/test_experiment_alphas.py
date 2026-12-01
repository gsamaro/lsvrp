"""``solver.alphas``: the alpha values of an experiment, instead of ``constants.ALPHA``."""

import copy
import json
from pathlib import Path

import pytest

from config.config import Config
from constants import ALPHA
from src.process.ExperimentRunner import experiment_fingerprint
from src.process.WorkerProcess import WorkerProcess

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.json"


def _config(**solver):
    configured = json.loads(CONFIG.read_text(encoding="utf-8"))
    configured.pop("experiments", None)
    configured["solver"].update(solver)
    return Config.normalize(configured)


def _worker():
    return WorkerProcess.__new__(WorkerProcess)


def test_without_the_option_the_constant_is_used(monkeypatch):
    monkeypatch.setattr(Config, "_data", _config())

    assert Config.get_nested("solver", "alphas") is None
    assert _worker()._resolve_alphas() == ALPHA


def test_the_option_sets_the_alphas_and_the_number_of_tasks(monkeypatch):
    monkeypatch.setattr(Config, "_data", _config(alphas=[0.01, 0.99]))
    worker = _worker()

    assert worker._resolve_alphas() == [0.01, 0.99]
    assert worker.count_tasks(["a", "b", "c"]) == 3 * len(worker._resolve_weights()) * 2


@pytest.mark.parametrize("value", [[], [1.5], [-0.1], [0.5, 0.5], [True], ["0.5"], 0.5])
def test_invalid_alphas_are_rejected(value):
    with pytest.raises(ValueError, match="solver.alphas"):
        _config(alphas=value)


def test_unset_alphas_keep_the_fingerprint_and_set_ones_change_it():
    configured = _config()
    legacy = copy.deepcopy(configured)
    del legacy["solver"]["alphas"]

    assert experiment_fingerprint(configured) == experiment_fingerprint(legacy)
    assert experiment_fingerprint(_config(alphas=[0.01])) != experiment_fingerprint(configured)
