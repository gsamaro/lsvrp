import pandas as pd

import constants
from src.reports import utils

ARTICLE_LABELS = {
    "[0.3, 0.3, 0.1, 0.2, 0.1]": "$w_{1}$",
    "[0.25, 0.25, 0.25, 0.125, 0.125]": "$w_{2}$",
    "[0.3, 0.3, 0.1, 0.1, 0.2]": "$w_{3}$",
    "[0.2, 0.5, 0.1, 0.1, 0.1]": "$w_{4}$",
    "[0.35, 0.35, 0.1, 0.1, 0.1]": "$w_{5}$",
    "[0.2, 0.2, 0.2, 0.2, 0.2]": "$w_{6}$",
}


def _read_labels(monkeypatch, weights):
    results = pd.DataFrame(
        {
            "instancia": [1] * len(weights),
            "clientes": [5] * len(weights),
            "weight": weights,
            "weight_hash": [f"hash-{weight}" for weight in weights],
        }
    )
    monkeypatch.setattr(utils.pd, "read_excel", lambda *args, **kwargs: results)
    df = utils.read_results_df()
    return dict(zip(df["weight"], df["weight_label"]))


def test_labels_do_not_depend_on_row_order(monkeypatch):
    weights = list(ARTICLE_LABELS)

    assert _read_labels(monkeypatch, weights) == ARTICLE_LABELS
    assert _read_labels(monkeypatch, weights[::-1]) == ARTICLE_LABELS


def test_labels_do_not_depend_on_which_weights_are_present(monkeypatch):
    weight = "[0.2, 0.2, 0.2, 0.2, 0.2]"

    assert _read_labels(monkeypatch, [weight]) == {weight: "$w_{6}$"}


def test_float_noise_keeps_the_label(monkeypatch):
    weight = (
        "[0.29999999999999993, 0.29999999999999993, 0.1000000000000002, "
        "0.19999999999999996, 0.1]"
    )

    assert _read_labels(monkeypatch, [weight]) == {weight: "$w_{1}$"}


def test_unlisted_weight_is_labelled_with_its_vector(monkeypatch):
    weight = "[0.1, 0.1, 0.1, 0.6, 0.1]"

    assert _read_labels(monkeypatch, [weight]) == {
        weight: "$(0.1, 0.1, 0.1, 0.6, 0.1)$"
    }


def test_every_experiment_weight_has_a_number():
    labels = [utils.weight_label(str(w)) for w in constants.WEIGHTS_OPTIMIZE]

    assert sorted(labels) == sorted(ARTICLE_LABELS.values())
