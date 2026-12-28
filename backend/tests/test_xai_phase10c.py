"""Checks for overconfident explanations and confidence diagnostics."""

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import Audit, Options, Output, Sampling
from backend.app.pipeline.xai.faithfulness import agreement
from backend.app.pipeline.xai.report_language import (
    leader_text,
    ranking_summary,
    warnings,
)
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.stability import assess, effective_rows, summarize
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


def manual(reference, draws, k):
    names = [f"F{i}" for i in range(len(reference))]
    output = Output(
        label="prediction",
        importance=dict(zip(names, reference, strict=True)),
        examples=[],
        max_residual=0,
    )
    return summarize(
        output,
        dict(zip(names, np.asarray(draws, dtype=float).T, strict=True)),
        np.eye(len(draws)),
        k,
    )


def test_same_top_set_but_leader_changes():
    result = manual(
        [4, 3, 0, 0], [[5, 2, 0, 0], [3, 4, 0, 0], [2, 5, 0, 0], [6, 1, 0, 0]], 2
    )
    assert result.mean_overlap == 1
    e = result.evidence
    assert e.leader == "F0" and (e.outright_first, e.tied_first) == (2, 0)
    assert (e.margin_p05, e.margin_p95) == pytest.approx(
        np.quantile([3, -1, -3, 5], [0.05, 0.95])
    )
    assert "2 of 4" in leader_text(result, 4)


def test_shared_zeroes_cannot_inflate_seed_comparisons():
    a = dict(zip("abcdef", [1, 0, 0, 0, 0, 0], strict=True))
    b = dict(zip("abcdef", [0, 1, 0, 0, 0, 0], strict=True))
    assert agreement(a, b)["overlap"] == 0
    assert agreement(a, a)["k"] == 1
    b["a"] = 2
    assert agreement(a, b)["overlap"] == agreement(b, a)["overlap"] == 0.5


def test_zeroes_cannot_fill_places():
    r = manual([2, 1, 0, 0], [[4, 0, 0, 0], [0, 2, 0, 0]], 2)
    assert r.mean_overlap == 0.5 and r.evidence.filled_places == 2
    assert r.features["F2"].top_k_frequency == r.features["F3"].top_k_frequency == 0
    assert r.features["F0"].top_k_frequency == 0.5
    r = manual([2, 0, 0, 0], [[2, 0, 0, 0], [2, 0, 0, 0]], 2)
    assert r.evidence.places == 1 and r.mean_overlap == 1


@pytest.mark.parametrize("value", [0, 3])
def test_constant_scores_cannot_be_called_stable(value):
    r = manual([value] * 4, [[value] * 4] * 5, 2)
    assert r.mean_overlap is None and r.evidence.overlap_p95 is None
    assert r.evidence.leader is None and r.evidence.outright_first is None
    assert r.evidence.filled_places == 0
    assert all(f.top_k_frequency == 0 for f in r.features.values())
    assert "no usable ranking" in " ".join(ranking_summary(r, 5))


def test_flat_resamples_and_ties_are_not_wins():
    r = manual(
        [3, 2, 1, 0],
        [[0, 0, 0, 0], [4, 4, 4, 0], [5, 5 - 1e-13, 1, 0], [6, 1, 0, 0]],
        2,
    )
    assert r.defined_correlations == 3
    assert r.evidence.outright_first == 1 and r.evidence.tied_first == 2
    assert r.features["F0"].top_k_frequency == pytest.approx((2 / 3 + 1 + 1) / 4)
    tie = manual([3, 3, 1, 0], [[3, 4, 1, 0]], 2)
    assert tie.evidence.leader is None
    assert "shared first" in leader_text(tie, 1)


def test_weight_concentration():
    design = Sampling(
        strategy="group",
        scope="final_test",
        population=1000,
        breakdown="group",
        counts=[992, 8],
        selected=[2, 8],
        stratum_ids=[0, 0] + [1] * 8,
        weights=[496, 496] + [1] * 8,
    )
    assert effective_rows(design) == pytest.approx(1000**2 / (2 * 496**2 + 8))
    a = SimpleNamespace(
        options=Options(),
        seed=42,
        sampling=design,
        explained_indices=list(range(10)),
        schema_version=15,
        outputs=[SimpleNamespace(importance={"a": 1, "b": 2})],
    )
    result = assess(a, None)
    assert result.status == "skipped" and "effective" in result.reason


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    p = dataset(0)
    model = XGBRegressor(n_estimators=8, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path_factory.mktemp("stability-review"), p, model, "xgboost")
    return p, model, path


@pytest.mark.parametrize(
    "settings",
    [{"entity_column": "group"}, {"entity_column": "missing"}, {"time_column": "a"}],
)
def test_dependent_rows_keep_original_evaluation(fitted, settings):
    p, model, path = fitted
    original = path.read_bytes()
    folder = run_audit(path, p, model=model, options=Options(**settings))
    a = read(folder)
    assert a.status == "completed" and a.stability.status == "skipped"
    assert path.read_bytes() == original and verify_bundle(folder)["reports_reproduced"]
    assert "Ranking stability was not measured" in (folder / "audit.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_repeatability_and_all_renderings(fitted, level):
    p, m, path = fitted
    folder = run_audit(
        path,
        p,
        model=m,
        options=Options(report_level=level, local=0, sample=35, quantile_bins=3),
    )
    a = read(folder)
    assert (
        a.stability.status == "completed"
        and verify_bundle(folder)["reports_reproduced"]
    )
    r = a.stability.rankings[0]
    assert r.evidence.leader and r.evidence.outright_first <= 100
    for file in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / file).read_text(encoding="utf-8")
        assert "ranked first on its own" in text
        if level != "summary":
            assert (
                "effective sample size" in text and "strongest competing factor" in text
            )
    # Independent stratified calculation with explicit repeats of each stored row.
    other = read(
        run_audit(
            path,
            p,
            model=m,
            options=Options(sample=35, quantile_bins=3, local=35, batch_size=4),
        )
    )
    assert a.stability == other.stability
    names = list(a.outputs[0].importance)
    vals = np.abs(
        [[row.contributions[c] for c in names] for row in other.outputs[0].examples]
    )
    rng = np.random.default_rng(a.seed)
    draws = np.zeros((100, len(names)))
    for i, size in enumerate(a.sampling.selected):
        idx = np.flatnonzero(np.asarray(a.sampling.stratum_ids) == i)
        for j in range(100):
            copies = rng.multinomial(size, [1 / size] * size)
            draws[j] += (
                np.repeat(vals[idx], copies, axis=0).mean(axis=0)
                * a.sampling.counts[i]
                / a.sampling.population
            )
    lead = names.index(r.evidence.leader)
    delta = draws[:, lead] - np.delete(draws, lead, axis=1).max(axis=1)
    assert r.evidence.outright_first == int((delta > 0).sum())
    assert [r.evidence.margin_p05, r.evidence.margin_p95] == pytest.approx(
        np.quantile(delta, [0.05, 0.95])
    )


def test_invalid_evidence_rejected(fitted):
    p, m, path = fitted
    a = read(run_audit(path, p, model=m))
    for field, value in [
        ("leader", "fake"),
        ("places", 20),
        ("filled_places", 10000),
        ("outright_first", 101),
        ("margin_p95", -1000),
        ("overlap_p05", None),
    ]:
        raw = a.model_dump()
        raw["stability"]["rankings"][0]["evidence"][field] = value
        with pytest.raises(ValidationError):
            Audit.model_validate(raw)


def test_warnings_when_mean_hides_variation(fitted):
    p, m, path = fitted
    a = read(run_audit(path, p, model=m))
    r = a.stability.rankings[0]
    r.mean_overlap = 0.9
    r.evidence.overlap_p05 = 0.5
    r.evidence.outright_first = 55
    report = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    titles = {title for title, _, _ in warnings(a, report)}
    assert {
        "First place is uncertain",
        "Some samples had different leading factors",
    } <= titles
