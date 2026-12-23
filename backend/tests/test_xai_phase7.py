"""Phase 7 compares batched and single-call results on real fitted trees."""

from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai import trees
from backend.app.pipeline.xai.contracts import Audit, Options
from backend.app.pipeline.xai.diagnostics import duplicate_checks
from backend.app.pipeline.xai.performance import batch_plan
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("engine", ["xgboost", "lightgbm", "catboost"])
def test_native_batches(tmp_path, classes, engine):
    if engine == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        model = (LGBMClassifier if classes else LGBMRegressor)(
            n_estimators=4, n_jobs=1, verbosity=-1
        )
    elif engine == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        model = (CatBoostClassifier if classes else CatBoostRegressor)(
            iterations=4, thread_count=1, allow_writing_files=False, verbose=False
        )
    else:
        model = (XGBClassifier if classes else XGBRegressor)(n_estimators=4, n_jobs=1)
    p = dataset(classes)
    model.fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, engine)

    def run(size):
        return read(
            run_audit(
                path,
                p,
                model=model,
                options=Options(
                    batch_size=size,
                    quantile_bins=4,
                    sample=17,
                    local=17,
                    stability_repeats=20,
                ),
            )
        )

    left, right = run(17), run(4)
    assert left.status == right.status == "completed", right.reason
    assert left.performance.batches == 1 and right.performance.batches == 5
    assert right.performance.array_bytes < left.performance.array_bytes
    assert left.explained_indices == right.explained_indices
    assert (
        left.sampling == right.sampling
        and left.predicted_labels == right.predicted_labels
    )
    for a, b in zip(left.outputs, right.outputs, strict=True):
        assert a.label == b.label
        assert a.importance == pytest.approx(b.importance, abs=1e-6)
        for x, y in zip(a.examples, b.examples, strict=True):
            assert x.row_index == y.row_index
            assert x.contributions == pytest.approx(y.contributions, abs=1e-6)
            assert x.baseline == pytest.approx(y.baseline, abs=1e-6)
            assert x.output == pytest.approx(y.output, abs=1e-6)
    assert left.stability == right.stability
    assert left.stability.status == right.stability.status == "completed"


@pytest.fixture
def case(tmp_path):
    p = dataset(2)
    model = XGBClassifier(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    return save(tmp_path, p, model, "xgboost"), p, model


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_budget_reduces_sample_and_reports(case, level):
    path, p, model = case
    opts = Options(
        adaptive_sample=True,
        max_contribution_values=160,
        batch_size=6,
        report_level=level,
    )
    folder = run_audit(path, p, model=model, options=opts)
    a = read(folder)
    assert a.status == "completed", a.reason
    assert a.options.sample == 500 and a.performance.sample_limit == 16
    assert a.performance.batches == 3 and len(a.explained_indices) == 16
    assert a.sampling.strategy == "stratified" and min(a.sampling.selected) > 0
    assert "explanation" in a.performance.seconds
    for file in ["audit.html", "audit-print.html", "audit.md"]:
        text = (folder / file).read_text(encoding="utf-8")
        assert "16 of 48 test rows" in text and "Resource limits reduced" in text
    assert verify_bundle(folder)["reports_reproduced"]
    data = a.model_dump()
    data["performance"]["batches"] += 1
    with pytest.raises(ValidationError, match="Batch evidence"):
        Audit.model_validate(data)


@pytest.mark.parametrize(
    "kwargs,status",
    [
        ({"max_analysis_seconds": 1e-12}, "unavailable"),
        ({"max_array_bytes": 1}, "unsupported"),
        (
            {
                "adaptive_sample": True,
                "sampling": "full",
                "max_contribution_values": 160,
            },
            "unsupported",
        ),
        ({"adaptive_sample": True, "max_array_bytes": 1}, "unsupported"),
    ],
)
def test_limits_preserve_evaluation(case, kwargs, status):
    path, p, model = case
    original = path.read_bytes()
    folder = run_audit(path, p, model=model, options=Options(**kwargs))
    a = read(folder)
    assert a.status == status and not a.outputs and a.reason
    assert path.read_bytes() == original and verify_bundle(folder)["reports_reproduced"]


def test_memory_limited_batch(case):
    path, p, model = case
    opts = Options(max_array_bytes=48 * 4 * 8 + 3 * 11 * 8)
    assert batch_plan(opts, 48, 4, 1, 4) == (3, opts.max_array_bytes)
    a = read(run_audit(path, p, model=model, options=opts))
    assert a.performance.batches == 16 and len(a.explained_indices) == 48


def test_partial_batch_failure(case, monkeypatch):
    path, p, model = case
    original = path.read_bytes()
    native = trees._native
    calls = []

    def fail_second(*args):
        calls.append(len(args[2]))
        if len(calls) == 2:
            raise MemoryError("private")
        return native(*args)

    monkeypatch.setattr(trees, "_native", fail_second)
    a = read(run_audit(path, p, model=model, options=Options(batch_size=7)))
    assert calls == [7, 7] and a.status == "failed" and "private" not in a.reason
    assert not a.outputs and not a.explained_indices and a.sampling is None
    assert original == path.read_bytes()


def test_duplicate_prefix_and_missing():
    train = pd.DataFrame(
        {"a": [1, 1, 1, 2], "b": [None, None, "x", "y"], "c": [0, 0, 1, 2]}
    )
    test = pd.DataFrame(
        {"a": [1, 1, 1, 1, 2], "b": [None, None, "x", "x", "y"], "c": [0, 0, 1, 2, 9]}
    )
    found = []
    duplicate_checks(
        lambda *args, **kwargs: found.append(kwargs),
        SimpleNamespace(limitations=[]),
        SimpleNamespace(X_train_raw=train, X_validation_raw=test),
        train,
    )
    assert found == [{"matches": 3, "distinct_patterns": 2, "training_rows_checked": 4}]


def test_optional_diagnostic_limits(case):
    path, p, model = case
    a = read(
        run_audit(
            path,
            p,
            model=model,
            options=Options(
                max_proxy_cells=0,
                max_class_rate_checks=0,
                protected=["group"],
                minimum_group=5,
            ),
        )
    )
    assert a.status == "completed"
    assert any("Proxy screening reached" in x for x in a.limitations)
    assert any("Class-specific checks reached" in f.detail for f in a.findings)
    assert any("group_loss" in f.measures for f in a.findings)


def test_timeout_between_batches(case, monkeypatch):
    path, p, model = case
    clock = [0.0]
    monkeypatch.setattr(
        "backend.app.pipeline.xai.performance.perf_counter", lambda: clock[0]
    )
    native = trees._native

    def slow(*args):
        clock[0] += 2
        return native(*args)

    monkeypatch.setattr(trees, "_native", slow)
    folder = run_audit(
        path, p, model=model, options=Options(batch_size=4, max_analysis_seconds=1)
    )
    a = read(folder)
    assert a.status == "unavailable" and "time budget" in a.reason
    assert a.performance.batches == 1 and not a.outputs
    assert verify_bundle(folder)["reports_reproduced"]


def test_automatic_memory_reduction(case):
    path, p, model = case
    opts = Options(max_array_bytes=16 * (4 * 12 + 11), adaptive_sample=True)
    a, b = [read(run_audit(path, p, model=model, options=opts)) for _ in range(2)]
    assert a.status == "completed" and len(a.explained_indices) == 12
    assert a.explained_indices == b.explained_indices
    assert a.performance.array_bytes <= opts.max_array_bytes
