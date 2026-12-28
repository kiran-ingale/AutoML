"""Run one synthetic XGBoost audit in a fresh process for each measurement."""

import argparse
import json
import tempfile
import threading
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, Options
from .runner import run_audit
from .verification import verify_bundle


def benchmark(folder, rows, width, batch, *, stress=False):
    import psutil
    from xgboost import XGBClassifier

    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        rng.standard_normal(size=(rows, width), dtype=np.float32)
        if stress
        else rng.normal(size=(rows, width)).astype("float32"),
        columns=[f"x{i}" for i in range(width)],
    )
    frame["target"] = (frame.x0 + frame.x1 > 1.8).astype(int)
    p = prepare_dataset(frame, target_column="target", task_type="classification")
    m = XGBClassifier(n_estimators=12, max_depth=3, n_jobs=1, random_state=42).fit(
        p.X_train_raw, p.y_train
    )
    test = p.X_validation_raw
    name = type(m).__name__
    result = evaluate_models(
        p,
        selected_model=name,
        primary_metric="accuracy",
        predictions={name: m.predict(test)},
        probability_classes=m.classes_,
        probabilities={name: m.predict_proba(test)},
    )
    ev = EvaluationArtifact(
        run_id=uuid4(), attempt_id=uuid4(), engine="xgboost", result=result
    )
    path = folder / "evaluation.json"
    path.write_text(ev.model_dump_json(), encoding="utf-8")
    original = path.read_bytes()
    options = Options(
        sample=2000,
        local=0 if stress else 2,
        individual_examples="exclude" if stress else "ask",
        adaptive_sample=stress,
        report_level="standard" if stress else "detailed",
        batch_size=batch if batch is not None else 256,
    )
    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = base
    stop = threading.Event()

    def track():
        nonlocal peak
        while not stop.wait(0.005):
            peak = max(peak, proc.memory_info().rss)

    worker = threading.Thread(target=track)
    worker.start()
    start = perf_counter()
    try:
        bundle = run_audit(path, p, model=m, options=options)
        elapsed = perf_counter() - start
    finally:
        stop.set()
        worker.join()
    audit = Audit.model_validate_json((bundle / "explanation.json").read_bytes())
    if (
        path.read_bytes() != original
        or audit.status != "completed"
        or not verify_bundle(bundle)["reports_reproduced"]
    ):
        raise RuntimeError(audit.reason or "Report verification failed")
    return {
        "rows": rows,
        "versions": audit.versions,
        "stability": audit.stability.status,
        "width": width,
        "sample": len(audit.explained_indices),
        "batch": audit.performance.batch_rows,
        "steps": {k: round(v, 3) for k, v in audit.performance.seconds.items()},
        "seconds": round(elapsed, 3),
        "rss_growth_mib": round((peak - base) / 2**20, 2),
        "peak_mib": round(peak / 2**20, 2),
        "residual": audit.outputs[0].max_residual,
        "top": sorted(
            audit.outputs[0].importance,
            key=audit.outputs[0].importance.get,
            reverse=True,
        )[:3],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--width", type=int, default=450)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if (
        args.rows < 2
        or args.width < 2
        or args.rows > 500_000
        or args.width > 2000
        or args.rows * (args.width + 1) > 10_000_000
    ):
        parser.error(
            "Choose 2–500000 rows, 2–2000 features and at most ten million cells including the target."
        )
    with tempfile.TemporaryDirectory() as tmp:
        print(
            json.dumps(
                benchmark(
                    Path(tmp), args.rows, args.width, args.batch, stress=args.stress
                )
            )
        )
