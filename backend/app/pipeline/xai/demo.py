"""Run with python -m backend.app.pipeline.xai.demo. Uses synthetic data only."""

from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Options
from .runner import run_audit


def main():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(500, 3)), columns=["signal", "noise", "offset"])
    df["cohort"] = rng.integers(0, 2, len(df))
    df["outcome"] = (df.signal + df.offset + rng.normal(size=len(df)) > 0).astype(int)
    p = prepare_dataset(df, target_column="outcome", task_type="classification")
    model = XGBClassifier(n_estimators=15, n_jobs=1).fit(p.X_train_raw, p.y_train)
    name = type(model).__name__
    X = p.X_validation_raw
    scores = evaluate_models(
        p,
        selected_model=name,
        primary_metric="accuracy",
        predictions={name: model.predict(X)},
        probabilities={name: model.predict_proba(X)},
        probability_classes=model.classes_,
    )
    ev = EvaluationArtifact(
        run_id=uuid4(), attempt_id=uuid4(), engine="xgboost", result=scores
    )
    path = Path(mkdtemp(prefix="xai-demo-")) / "evaluation.json"
    path.write_text(ev.model_dump_json(indent=2), encoding="utf-8")
    folder = run_audit(
        path,
        p,
        model=model,
        options=Options(segments=["cohort"], local=3),
        profile={"dataset": "Synthetic example", "rows": len(df)},
        route={
            "rationale": "Standalone XGBoost demonstration",
            "exclusions": "Router not invoked",
        },
    )
    print(folder / "audit.html")


if __name__ == "__main__":
    main()
