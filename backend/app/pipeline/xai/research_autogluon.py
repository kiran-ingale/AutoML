"""Supplementary real-data adapter check, separate from the primary study."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, Options
from .research_datasets import load_data
from .research_study import prepare
from .runner import run_audit
from .verification import verify_bundle


def check_wrappers(source, output):
    from autogluon.tabular import TabularPredictor

    frame, info = load_data(source, "concrete")
    p, _ = prepare(frame, info)
    outcomes = {}
    for case in ("GBM", "CAT", "XGB", "bag"):
        folder = output / case
        folder.mkdir(parents=True)
        family = "GBM" if case == "bag" else case
        rounds = {"GBM": "num_boost_round", "CAT": "iterations", "XGB": "n_estimators"}[
            family
        ]
        model = TabularPredictor(
            label="target",
            problem_type="regression",
            path=str(folder / "model"),
            verbosity=0,
        ).fit(
            p.X_train_raw.assign(target=p.y_train),
            hyperparameters={family: {rounds: 10}},
            num_bag_folds=2 if case == "bag" else 0,
            fit_weighted_ensemble=False,
            num_cpus=1,
            num_gpus=0,
        )
        best = model.model_best
        scores = evaluate_models(
            p,
            selected_model=best,
            primary_metric="root_mean_squared_error",
            predictions={best: model.predict(p.X_validation_raw).to_numpy()},
        )
        evaluation = EvaluationArtifact(
            run_id=uuid4(),
            attempt_id=uuid4(),
            engine="autogluon.tabular",
            result=scores,
        )
        path = folder / "evaluation.json"
        path.write_text(evaluation.model_dump_json(), encoding="utf-8")
        bundle = run_audit(
            path,
            p,
            model=model,
            profile=dict(info, purpose="Concrete wrapper compatibility only."),
            route={"rationale": "Fixed AutoGluon configuration. Router disabled."},
            options=Options(
                local=0,
                individual_examples="exclude",
                sample=128,
                report_level="standard",
            ),
        )
        audit = Audit.model_validate_json((bundle / "explanation.json").read_bytes())
        outcomes[case] = {
            "selected": best,
            "status": audit.status,
            "reason": audit.reason,
            "report": (bundle / "audit.html").relative_to(output).as_posix(),
            "verification": verify_bundle(bundle),
        }
        (output / "adapters.json").write_text(
            json.dumps(outcomes, indent=2), encoding="utf-8"
        )
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[4]):
        parser.error("Use an output directory outside the repository")
    print(json.dumps(check_wrappers(args.source, args.output.resolve())))
