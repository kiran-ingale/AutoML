"""Check report meaning even when the file checksums have been refreshed."""

import hashlib
import json
from pathlib import Path

import pytest
from xgboost import XGBClassifier

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, save


@pytest.fixture
def bundle(tmp_path):
    p = dataset(2)
    m = XGBClassifier(n_jobs=1, n_estimators=4).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    return run_audit(path, p, model=m, options=Options(individual_examples="include"))


def refresh(folder: Path, file):
    manifest = folder / "manifest.json"
    hashes = json.loads(manifest.read_bytes())
    if file.exists():
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    else:
        del hashes[file.name]
    manifest.write_text(json.dumps(hashes), encoding="utf-8")


@pytest.mark.parametrize("name", ["audit.html", "audit-print.html", "audit.md"])
@pytest.mark.parametrize(
    "old,new",
    [
        (
            "Selected XGBClassifier | accuracy ",
            "Selected XGBClassifier | accuracy 0.01 (previously) ",
        ),
        ("Original sources have not been fully verified", "Everything was verified"),
        ("Example from row ", "Example from row 9999"),
        (
            "The most influential factors were ",
            "The most influential factors were fake, ",
        ),
        ("Baseline class_prior", "Baseline other_model"),
    ],
)
def test_wrong_content_with_valid_hash(bundle, name, old, new):
    file = bundle / name
    body = file.read_text(encoding="utf-8")
    assert old in body
    file.write_text(body.replace(old, new, 1), encoding="utf-8")
    refresh(bundle, file)
    with pytest.raises(ValueError, match="Report content"):
        verify_bundle(bundle)


@pytest.mark.parametrize("name", ["audit-print.html", "report-context.json"])
def test_required_files(bundle, name):
    file = bundle / name
    file.unlink()
    refresh(bundle, file)
    with pytest.raises(ValueError, match="Missing"):
        verify_bundle(bundle)


def test_context_scores_against_original(bundle):
    file = bundle / "report-context.json"
    data = json.loads(file.read_bytes())
    data["scores"][1]["metrics"]["accuracy"]["value"] = 0.001
    file.write_text(json.dumps(data), encoding="utf-8")
    refresh(bundle, file)
    with pytest.raises(ValueError, match="Model scores"):
        verify_bundle(bundle)


def test_csv_against_explanation(tmp_path):
    p = dataset(2)
    m = XGBClassifier(n_jobs=1, n_estimators=4).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    folder = run_audit(path, p, model=m, plots=True, options=Options(local=0))
    file = folder / "feature_importance.csv"
    file.write_text(
        "output,feature,mean_absolute_contribution\n1,wrong,0.2\n", encoding="utf-8"
    )
    refresh(folder, file)
    with pytest.raises(ValueError, match="Importance CSV"):
        verify_bundle(folder)
