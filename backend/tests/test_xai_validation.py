import hashlib
import json
from pathlib import Path

from PIL import Image

from backend.app.pipeline.xai.validation import validate_dataset


def test_real_dataset_report_and_plots(tmp_path):
    result = validate_dataset(tmp_path, "iris")
    assert result["status"] == "completed"
    assert result["max_persisted_residual"] < 1e-4
    assert result["stability"]["sample_rows"] < result["rows_explained"]
    report = tmp_path / result["report"]
    manifest = json.loads((report.parent / "manifest.json").read_text())
    assert any(name.startswith("plots/") for name in manifest)
    assert "feature_importance.csv" in manifest
    for name, digest in manifest.items():
        path = report.parent / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if path.suffix == ".png":
            with Image.open(path) as im:
                assert im.width > 300 and im.height > 200
                im.verify()
            assert f'src="{name}"' in report.read_text()
    for kind in [
        "importance",
        "beeswarm",
        "waterfall",
        "dependence",
        "class_distribution",
    ]:
        assert any(Path(name).name.startswith(kind) for name in manifest)
    assert len(result["stability"]["comparisons"]) == 6


def test_plot_failure_preserves_evaluation(tmp_path, monkeypatch):
    from xgboost import XGBRegressor

    from backend.app.pipeline.xai.runner import run_audit
    from backend.tests.test_xai import dataset, read, save

    prepared = dataset(0)
    model = XGBRegressor(n_estimators=3, n_jobs=1).fit(
        prepared.X_train_raw, prepared.y_train
    )
    source = save(tmp_path, prepared, model, "xgboost")
    original = source.read_bytes()

    def broken(*args, **kwargs):
        raise RuntimeError("simulated chart failure")

    monkeypatch.setattr("backend.app.pipeline.xai.visualizations.render", broken)
    folder = run_audit(source, prepared, model=model, plots=True)
    audit = read(folder)
    assert audit.status == "completed"
    assert any("Charts incomplete" in note for note in audit.limitations)
    assert (folder / "audit.html").is_file()
    assert source.read_bytes() == original


def test_verifier_rejects_tampering(tmp_path):
    import pytest
    from xgboost import XGBRegressor

    from backend.app.pipeline.xai.runner import run_audit
    from backend.app.pipeline.xai.verification import verify_bundle
    from backend.tests.test_xai import dataset, save

    prepared = dataset(0)
    model = XGBRegressor(n_estimators=3, n_jobs=1).fit(
        prepared.X_train_raw, prepared.y_train
    )
    source = save(tmp_path, prepared, model, "xgboost")
    folder = run_audit(source, prepared, model=model)
    assert verify_bundle(folder)["evaluation_verified"]
    (folder / "audit.html").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        verify_bundle(folder)
