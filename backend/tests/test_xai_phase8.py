"""Small fixtures exercise the Phase 8 pilots without fetching external datasets."""

import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from backend.app.pipeline.xai import research_benchmarks as runs
from backend.app.pipeline.xai import research_datasets as data


def packed(files):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return stream.getvalue()


def fixture_zip(tmp_path, monkeypatch, key, files, n, width):
    blob = packed(files)
    (tmp_path / f"{key}.zip").write_bytes(blob)
    slug, _, _, _, labels = data.SOURCES[key]
    monkeypatch.setitem(
        data.SOURCES, key, (slug, hashlib.sha256(blob).hexdigest(), n, width, labels)
    )


@pytest.mark.parametrize("key", list(data.SOURCES))
def test_offline_and_changed_snapshot(tmp_path, key):
    with pytest.raises(FileNotFoundError):
        data.archive(tmp_path, key)
    path = tmp_path / f"{key}.zip"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_data(tmp_path, key, download=True)
    assert path.read_bytes() == b"changed"


def test_download_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"truncated")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        data.archive(tmp_path, "bike", True)
    assert not list(tmp_path.iterdir())


def test_income_split_and_missing(tmp_path, monkeypatch):
    row = "40, ?, 121, Bachelors, 13, married, teacher, family, A, M, 0, 0, 40, US, "
    fixture_zip(
        tmp_path,
        monkeypatch,
        "adult",
        {"adult.data": row + "<=50K\n", "adult.test": "|Header\n" + row + ">50K.\n"},
        2,
        14,
    )
    frame, info = data.load_data(tmp_path, "adult")
    assert frame.target.tolist() == [0, 1]
    assert info["missing"] == {"workclass": 2}
    assert runs.development_rows(frame, info).index.tolist() == [0]


def test_bank_excludes_duration(tmp_path, monkeypatch):
    bank = packed(
        {"bank-full.csv": "age;job;duration;y\n20;unknown;13;yes\n30;teacher;2;no\n"}
    )
    fixture_zip(tmp_path, monkeypatch, "bank", {"bank.zip": bank}, 2, 2)
    frame, info = data.load_data(tmp_path, "bank")
    assert list(frame) == ["age", "job", "target"]
    assert info["unknown_cells"] == 1 and info["missing"] == {}


@pytest.mark.parametrize("total", [8, 9])
def test_bike_leakage_and_timing(tmp_path, monkeypatch, total):
    hourly = (
        "instant,dteday,hr,yr,casual,registered,cnt\n1,2011-01-01,3,0,2,5,7\n2,2012-01-01,4,1,3,5,"
        + str(total)
    )
    fixture_zip(tmp_path, monkeypatch, "bike", {"hour.csv": hourly}, 2, 2)
    if total != 8:
        with pytest.raises(ValueError, match="rental totals"):
            data.load_data(tmp_path, "bike")
        return
    frame, info = data.load_data(tmp_path, "bike")
    assert list(frame) == ["hr", "yr", "target"]
    assert runs.development_rows(frame, info).yr.tolist() == [0]


def test_har_overlap_rejected(tmp_path, monkeypatch):
    files = {"UCI HAR Dataset/features.txt": "1 signal\n"}
    for part in ("train", "test"):
        for key in ("X", "y", "subject"):
            files[f"UCI HAR Dataset/{part}/{key}_{part}.txt"] = "1\n2\n3\n"
    fixture_zip(
        tmp_path, monkeypatch, "har", {"UCI HAR Dataset.zip": packed(files)}, 6, 1
    )
    with pytest.raises(ValueError, match="participant split"):
        data.load_data(tmp_path, "har")


def test_development_cap_and_reproducibility():
    frame = pd.DataFrame({"target": np.arange(12000) % 3})
    info = {"class_names": ["a", "b", "c"], "training_prefix": 9500}
    first = runs.development_rows(frame, info)
    assert first.equals(runs.development_rows(frame, info))
    assert first.index.max() < 9500 and len(first) == 6000
    assert first.target.value_counts().tolist() == [2000] * 3


def test_verified_pilot_and_no_overwrite(tmp_path, monkeypatch):
    rng = np.random.default_rng(72)
    frame = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    frame["target"] = frame.a + frame.b
    monkeypatch.setattr(
        runs,
        "load_data",
        lambda *args, **kwargs: (frame, {"rows": 400, "class_names": None}),
    )
    result = runs.pilot(tmp_path, tmp_path, "concrete")
    assert result["pilot_rows"] == 320 and result["test_rows"] == 64
    assert result["verification"]["trusted_reference_checked"]
    assert result["verification"]["reports_reproduced"]
    report = tmp_path / result["report"]
    assert "Development pilot only" in report.read_text(encoding="utf-8")
    audit = json.loads(report.with_name("explanation.json").read_bytes())
    assert all(not output["examples"] for output in audit["outputs"])
    with pytest.raises(FileExistsError):
        runs.pilot(tmp_path, tmp_path, "concrete")
