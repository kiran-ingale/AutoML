"""Phase 8A public UCI snapshots. Loading is offline unless download is explicit."""

import hashlib
import io
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

# Slug, archive SHA-256, rows, model inputs, ordered class names.
SOURCES = {
    "adult": (
        "2/adult",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
        48842,
        14,
        ["<=50K", ">50K"],
    ),
    "bank": (
        "222/bank+marketing",
        "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
        45211,
        15,
        ["no", "yes"],
    ),
    "concrete": (
        "165/concrete+compressive+strength",
        "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7",
        1030,
        8,
        None,
    ),
    "bike": (
        "275/bike+sharing+dataset",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        17379,
        12,
        None,
    ),
    "har": (
        "240/human+activity+recognition+using+smartphones",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
        10299,
        561,
        ["walking", "upstairs", "downstairs", "sitting", "standing", "lying down"],
    ),
    "cover": (
        "31/covertype",
        "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d",
        581012,
        54,
        [
            "spruce/fir",
            "lodgepole pine",
            "ponderosa pine",
            "cottonwood/willow",
            "aspen",
            "Douglas-fir",
            "krummholz",
        ],
    ),
}


def verify_file(path, digest):
    with path.open("rb") as file:
        checksum = hashlib.sha256()
        while block := file.read(1024 * 1024):
            checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError(
                f"Unexpected SHA-256 for {path.name}. Check the UCI snapshot before use."
            )


def archive(root, name, download=False):
    slug, digest, *_ = SOURCES[name]
    path = Path(root) / f"{name}.zip"
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://archive.ics.uci.edu/static/public/{slug}.zip"
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                staged.open("wb") as file,
            ):
                while chunk := response.read(1024 * 1024):
                    if file.tell() + len(chunk) > 80 * 1024 * 1024:
                        raise ValueError("UCI download exceeded archive limit")
                    file.write(chunk)
            verify_file(staged, digest)
            staged.replace(path)
    verify_file(path, digest)
    return path


def _har(z):
    parts = []
    people = []
    with ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as data:
        prefix = "UCI HAR Dataset/"
        names = [
            line.split(maxsplit=1)
            for line in data.read(prefix + "features.txt").decode().splitlines()
        ]
        for split in ("train", "test"):

            def values(key, split=split):
                return np.loadtxt(
                    io.BytesIO(data.read(f"{prefix}{split}/{key}_{split}.txt"))
                )

            frame = pd.DataFrame(
                values("X"), columns=[f"f{i}_{label}" for i, label in names]
            )
            frame["target"] = values("y").astype(int) - 1
            subjects = values("subject")
            if len(subjects) != len(frame):
                raise ValueError("Misaligned participant IDs")
            people.append(set(subjects))
            parts.append(frame)
    if people[0] & people[1] or len(people[0] | people[1]) != 30:
        raise ValueError("Unexpected participant split")
    return pd.concat(parts, ignore_index=True), len(parts[0])


def load_data(root, name, *, download=False):
    slug, digest, rows, width, labels = SOURCES[name]
    info = {
        "dataset": name,
        "source": "https://archive.ics.uci.edu/dataset/" + slug,
        "archive_sha256": digest,
        "class_names": labels,
        "excluded": [],
    }
    with ZipFile(archive(root, name, download)) as z:
        if name == "adult":
            columns = [
                "age",
                "workclass",
                "fnlwgt",
                "education",
                "education_num",
                "marital_status",
                "occupation",
                "relationship",
                "race",
                "sex",
                "capital_gain",
                "capital_loss",
                "hours_per_week",
                "native_country",
                "target",
            ]
            parts = [
                pd.read_csv(
                    z.open(f),
                    names=columns,
                    skipinitialspace=True,
                    na_values=["?"],
                    comment="|",
                )
                for f in ("adult.data", "adult.test")
            ]
            info["training_prefix"] = len(parts[0])
            frame = pd.concat(parts, ignore_index=True)
            frame["target"] = frame.target.str.rstrip(".").map({"<=50K": 0, ">50K": 1})
        elif name == "bank":
            with ZipFile(io.BytesIO(z.read("bank.zip"))) as nested:
                frame = pd.read_csv(nested.open("bank-full.csv"), sep=";")
            frame["target"] = frame.pop("y").map({"no": 0, "yes": 1})
            info["excluded"] = ["duration"]
            info["unknown_cells"] = int(frame.eq("unknown").sum().sum())
        elif name == "concrete":
            frame = pd.read_excel(
                io.BytesIO(z.read("Concrete_Data.xls")), engine="xlrd"
            )
            frame.columns = [
                "cement",
                "slag",
                "fly_ash",
                "water",
                "superplasticizer",
                "coarse_aggregate",
                "fine_aggregate",
                "age_days",
                "target",
            ]
        elif name == "bike":
            frame = pd.read_csv(z.open("hour.csv"))
            if not (frame.casual + frame.registered == frame.cnt).all():
                raise ValueError("Unexpected rental totals")
            times = pd.to_datetime(frame.dteday) + pd.to_timedelta(frame.hr, unit="h")
            if not times.is_monotonic_increasing or not times.is_unique:
                raise ValueError("Unexpected hourly order")
            info["training_prefix"] = int((frame.yr == 0).sum())
            info["excluded"] = ["instant", "dteday", "casual", "registered"]
            frame.rename(columns={"cnt": "target"}, inplace=True)
        elif name == "har":
            frame, info["training_prefix"] = _har(z)
            info["excluded_metadata"] = ["participant ID"]
        else:
            columns = [
                "elevation",
                "aspect",
                "slope",
                "horizontal_hydrology",
                "vertical_hydrology",
                "horizontal_road",
                "hillshade_9",
                "hillshade_12",
                "hillshade_15",
                "horizontal_fire",
            ]
            columns += [f"wilderness_{i + 1}" for i in range(4)] + [
                f"soil_{i + 1}" for i in range(40)
            ]
            frame = pd.read_csv(
                z.open("covtype.data.gz"),
                compression="gzip",
                names=columns + ["target"],
                dtype=np.int32,
            )
            frame["target"] -= 1
    frame = frame.drop(columns=info["excluded"])
    if (
        frame.shape != (rows, width + 1)
        or not frame.columns.is_unique
        or not frame.index.is_unique
    ):
        raise ValueError("Unexpected UCI schema")
    if frame.target.isna().any() or not np.isfinite(frame.target).all():
        raise ValueError("Invalid target")
    if labels and set(frame.target) != set(range(len(labels))):
        raise ValueError("Unexpected classes")
    missing = {k: int(v) for k, v in frame.isna().sum().items() if v}
    info.update(
        rows=rows,
        features=width,
        missing=missing,
        duplicate_rows=int(frame.duplicated().sum()),
        numeric_features=len(frame.select_dtypes(include="number").columns) - 1,
    )
    info["categorical_features"] = width - info["numeric_features"]
    if labels:
        info["class_counts"] = {
            labels[int(i)]: int(n)
            for i, n in frame.target.value_counts().sort_index().items()
        }
    if name == "adult":
        info["group_counts"] = {
            col: {str(k): int(n) for k, n in frame[col].value_counts().items()}
            for col in ["sex", "race"]
        }
    return frame, info
