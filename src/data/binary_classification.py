"""Fixed binary tasks for the Gaussian KAN comparison."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import TensorDataset

from src.paths import DATA_DIR, project_path


@dataclass(frozen=True)
class BinarySplits:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    columns: tuple[str, ...]
    hidden_pair: tuple[int, int] | None = None


def _partition(x, y):
    return TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32))


def synthetic_task(task: str, seed: int) -> BinarySplits:
    rng = np.random.default_rng(seed)
    sizes = (2048, 512, 2048)
    hidden_pair = None
    if task == "circles":
        y = rng.integers(0, 2, sum(sizes))
        angle = rng.uniform(0, 2 * np.pi, len(y))
        x = (0.5 + 0.5 * y[:, None]) * np.column_stack((np.cos(angle), np.sin(angle)))
        x += rng.normal(0, 0.10, x.shape)
    elif task == "xor":
        hidden_pair = tuple(sorted(map(int, rng.choice(12, size=2, replace=False))))
        x = rng.normal(size=(sum(sizes), 12))
        i, j = hidden_pair
        y = (x[:, i] * x[:, j] > 0).astype(float)
    else:
        raise ValueError(f"Unknown synthetic task {task!r}")
    x = StandardScaler().fit(x[:sizes[0]]).transform(x)
    cuts = np.cumsum(sizes[:-1])
    parts = [_partition(features, labels) for features, labels in zip(np.split(x, cuts), np.split(y, cuts))]
    return BinarySplits(*parts, tuple(f"x{i}" for i in range(x.shape[1])), hidden_pair)


ADULT_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
ADULT_SHA256 = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"
ADULT_COLUMNS = (
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week",
    "native-country", "income",
)
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]


def _read_adult(archive: ZipFile, name: str):
    with archive.open(name) as stream:
        frame = pd.read_csv(stream, names=ADULT_COLUMNS, skipinitialspace=True, comment="|")
    labels = frame.pop("income").str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    if labels.isna().any():
        raise ValueError(f"Unrecognized Adult income label in {name}")
    return frame, labels.to_numpy()


def adult_task(root: Path = DATA_DIR, *, download: bool = False) -> BinarySplits:
    path = project_path(root) / "adult.zip"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Place the UCI archive at {path} or set DOWNLOAD_ADULT=True")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "adult.zip"
            urlretrieve(ADULT_URL, staged)
            if sha256(staged.read_bytes()).hexdigest() != ADULT_SHA256:
                raise ValueError("Unexpected Adult download checksum")
            staged.replace(path)
    if sha256(path.read_bytes()).hexdigest() != ADULT_SHA256:
        raise ValueError("Expected the original UCI adult.zip")
    with ZipFile(path) as archive:
        source, labels = _read_adult(archive, "adult.data")
        test, test_labels = _read_adult(archive, "adult.test")
    train, val = train_test_split(np.arange(len(source)), test_size=0.2, stratify=labels, random_state=42)
    categories = [name for name in source.columns if name not in NUMERIC]
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    encoder.fit(source.iloc[train])
    return BinarySplits(
        _partition(encoder.transform(source.iloc[train]), labels[train]),
        _partition(encoder.transform(source.iloc[val]), labels[val]),
        _partition(encoder.transform(test), test_labels),
        tuple(encoder.get_feature_names_out()),
    )
