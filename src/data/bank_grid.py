"""Leakage-controlled splits for the Bank and Electrical Grid classification study."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.binary_classification import BinarySplits, _partition
from src.data.uci_archive import verified_archive
from src.paths import DATA_DIR


@dataclass(frozen=True)
class ClassificationDataset:
    splits: BinarySplits
    manifest: pd.DataFrame
    raw: dict[str, pd.DataFrame]

    @classmethod
    def from_rows(cls, features, labels, partitions):
        if labels.isna().any() or features.isna().any().any():
            raise ValueError("Unexpected missing label or feature")
        numeric = features.select_dtypes(include="number").columns.tolist()
        categorical = features.columns.difference(numeric, sort=False).tolist()
        encoder = ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])
        encoder.fit(features.iloc[partitions[0]])
        raw, tensors, manifest = {}, [], []
        for name, ids in zip(("train", "val", "test"), partitions, strict=True):
            ids = np.sort(ids)
            raw[name] = features.iloc[ids].copy()
            y = labels.iloc[ids].to_numpy()
            tensors.append(_partition(encoder.transform(raw[name]), y))
            manifest.append(pd.DataFrame({"row_id": ids + 1, "split": name, "label": y}))
        splits = BinarySplits(*tensors, tuple(encoder.get_feature_names_out()))
        return cls(splits, pd.concat(manifest, ignore_index=True), raw)


class BankMarketing(ClassificationDataset):
    name = "bank_marketing"
    block_size = 100
    digest = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"

    @classmethod
    def load(cls, root: Path = DATA_DIR, *, download=False):
        path = verified_archive(root, "uci-bank-marketing.zip",
                                "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
                                cls.digest, download=download)
        with ZipFile(path) as archive, ZipFile(BytesIO(archive.read("bank-additional.zip"))) as inner:
            with inner.open("bank-additional/bank-additional-full.csv") as stream:
                frame = pd.read_csv(stream, sep=";")
        y = frame.pop("y").map({"yes": 1, "no": 0})
        features = frame.drop(columns="duration")
        n = len(frame)
        partitions = np.split(np.arange(n), [3 * n // 5, 4 * n // 5])
        return cls.from_rows(features, y, partitions)


class ElectricalGridStability(ClassificationDataset):
    name = "electrical_grid_stability"
    block_size = 1
    digest = "32eeb20cf1877127aade7c9a76a6ab6f2ff1fdd05270bc591d549f26c7402cad"

    @classmethod
    def load(cls, root: Path = DATA_DIR, *, download=False):
        path = verified_archive(root, "uci-grid-stability.zip",
                                "https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip",
                                cls.digest, download=download)
        with ZipFile(path) as archive, archive.open("Data_for_UCI_named.csv") as stream:
            frame = pd.read_csv(stream)
        y = frame.pop("stabf").map({"stable": 1, "unstable": 0})
        features = frame.drop(columns=["stab", "p1"])
        pool, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
        train, val = train_test_split(pool, test_size=0.25, random_state=43, stratify=y.iloc[pool])
        return cls.from_rows(features, y, (train, val, test))
