"""One fixed MAGIC split with original, one-based row identifiers."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.binary_classification import BinarySplits, _partition
from src.paths import DATA_DIR, project_path

URL = "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip"
DIGEST = "252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d"
COLUMNS = ("fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist")


@dataclass(frozen=True)
class MagicDataset:
    splits: BinarySplits
    manifest: pd.DataFrame

    @classmethod
    def load(cls, root: Path = DATA_DIR, *, download: bool = False):
        path = project_path(root) / "magic-gamma-telescope.zip"
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"Place the UCI archive at {path} or enable DOWNLOAD")
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                urlretrieve(URL, staged)
                if sha256(staged.read_bytes()).hexdigest() != DIGEST:
                    raise ValueError("Unexpected MAGIC archive checksum")
                staged.replace(path)
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Expected the original UCI MAGIC archive")
        with ZipFile(path) as archive, archive.open("magic04.data") as source:
            frame = pd.read_csv(source, names=[*COLUMNS, "label"])
        frame.index += 1
        frame = frame.drop_duplicates()
        y = frame.label.map({"g": 1, "h": 0})
        if y.isna().any() or frame.duplicated(list(COLUMNS)).any():
            raise ValueError("Invalid or contradictory MAGIC labels")
        pool, test = train_test_split(frame.index, test_size=0.20, random_state=42, stratify=y)
        train, val = train_test_split(pool, test_size=0.25, random_state=43, stratify=y.loc[pool])
        x = frame.loc[:, list(COLUMNS)]
        scaler = StandardScaler().fit(x.loc[train])
        partitions, manifests = [], []
        for name, ids in (("train", train), ("val", val), ("test", test)):
            ids = np.sort(ids)
            labels = y.loc[ids].to_numpy()
            partitions.append(_partition(scaler.transform(x.loc[ids]), labels))
            manifests.append(pd.DataFrame({"row_id": ids, "split": name, "label": labels}))
        return cls(BinarySplits(*partitions, COLUMNS), pd.concat(manifests, ignore_index=True))
