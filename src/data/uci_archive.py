"""Cache verified UCI archives without exposing partial downloads."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from src.paths import project_path


def verified_archive(root: Path, filename: str, url: str, digest: str, *, download: bool) -> Path:
    path = project_path(root) / filename
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Place the UCI archive at {path} or enable DOWNLOAD")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / filename
            urlretrieve(url, staged)
            if sha256(staged.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {filename}")
            staged.replace(path)
    elif sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {filename}")
    return path
