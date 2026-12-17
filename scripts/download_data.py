"""Download and validate the ETIS PNG files locally, without altering splits."""

import argparse
import hashlib
import http.client
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import DEFAULT_ROOT, discover_pairs, load_sample

URL = "https://api.kaggle.com/v1/datasets/download/nguyenvoquocduong/etis-laribpolypdb"
ZIP_HASH = "05c4483010f29fd7d16a83e26612e600266596cf6bc0606779dd64d2bf72e9e4"
FILES_HASH = "ddb029af4e2d64596ee1aa1657c5786974806c3ab0b49e138a056757312774ac"
FILES = sorted(f"{folder}/{i}.png" for folder in ("images", "masks") for i in range(1, 197))


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.digest()


def validate(root):
    print("Checking 196 image/mask pairs...", flush=True)
    pairs = discover_pairs(root, "images", "masks")
    if len(pairs) != 196:
        raise ValueError(f"Expected 196 pairs, found {len(pairs)}")
    # Hash the ordered file digests so repeat runs can verify local data offline.
    if hashlib.sha256(b"".join(digest(root / name) for name in FILES)).hexdigest() != FILES_HASH:
        raise ValueError("Local PNG contents differ from the project dataset")
    for pair in pairs:
        load_sample(root, pair)


def install(root, archive):
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        validate(root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "dataset"
        if archive is None:
            archive = Path(tmp) / "etis.zip"
            print("Downloading ETIS from Kaggle (177 MiB)...", flush=True)
            with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        if digest(archive).hex() != ZIP_HASH:
            raise ValueError("ZIP SHA-256 mismatch. Check the download and dataset version.")
        with zipfile.ZipFile(archive) as bundle:
            if sorted(bundle.namelist()) != FILES:
                raise ValueError("Unexpected ETIS archive layout")
            bundle.extractall(stage, members=FILES)
        validate(stage)
        if root.exists():
            root.rmdir()  # Only an empty destination may be replaced.
        stage.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing Kaggle ZIP offline")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    try:
        install(args.root.resolve(), args.archive)
    except (OSError, ValueError, zipfile.BadZipFile, http.client.HTTPException) as exc:
        parser.exit(1, f"ETIS setup failed: {exc}\nSee docs/data.md for offline setup or use a new --root.\n")
    print(f"Verified 196 pairs in {args.root.resolve()}")


if __name__ == "__main__":
    main()
