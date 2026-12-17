"""Pair ETIS-LaribPolypDB files and load samples from split manifests."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "ETIS-LaribPolypDB"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
MANIFEST_COLUMNS = ("sample_id", "image_path", "mask_path")


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    image_path: str
    mask_path: str
    sequence_id: str = ""


@dataclass(frozen=True)
class Sample:
    record: SampleRecord
    image: np.ndarray
    mask: np.ndarray

    @property
    def sample_id(self) -> str:
        return self.record.sample_id

    @property
    def original_size(self) -> tuple[int, int]:
        """Original height and width."""
        return self.mask.shape


def _sample_id(path: Path) -> str:
    stem = path.stem.casefold().strip()
    match = re.fullmatch(r"(?:p|polyp[_ -]?)?0*([0-9]+)", stem)
    return f"etis-{int(match[1]):03d}" if match else stem


def _index_files(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise ValueError(f"Data directory does not exist: {folder}")
    indexed = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        sample_id = _sample_id(path)
        if sample_id in indexed:
            raise ValueError(f"Duplicate sample ID {sample_id}: {indexed[sample_id]} and {path}")
        indexed[sample_id] = path
    if not indexed:
        raise ValueError(f"No supported image files in {folder}")
    return indexed


def _local_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if not relative or path.anchor or ".." in path.parts:
        raise ValueError(f"Expected a path relative to the dataset root: {relative!r}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes the dataset root: {relative}")
    return resolved


def discover_pairs(
    dataset_root: Path, image_dir: str, mask_dir: str
) -> list[SampleRecord]:
    root = dataset_root.resolve()
    image_folder = _local_path(root, image_dir)
    mask_folder = _local_path(root, mask_dir)
    if image_folder == mask_folder:
        raise ValueError("The image directory and mask directory must be different")
    images = _index_files(image_folder)
    masks = _index_files(mask_folder)
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        raise ValueError(f"Unpaired samples: missing masks={missing_masks}, missing images={missing_images}")
    return [
        SampleRecord(sample_id, images[sample_id].relative_to(root).as_posix(),
                     masks[sample_id].relative_to(root).as_posix())
        for sample_id in sorted(images)
    ]


def read_manifest(manifest: Path) -> list[SampleRecord]:
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(MANIFEST_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f"{manifest} requires columns {', '.join(MANIFEST_COLUMNS)}")
        records = [
            SampleRecord(*(row[key].strip() if row.get(key) else "" for key in MANIFEST_COLUMNS),
                         sequence_id=(row.get("sequence_id") or "").strip())
            for row in reader
        ]
    if not records or any(not all((row.sample_id, row.image_path, row.mask_path)) for row in records):
        raise ValueError(f"Empty sample fields or empty manifest: {manifest}")
    for field in MANIFEST_COLUMNS:
        values = [getattr(row, field).casefold() for row in records]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {field} in {manifest}")
    return records


def load_sample(dataset_root: Path, record: SampleRecord) -> Sample:
    root = dataset_root.resolve()
    image_path = _local_path(root, record.image_path)
    mask_path = _local_path(root, record.mask_path)
    if image_path == mask_path:
        raise ValueError(f"{record.sample_id}: image and mask refer to the same file")
    with Image.open(image_path) as source, Image.open(mask_path) as annotation:
        if source.size != annotation.size:
            raise ValueError(
                f"{record.sample_id}: image size {source.size} differs from mask size {annotation.size}"
            )
        image = np.array(source.convert("RGB"))
        labels = np.array(annotation.convert("L"))
    # Accept binary labels encoded as 0/1 and standard 8-bit grayscale masks.
    mask = (labels > (0 if labels.max() <= 1 else 127)).astype(np.uint8)
    if not mask.any():
        raise ValueError(f"{record.sample_id}: empty foreground mask cannot supply a bbox")
    return Sample(record, image, mask)


class ETISDataset:
    """Indexable loader with original-resolution arrays suitable for DataLoader."""

    def __init__(self, dataset_root: Path = DEFAULT_ROOT, manifest: Path = None):
        if manifest is None:
            raise TypeError("Specify a split with manifest=...")
        self.dataset_root = Path(dataset_root).resolve()
        self.records = read_manifest(Path(manifest))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Sample:
        return load_sample(self.dataset_root, self.records[index])
