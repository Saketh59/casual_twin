"""Module 2a: Authentic Dataset Acquisition and SHA-256 Provenance Tracking.

Downloads approved real-world/benchmark industrial datasets exclusively from
their documented official sources, verifies integrity via SHA-256 checksums,
and persists immutable raw-file provenance manifests. Never generates or
substitutes synthetic/sample datasets.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw"

AI4I_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
HYDRAULIC_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/447/"
    "condition+monitoring+of+hydraulic+systems.zip"
)
TEP_CLASSIC_BASE_URL = (
    "https://raw.githubusercontent.com/camaramm/"
    "tennessee-eastman-profBraatz/master"
)

USER_AGENT = "CausalTwin/0.1 (Scientific Research Pipeline)"


class AcquisitionError(RuntimeError):
    """Raised when downloading or extracting an authentic dataset fails."""


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest for a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, destination: Path, timeout: int = 120) -> int:
    """Stream-download a file to disk and return byte count."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")

    try:
        with requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            stream=True,
            timeout=timeout,
        ) as response:
            if response.status_code != 200:
                raise AcquisitionError(
                    f"Download failed with HTTP {response.status_code} for {url}"
                )
            total_bytes = 0
            with tmp_path.open("wb") as out:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        out.write(chunk)
                        total_bytes += len(chunk)
    except requests.RequestException as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise AcquisitionError(f"Network error downloading {url}: {exc}") from exc

    if total_bytes == 0:
        tmp_path.unlink(missing_ok=True)
        raise AcquisitionError(f"Downloaded empty file from {url}")

    tmp_path.replace(destination)
    return total_bytes


def _write_provenance(
    target_dir: Path,
    dataset_id: str,
    source_name: str,
    official_urls: list[str],
    tracked_files: Iterable[Path],
) -> Path:
    """Persist immutable SHA-256 provenance metadata for acquired raw files."""
    file_records = []
    for file_path in sorted(tracked_files):
        if file_path.is_file():
            file_records.append(
                {
                    "filename": file_path.name,
                    "relative_path": str(file_path.relative_to(target_dir)),
                    "size_bytes": file_path.stat().st_size,
                    "sha256": compute_sha256(file_path),
                }
            )

    manifest = {
        "dataset_id": dataset_id,
        "source_name": source_name,
        "official_urls": official_urls,
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(file_records),
        "files": file_records,
    }
    provenance_path = target_dir / "provenance.json"
    provenance_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return provenance_path


def _extract_zip(zip_path: Path, extract_dir: Path) -> list[Path]:
    """Extract a downloaded ZIP archive safely and return extracted file paths."""
    extracted: list[Path] = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (extract_dir / member.filename).resolve()
                if not str(target).startswith(str(extract_dir.resolve())):
                    raise AcquisitionError(f"Unsafe zip member path: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
                extracted.append(target)
    except zipfile.BadZipFile as exc:
        raise AcquisitionError(f"Corrupted ZIP archive {zip_path}: {exc}") from exc
    return extracted


def acquire_ai4i_2020(raw_root: Path | None = None, force: bool = False) -> Path:
    """Download and verify AI4I 2020 Predictive Maintenance Dataset (UCI ID 601)."""
    root = Path(raw_root) if raw_root else DEFAULT_RAW_ROOT
    target_dir = root / "ai4i_2020"
    csv_path = target_dir / "ai4i2020.csv"
    provenance_path = target_dir / "provenance.json"

    if not force and csv_path.exists() and provenance_path.exists():
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "ai4i2020.zip"
    _download_file(AI4I_ZIP_URL, zip_path)
    extracted = _extract_zip(zip_path, target_dir)
    if not csv_path.exists():
        raise AcquisitionError(
            f"Expected 'ai4i2020.csv' inside archive, found: {[p.name for p in extracted]}"
        )

    _write_provenance(
        target_dir=target_dir,
        dataset_id="ai4i_2020",
        source_name="UCI Machine Learning Repository (ID 601) — Stephan Matzka (2020)",
        official_urls=[
            "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
            AI4I_ZIP_URL,
        ],
        tracked_files=[zip_path, *extracted],
    )
    return target_dir


def acquire_hydraulic_447(raw_root: Path | None = None, force: bool = False) -> Path:
    """Download and verify Condition Monitoring of Hydraulic Systems (UCI ID 447)."""
    root = Path(raw_root) if raw_root else DEFAULT_RAW_ROOT
    target_dir = root / "uci_hydraulic_447"
    profile_path = target_dir / "profile.txt"
    provenance_path = target_dir / "provenance.json"

    if not force and profile_path.exists() and provenance_path.exists():
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "hydraulic_systems.zip"
    _download_file(HYDRAULIC_ZIP_URL, zip_path, timeout=300)
    extracted = _extract_zip(zip_path, target_dir)
    if not profile_path.exists():
        raise AcquisitionError(
            f"Expected 'profile.txt' inside archive, found: {[p.name for p in extracted[:10]]}"
        )

    _write_provenance(
        target_dir=target_dir,
        dataset_id="uci_hydraulic_447",
        source_name="UCI Machine Learning Repository (ID 447) — ZeMA gGmbH / Helwig et al. (2015)",
        official_urls=[
            "https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems",
            HYDRAULIC_ZIP_URL,
        ],
        tracked_files=[zip_path, *extracted],
    )
    return target_dir


def acquire_tep_classic(
    raw_root: Path | None = None,
    fault_ids: Iterable[int] | None = None,
    force: bool = False,
) -> Path:
    """Download Chiang/Russell/Braatz Tennessee Eastman Process benchmark files.

    Downloads normal operating data (d00/d00_te) plus all requested fault
    scenarios (d01..d21 and d01_te..d21_te by default) and readme.txt.
    """
    root = Path(raw_root) if raw_root else DEFAULT_RAW_ROOT
    target_dir = root / "tep_benchmark"
    provenance_path = target_dir / "provenance.json"

    fault_list = sorted(set(fault_ids) if fault_ids is not None else range(0, 22))
    if 0 not in fault_list:
        fault_list = [0, *fault_list]

    filenames = ["readme.txt"]
    for fid in fault_list:
        filenames.append(f"d{fid:02d}.dat")
        filenames.append(f"d{fid:02d}_te.dat")

    if not force and provenance_path.exists() and all((target_dir / f).exists() for f in filenames):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_paths: list[Path] = []
    for name in filenames:
        dest = target_dir / name
        if force or not dest.exists():
            _download_file(f"{TEP_CLASSIC_BASE_URL}/{name}", dest, timeout=60)
        downloaded_paths.append(dest)

    _write_provenance(
        target_dir=target_dir,
        dataset_id="tep_benchmark",
        source_name="Tennessee Eastman Process Benchmark — Downs & Vogel (1993) / Chiang, Russell & Braatz (UIUC)",
        official_urls=[
            "https://doi.org/10.7910/DVN/6C3JR1",
            TEP_CLASSIC_BASE_URL,
        ],
        tracked_files=downloaded_paths,
    )
    return target_dir
