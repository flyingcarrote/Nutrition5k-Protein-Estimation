"""Reassemble the supplied project fragments without modifying original files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image

from inference import DEFAULT_ROOT

ROOT = Path(__file__).resolve().parent
MERGED = DEFAULT_ROOT


def link_sources(project: Path) -> int:
    count = 0
    for source in sorted(project.glob("Computer Vision*")):
        if not source.is_dir():
            continue
        for original in sorted(source.rglob("*")):
            relative = original.relative_to(source)
            if not original.is_file() or any(p.startswith(".") for p in relative.parts):
                continue
            if "__pycache__" in relative.parts:
                continue
            target = MERGED / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                if target.resolve() != original.resolve():
                    raise RuntimeError(f"Conflicting sources for {relative}")
            elif target.exists():
                # Existing recovered archive assets are deliberately left untouched.
                if any(x in relative.parts for x in ("imagery", "height224", "pseudo_depth")):
                    continue
                if target.read_bytes() != original.read_bytes():
                    raise RuntimeError(f"Conflicting recovered asset for {relative}")
            else:
                target.symlink_to(original.resolve())
                count += 1
    p4 = project / "P4"
    if not (p4 / "results/B/P4/champion.json").is_file():
        raise FileNotFoundError("The --project handoff directory must contain P4/results/B/P4/champion.json.")
    for original in sorted(p4.rglob("*")):
        relative = original.relative_to(p4)
        if not original.is_file() or any(p.startswith(".") or p == "__pycache__" for p in relative.parts):
            continue
        target = MERGED / "P4" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            if target.resolve() != original.resolve():
                raise RuntimeError(f"Conflicting P4 artifact: {relative}")
        else:
            target.symlink_to(original.resolve())
            count += 1
    return count


def valid_asset(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        if path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
            return array.ndim == 2 and np.isfinite(array).all() and ("height224" not in path.parts or array.shape == (224, 224))
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, ValueError, EOFError):
        return False


def recover_archive(archive: Path, prefix: str = "") -> tuple[int, list[str]]:
    recovered = 0
    repaired = []
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir() or member.filename.startswith("__MACOSX/"):
                continue
            relative = Path(prefix) / member.filename
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member: {relative}")
            # Recover model inputs only. Canonical metadata remains the supplied v1.
            if not any(x in relative.parts for x in ("imagery", "height224", "pseudo_depth")):
                continue
            target = MERGED / relative
            if valid_asset(target):
                continue
            if target.exists() or target.is_symlink():
                repaired.append(str(relative))
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            with z.open(member) as source, temporary.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            temporary.replace(target)
            if not valid_asset(target):
                raise RuntimeError(f"Invalid archive asset: {relative}")
            recovered += 1
    return recovered, repaired


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True,
                        help="Directory containing the four original Computer Vision handoffs and P4.")
    project = parser.parse_args().project.expanduser().resolve()
    linked = link_sources(project)
    archive = project / "Computer Vision 3/P3/colab_upload/n5k_colab.zip"
    rgb_height, repaired_rgb_height = recover_archive(archive)
    pseudo = project / "Computer Vision 2/P3/pseudo_depth.zip"
    with zipfile.ZipFile(pseudo) as z:
        first = next(x for x in z.namelist() if not x.endswith("/") and not x.startswith("__MACOSX/"))
    prefix = "" if first.startswith("n5k/") else "n5k"
    pseudo_count, repaired_pseudo = recover_archive(pseudo, prefix)
    manifest = MERGED / "n5k/processed/manifest_v1.csv"
    with manifest.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["keep"]) == 1 and r["split"] in ("train", "val", "test")]
    missing = []
    counts = {}
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        counts[split] = {"dishes": len(subset)}
        for name, column in (("rgb", "rgb_path"), ("raw_depth", "depth_path"), ("height", "height_path")):
            absent = [r for r in subset if not (MERGED / "n5k" / r[column]).is_file()]
            counts[split]["missing_" + name] = len(absent)
            missing.extend({"dish_id": r["dish_id"], "split": split, "modality": name, "path": r[column]} for r in absent)
        counts[split]["missing_pseudo_depth"] = sum(not (MERGED / "n5k/pseudo_depth" / (r["dish_id"] + ".npy")).exists() for r in subset)
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    audit = {"manifest_version": "manifest_v1", "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
             "new_symlinks": linked, "recovered_rgb_height_files": rgb_height, "recovered_pseudo_depth_files": pseudo_count,
             "repaired_corrupt_assets": repaired_rgb_height + repaired_pseudo,
             "counts": counts, "strategy": "Original files unchanged; symlinks plus validated recovery from supplied archives.",
             "scope": "Final P4-selected M3 champion, M1 RGB reference and frozen P2 A1 classifier. No backbone retraining.",
             "p4_champion_sha256": hashlib.sha256((project / "P4/results/B/P4/champion.json").read_bytes()).hexdigest()}
    (outputs / "workspace_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with (outputs / "missing_assets.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dish_id", "split", "modality", "path"])
        writer.writeheader(); writer.writerows(missing)
    if any(counts[s]["missing_rgb"] or counts[s]["missing_height"] for s in counts):
        raise RuntimeError("Incomplete cached model inputs; see workspace audit")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
