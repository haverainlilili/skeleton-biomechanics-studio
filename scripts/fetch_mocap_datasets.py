"""Fetch and cache open-source MoCap datasets for OsteoFit 3D.

Sources (zero login required):
  1. CMU MoCap BVH (una-dinosauria/cmu-mocap, CMU Free Academic/Commercial Use)
  2. UI-PRMD Vicon Segmented Correct + Incorrect Movements (Zenodo 23104965, PDDL v1.0 Public Domain)
  3. IntelliRehabDS 25-Joint SkeletonData (Zenodo 4610859, CC-BY-4.0)
  4. Stanford OpenCap trials (Apache-2.0): fetched by scripts/download_bio_assets.py
  5. Mesh2Motion Addon GLB (CC0 1.0 Universal): public/models/mesh2motion-addon.glb
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CMU_DIR = ROOT / "data" / "cmu_bvh"
UIPRMD_DIR = ROOT / "data" / "uiprmd"
IRDS_DIR = ROOT / "data" / "intellirehabds"

CMU_RAW_BASE = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data"

CMU_TRIALS: dict[str, tuple[str, str]] = {
    "13_29.bvh": ("013/13_29.bvh", "Arm circles & calisthenics"),
    "14_20.bvh": ("014/14_20.bvh", "Standing side twists & hip-hinge forward bend"),
    "22_16.bvh": ("022/22_16.bvh", "Synchronized jumping jacks"),
    "86_02.bvh": ("086/86_02.bvh", "Bilateral overhead press & alternating front raise"),
    "143_06.bvh": ("143/143_06.bvh", "Jumping heights (countermovement vertical jump)"),
    "143_18.bvh": ("143/143_18.bvh", "Sit down and get up (sit-to-stand)"),
    "143_21.bvh": ("143/143_21.bvh", "Range of motion (lateral shoulder abduction)"),
    "144_17.bvh": ("144/144_17.bvh", "Forward lunges"),
}

ZENODO_ARCHIVES: dict[Path, str] = {
    UIPRMD_DIR / "Segmented_Movements.zip": "https://zenodo.org/api/records/23104965/files/Segmented%20Movements.zip/content",
    UIPRMD_DIR / "Incorrect_Segmented_Movements.zip": "https://zenodo.org/api/records/23104965/files/Incorrect%20Segmented%20Movements.zip/content",
    IRDS_DIR / "SkeletonData.zip": "https://zenodo.org/api/records/4610859/files/SkeletonData.zip/content",
}


def download_if_missing(dest: Path, url: str, min_bytes: int = 1024) -> tuple[Path, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest, dest.stat().st_size
    req = urllib.request.Request(url, headers={"User-Agent": "OsteoFit3D/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    if len(data) < min_bytes:
        raise RuntimeError(f"Download too small from {url} ({len(data)} bytes)")
    dest.write_bytes(data)
    return dest, len(data)


def main() -> None:
    CMU_DIR.mkdir(parents=True, exist_ok=True)
    print("Verifying CMU optical MoCap BVH trials...")
    for fname, (rel_url, desc) in CMU_TRIALS.items():
        path, size = download_if_missing(CMU_DIR / fname, f"{CMU_RAW_BASE}/{rel_url}")
        print(f"  OK {path.relative_to(ROOT)} ({size / 1024:.1f} KB) - {desc}")

    print("Verifying UI-PRMD (Zenodo 23104965) & IntelliRehabDS (Zenodo 4610859) archives...")
    for dest, url in ZENODO_ARCHIVES.items():
        path, size = download_if_missing(dest, url, min_bytes=10_000_000)
        print(f"  OK {path.relative_to(ROOT)} ({size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
