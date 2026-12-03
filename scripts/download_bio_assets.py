"""Download official Apache-2.0 OpenSim model, bone .vtp meshes, and Stanford OpenCap real lab MoCap trials."""

from __future__ import annotations

import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OSIM_DIR = ROOT / "data" / "opensim"
GEOM_DIR = OSIM_DIR / "Geometry"

OPENCAP_BASE = "https://raw.githubusercontent.com/stanfordnmbl/opencap-test-data/main"
OPENSIM_MODELS_BASE = "https://raw.githubusercontent.com/opensim-org/opensim-models/master"

CORE_FILES = {
    OSIM_DIR / "LaiUhlrich2022_scaled.osim": f"{OPENCAP_BASE}/Data/labvalidation-fixtures/subject2_session0_5-cameras/OpenSimData/Model/LaiUhlrich2022_scaled.osim",
    OSIM_DIR / "LaiUhlrich2022_sync2.osim": f"{OPENCAP_BASE}/Data/sync_2-cameras/OpenSimData/Model/LaiUhlrich2022_scaled.osim",
    OSIM_DIR / "squats1.mot": f"{OPENCAP_BASE}/Data/labvalidation-fixtures/subject2_session0_5-cameras/OpenSimData/Kinematics/squats1.mot",
    OSIM_DIR / "squats1.trc": f"{OPENCAP_BASE}/Data/labvalidation-fixtures/subject2_session0_5-cameras/MarkerData/squats1.trc",
    OSIM_DIR / "squats_sync2.mot": f"{OPENCAP_BASE}/Data/sync_2-cameras/OutputReference/squats.mot",
    OSIM_DIR / "squats-with-arm-raise.mot": f"{OPENCAP_BASE}/Data/sync_2-cameras/OutputReference/squats-with-arm-raise.mot",
    OSIM_DIR / "walk.mot": f"{OPENCAP_BASE}/Data/sync_2-cameras/OutputReference/walk.mot",
}


def download_file(dest: Path, url: str) -> tuple[Path, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest, dest.stat().st_size
    req = urllib.request.Request(url, headers={"User-Agent": "OsteoFit3D/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if not data:
        raise RuntimeError(f"Empty download from {url}")
    dest.write_bytes(data)
    return dest, len(data)


def download_geometry(mesh_name: str) -> tuple[str, int]:
    dest = GEOM_DIR / mesh_name
    if dest.exists() and dest.stat().st_size > 0:
        return mesh_name, dest.stat().st_size
    candidates = [
        f"{OPENSIM_MODELS_BASE}/Models/Rajagopal/Geometry/{mesh_name}",
        f"{OPENSIM_MODELS_BASE}/Geometry/{mesh_name}",
    ]
    last_err: Exception | None = None
    for url in candidates:
        try:
            _, size = download_file(dest, url)
            return mesh_name, size
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download geometry {mesh_name}: {last_err}")


def main() -> None:
    OSIM_DIR.mkdir(parents=True, exist_ok=True)
    GEOM_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading core OpenSim model & Stanford lab trials...")
    for dest, url in CORE_FILES.items():
        path, size = download_file(dest, url)
        print(f"  OK {path.relative_to(ROOT)} ({size:,} bytes)")

    osim_xml = (OSIM_DIR / "LaiUhlrich2022_scaled.osim").read_text(encoding="utf-8", errors="ignore")
    mesh_files = sorted(set(re.findall(r"<mesh_file>(.*?)</mesh_file>", osim_xml)))
    print(f"Found {len(mesh_files)} unique .vtp geometry meshes in LaiUhlrich2022_scaled.osim")

    done_count = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download_geometry, name): name for name in mesh_files}
        for fut in as_completed(futures):
            name, size = fut.result()
            done_count += 1
            total_bytes += size
    print(f"All {done_count}/{len(mesh_files)} .vtp meshes downloaded ({total_bytes / (1024 * 1024):.2f} MB total)")


if __name__ == "__main__":
    main()
