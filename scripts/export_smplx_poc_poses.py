#!/usr/bin/env python3
"""Export exact SMPL-X 22-joint pose trajectories for Route 1 LHM++ PoC benchmark.

Uses Playwright against the local OsteoFit 3D Vite frontend (`window.__OSTEOFIT_COMPARE__`)
so the exported SMPL-X poses (`standard`, `manual_valgus`, `manual_good_morning`) are 100%
identical to what the live interactive MHR closed-chain IK solver produces in real time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "outputs" / "route1_lhm_poc" / "smplx_squat_poses.json"

CONDITIONS = {
    "standard": {},
    "manual_valgus": {"kneeValgusDeg": 22},
    "manual_good_morning": {"trunkLeanDeg": 22, "lumbarFlexDeg": 18},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5173/")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    result = {
        "clip": "opensim_squat",
        "frameCount": args.frames,
        "conditions": {},
    }

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_function(
            "() => window.__OSTEOFIT_COMPARE__ && window.__OSTEOFIT_COMPARE__.isReady()",
            timeout=30000,
        )

        for cond_name, patch in CONDITIONS.items():
            page.evaluate(
                """(patch) => {
                    const api = window.__OSTEOFIT_COMPARE__;
                    api.setPaused(true);
                    api.setClip('opensim_squat');
                    api.setViewMode('mhr');
                    api.setManualFaults(patch, true);
                }""",
                patch,
            )
            frames = []
            for fi in range(args.frames):
                t_norm = fi / float(args.frames)
                pkt = page.evaluate(
                    """(tn) => {
                        const api = window.__OSTEOFIT_COMPARE__;
                        api.seekNormTime(tn);
                        return api.getSmplxPosePacket();
                    }""",
                    t_norm,
                )
                assert pkt is not None, f"Null SMPL-X packet at {cond_name} frame {fi}"
                frames.append(pkt)
            result["conditions"][cond_name] = frames
            mid = frames[args.frames // 2]
            # Print quick sanity metrics: root pitch, left/right knee flexion & hip internal rotation
            lhip = mid["bodyPose"][0:3]
            rhip = mid["bodyPose"][3:6]
            lknee = mid["bodyPose"][9:12]
            rknee = mid["bodyPose"][12:15]
            print(
                f"  [{cond_name:20s}] {len(frames)}f | mid trans={[round(x,3) for x in mid['trans']]} "
                f"| lhip={[round(x,2) for x in lhip]} rhip={[round(x,2) for x in rhip]} "
                f"| lknee={[round(x,2) for x in lknee]} rknee={[round(x,2) for x in rknee]}"
            )
        browser.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Saved SMPL-X PoC poses -> {args.out}")


if __name__ == "__main__":
    main()
