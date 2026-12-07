"""Per-subject People-Snapshot table (PSNR/SSIM/LPIPS*, E5) for a dataset under output/.
    python tools/ps_summary.py ps        # or psr
"""
import glob
import json
import os
import sys

import numpy as np

ORDER = ["B0", "B1", "A1", "A2", "A3", "A3n", "A4", "A6", "A7"]
SUBJ = ["female-3-casual", "female-4-casual", "male-3-casual", "male-4-casual"]
PUB = {"3DGS-Avatar": {"female-3-casual": (30.57, .9581, 20.86), "female-4-casual": (33.16, .9678, 15.74),
                       "male-3-casual": (34.28, .9724, 14.92), "male-4-casual": (30.22, .9653, 23.05)},
       "InstantAvatar": {"female-3-casual": (27.66, .9709, 21.00), "female-4-casual": (29.11, .9683, 16.70),
                         "male-3-casual": (29.53, .9716, 15.50), "male-4-casual": (27.67, .9626, 30.7)}}


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "ps"
    R = {}
    for f in glob.glob(f"output/{ds}/*_s0/metrics_test_2000.json"):
        d = os.path.dirname(f)
        v, s = os.path.basename(d).split("_")[:2]
        j = json.load(open(f))
        em = os.path.join(d, "eval_motion.json")
        e5 = json.load(open(em)).get("E5", {}) if os.path.exists(em) else {}
        R[(v, s)] = (j["psnr"], j["ssim"], j.get("lpips_alex_3dgsa_x1000", np.nan), e5.get("tear", np.nan),
                     e5.get("drift_median", np.nan), j["lpips_x1000"])
    hdr = "| Method | " + " | ".join(s.replace("-casual", "") for s in SUBJ) + " | mean PSNR/SSIM/LPIPS* | LPIPS-VGG* | tear | drift |"
    print(f"### {ds}: PSNR / SSIM / LPIPS*x1000 (AlexNet, 3DGS-Avatar evaluator) per subject (seed 0, 2000 it)\n\n{hdr}\n|---|" + "---|" * (len(SUBJ) + 4))
    for name, t in PUB.items():
        c = [f"{t[s][0]:.2f}/{t[s][1]:.4f}/{t[s][2]:.2f}" for s in SUBJ]
        m = np.mean([t[s] for s in SUBJ], 0)
        print(f"| {name} (published) | " + " | ".join(c) + f" | {m[0]:.2f}/{m[1]:.4f}/{m[2]:.2f} | – | – | – |")
    for v in ORDER:
        have = [s for s in SUBJ if (v, s) in R]
        if not have:
            continue
        c = [f"{R[(v, s)][0]:.2f}/{R[(v, s)][1]:.4f}/{R[(v, s)][2]:.2f}" if (v, s) in R else "–" for s in SUBJ]
        m = np.nanmean([R[(v, s)] for s in have], 0)
        tag = "" if len(have) == len(SUBJ) else f" ({len(have)}/4)"
        print(f"| {v}{tag} | " + " | ".join(c) + f" | {m[0]:.2f}/{m[1]:.4f}/{m[2]:.2f} | {m[5]:.2f} | {m[3]:.4f} | {m[4]:.4f} |")


if __name__ == "__main__":
    main()
