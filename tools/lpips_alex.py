"""Add LPIPS-AlexNet to finished runs from their saved test renders, so People-Snapshot numbers can be put next to
3DGS-Avatar's table. GauHuman's render.py reports LPIPS-VGG; 3DGS-Avatar's PSEvaluator uses torchmetrics LPIPS with
net_type="alex" and passes [0,1] images without normalize=True (so they are read as if in [-1,1]). Both AlexNet
variants are written into metrics_test_<it>.json:
    lpips_alex_x1000         standard (images mapped to [-1,1])
    lpips_alex_3dgsa_x1000   as in the 3DGS-Avatar release ([0,1] passed through unchanged)
Same full 540x540 frames, black background. Inputs are the 8-bit PNGs render.py saved.

    python tools/lpips_alex.py output/ps output/psr
"""
import glob
import json
import os
import sys

import lpips
import numpy as np
import torch
from PIL import Image


def load(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.).permute(2, 0, 1)[None].cuda()


@torch.no_grad()
def main():
    net = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    for root in sys.argv[1:]:
        for mf in sorted(glob.glob(os.path.join(root, "*", "metrics_test_*.json"))):
            m = json.load(open(mf))
            if m.get("tag") or "lpips_alex_x1000" in m:
                continue
            d = os.path.join(os.path.dirname(mf), "test", f"ours_{m['iteration']}")
            rs = sorted(glob.glob(os.path.join(d, "renders", "*.png")))
            if not rs or len(rs) != m["n_views"]:
                print("skip (renders missing)", mf)
                continue
            std, rel = [], []
            for r in rs:
                x, y = load(r), load(r.replace(os.sep + "renders" + os.sep, os.sep + "gt" + os.sep))
                std.append(net(x, y, normalize=True).item())
                rel.append(net(x, y, normalize=False).item())
            m["lpips_alex_x1000"] = 1000 * float(np.mean(std))
            m["lpips_alex_3dgsa_x1000"] = 1000 * float(np.mean(rel))
            json.dump(m, open(mf, "w"), indent=2)
            print(f"{mf}: vgg {m['lpips_x1000']:.2f} alex {m['lpips_alex_x1000']:.2f} alex(3dgsa) {m['lpips_alex_3dgsa_x1000']:.2f}")


if __name__ == "__main__":
    main()
