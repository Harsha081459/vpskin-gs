"""Independent check of motion robustness on the synthetic subjects (3D ground truth): stray Gaussians.

Tear and drift (E5) are close to what L_iso optimises. This metric is not: it uses the true SMPL surface of every
held-out frame, which no loss ever sees. For each of the 20 held-out motions it reports the share of opaque Gaussians
(alpha > 0.5) farther than 2 / 3 / 5 cm from the true surface, and the 95th / 99th percentile distance.
The 3 cm threshold is the primary number (fixed before the first run of this script); the others show it is not special.

    python tools/eval_stray.py -m output/synthetic/B0_subj0_s0 --motions data/poses/test_motions.npz
"""
import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel  # noqa: E402
from scene import Scene  # noqa: E402
from tools.eval_motion import Deformer  # noqa: E402
from vpskin.anim_eval import sample_surface  # noqa: E402
from vpskin.smpl_lite import SMPLLite  # noqa: E402


def main():
    ap = ArgumentParser()
    model = ModelParams(ap, sentinel=True)
    PipelineParams(ap)
    ap.add_argument("--iteration", default=-1, type=int)
    ap.add_argument("--motions", default="data/poses/test_motions.npz")
    ap.add_argument("--frame_stride", type=int, default=12)
    args = get_combined_args(ap)
    dataset = model.extract(args)
    torch.set_grad_enabled(False)
    g = GaussianModel(dataset.sh_degree, dataset.smpl_type, dataset.motion_offset_flag, dataset.actor_gender,
                      skin_mode=getattr(dataset, "skin_mode", "lbs"), beta_init=getattr(dataset, "beta_init", 0.0))
    scene = Scene(dataset, g, load_iteration=args.iteration, shuffle=False)
    cam0 = scene.getTrainCameras()[0]
    deform = Deformer(g, cam0)
    smpl = SMPLLite("assets/SMPL_NEUTRAL.pkl", device="cuda")
    betas = cam0.smpl_param["shapes"].reshape(1, -1)[:, :10]
    keep = g.get_opacity.reshape(-1) > 0.5
    motions = np.load(args.motions)
    acc = {k: [] for k in ("stray2", "stray3", "stray5", "p95_cm", "p99_cm", "mean_cm")}
    for name in motions.files:
        for i, p in enumerate(torch.as_tensor(motions[name][:: args.frame_stride]).float()):
            p = p[None].clone(); p[:, :3] = 0
            pts = deform(p)[0][keep]
            v, _, _ = smpl.forward(p.cuda(), betas)
            surf = sample_surface(v[0], smpl.faces, 100000, seed=i).cpu().double().numpy()
            d = torch.from_numpy(cKDTree(surf).query(pts.cpu().double().numpy(), workers=-1)[0]).float() * 100
            for t in (2, 3, 5):
                acc[f"stray{t}"].append((d > t).float().mean().item())
            acc["p95_cm"].append(torch.quantile(d, 0.95).item())
            acc["p99_cm"].append(torch.quantile(d, 0.99).item())
            acc["mean_cm"].append(d.mean().item())
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["n_frames"], out["n_opaque"] = len(acc["mean_cm"]), int(keep.sum())
    json.dump(out, open(os.path.join(dataset.model_path, "eval_stray.json"), "w"), indent=1)
    print(dataset.model_path, {k: round(v, 5) for k, v in out.items()})


if __name__ == "__main__":
    main()
