"""Qualitative figure: rendered avatars at unseen poses, next to the true surface (synthetic subjects).

Row 1: the left forearm twisted by 180 degrees from the T-pose (the candy-wrapper case).
Row 2: one frame of the 20 held-out motions, chosen by rule, not by eye: the frame where the BASELINE (B0) tears most.
The figure therefore shows the baseline's worst case; average numbers are in the tables.

    python tools/make_qualitative.py --subject subj0 --variants B0 A3 A6
    python tools/make_qualitative.py --dataset psr --subject male-3-casual --out results/qualitative_psr/male-3-casual
Real subjects (--dataset ps / psr / zju) have no true surface, so no GT image is written.
"""
import argparse
import json
import math
import os
import sys
from argparse import Namespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from tools.eval_motion import Deformer, make_cam  # noqa: E402
from tools.make_synthetic import render_view  # noqa: E402
from vpskin.anim_eval import TWIST_JOINTS, axis_pose, twist_and_bend_axes  # noqa: E402
from vpskin.raster import look_at  # noqa: E402
from vpskin.regularizers import drift_stats, knn_graph  # noqa: E402
from vpskin.smpl_lite import SMPLLite  # noqa: E402

PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=True, debug=False)


def load(exp):
    path = os.path.join(ROOT, "output", exp)
    cfg = eval(open(os.path.join(path, "cfg_args")).read(), {"Namespace": Namespace})   # written by our own train.py
    cfg.model_path = path
    g = GaussianModel(cfg.sh_degree, cfg.smpl_type, cfg.motion_offset_flag, cfg.actor_gender,
                      skin_mode=getattr(cfg, "skin_mode", "lbs"), beta_init=getattr(cfg, "beta_init", 0.0))
    scene = Scene(cfg, g, load_iteration=-1, shuffle=False)
    return g, Deformer(g, scene.getTrainCameras()[0]), scene.getTrainCameras()[0]


def camera(centre, dist, az, res, focal=1.15):
    eye = centre + dist * torch.tensor([math.sin(az), 0.1, math.cos(az)], dtype=torch.float64)
    R, t = look_at(eye, centre)
    K = np.array([[focal * res, 0, res / 2], [0, focal * res, res / 2], [0, 0, 1.0]])
    return R, t, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic")
    ap.add_argument("--subject", default="subj0")
    ap.add_argument("--variants", nargs="+", default=["B0", "A3", "A6"])
    ap.add_argument("--motions", default="data/poses/test_motions.npz")
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--out", default="results/qualitative")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    smpl = SMPLLite("assets/SMPL_NEUTRAL.pkl", device="cuda")
    cpu = SMPLLite("assets/SMPL_NEUTRAL.pkl")
    models = {v: load(f"{a.dataset}/{v}_{a.subject}_s0") for v in a.variants}
    g0, d0, cam0 = models[a.variants[0]]
    betas = cam0.smpl_param["shapes"].reshape(1, -1)[:, :10]

    # rule: the held-out frame with the highest baseline tear rate
    edges, rest = knn_graph(g0.get_xyz, k=16)
    motions = np.load(a.motions)
    best = (-1.0, None, None)
    for name in motions.files:
        for i in range(0, len(motions[name]), 4):
            p = torch.as_tensor(motions[name][i]).float()[None].clone(); p[:, :3] = 0
            tear = drift_stats(d0(p)[0], edges, rest)["tear"]
            if tear > best[0]:
                best = (tear, name, i)
    worst = torch.as_tensor(motions[best[1]][best[2]]).float()[None].clone(); worst[:, :3] = 0

    _, Jt, _ = smpl.forward(torch.zeros(1, 72, device="cuda"), betas)
    j, child, _ = TWIST_JOINTS["l_elbow"]
    ax_t, _ = twist_and_bend_axes(Jt[0], j, child)
    twist = axis_pose(j, ax_t, math.pi).cpu().float()

    canon = cpu.forward(torch.zeros(1, 72), betas.cpu())[0][0]
    part_v = cpu.weights.argmax(1)
    info = {"dataset": a.dataset, "subject": a.subject, "worst_frame": {"motion": best[1], "frame": best[2], "B0_tear": best[0]}}
    from PIL import Image
    for tag, pose in (("twist", twist), ("worst", worst)):
        v, J, _ = smpl.forward(pose.cuda(), betas)
        if tag == "twist":
            centre, dist, views = J[0][j].cpu().double(), 1.1, [0.0]
        else:
            centre, dist, views = v[0].mean(0).cpu().double(), 3.0, [k * math.pi / 4 for k in range(8)]
        for k, az in enumerate(views):
            R, t, K = camera(centre, dist, az, a.res)
            if a.dataset == "synthetic":
                im, _ = render_view(cpu, v[0].cpu(), R.float(), t.float(), torch.tensor(K).float(), a.res, a.res, canon, part_v)
                Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(f"{a.out}/{tag}_v{k}_GT.png")
            for name, (g, d, _) in models.items():
                _, tr, tl, tcov, _ = d(pose)
                o = render(make_cam(R.numpy(), t.numpy(), K, a.res, a.res), g, PIPE, torch.zeros(3, device="cuda"),
                           transforms=tr, translation=tl, transforms_cov=tcov)["render"]
                Image.fromarray((o.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                    f"{a.out}/{tag}_v{k}_{name}.png")
    for name, (g, d, _) in models.items():
        e, r0 = knn_graph(g.get_xyz, k=16)
        info[name] = {"tear_worst": drift_stats(d(worst)[0], e, r0)["tear"], "tear_twist": drift_stats(d(twist)[0], e, r0)["tear"]}
    json.dump(info, open(f"{a.out}/info.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
