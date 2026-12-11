"""Qualitative renders at unseen poses (TA question 2): baseline vs our variants, same cameras for every method.

1. Twists from the T-pose of the left elbow, shoulder and knee by 90, 135 and 180 degrees (the candy-wrapper case),
   seen by a zoomed camera centred on the twisted joint.
2. One frame of the held-out motions, chosen by rule, not by eye: the frame where the BASELINE (B0) tears most.
   Eight full-body views (tools/make_ta2_figs.py shows the one where B0's tear map has the most red pixels), plus a
   zoomed view centred on the baseline's torn Gaussians in that frame.

For every zoomed view and method three images are written, with the same camera, crop and thresholds:
  *_rgb.png   the rendered avatar
  *_vol.png   Gaussians coloured by the volume they keep, |det M| (colour map RdYlGn on [0, 1]: red = volume lost)
  *_tear.png  Gaussians with a k-NN neighbour (k = 16, as in the tear metric) stretched by more than 50% in red
Synthetic subjects also get the true surface (*_GT.png). Plain renders can look alike; the two maps show where they
differ. info.json holds the per-view numbers and the frame-selection result.

    python tools/make_qualitative.py --subject subj0 --variants B0 A4 A6 A6f --out results/qualitative_ta2/subj0
    python tools/make_qualitative.py --dataset psr --subject male-3-casual --out results/qualitative_ta2/male-3-casual
Real subjects (--dataset ps / psr / zju) have no true surface, so no GT image is written.
Figures are assembled on any machine (no GPU) by tools/make_ta2_figs.py.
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
from vpskin.anim_eval import TWIST_JOINTS, axis_pose, joint_region, twist_and_bend_axes  # noqa: E402
from vpskin.raster import look_at  # noqa: E402
from vpskin.regularizers import drift_stats, knn_graph, torn_points  # noqa: E402
from vpskin.smpl_lite import SMPLLite  # noqa: E402

PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=True, debug=False)
TEAR = 0.5            # same threshold as the tear metric (vpskin.regularizers.drift_stats)
KNN = 16              # same k as tools/eval_motion.py
ZOOM_DIST = 0.8       # metres from the zoom centre (about 0.7 m across the image)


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


def vol_colours(det):
    """|det M| -> RGB with matplotlib's RdYlGn on [0, 1] (red = volume lost, green = kept)."""
    from matplotlib import colormaps
    rgb = colormaps["RdYlGn"](det.clamp(0, 1).cpu().numpy())[:, :3]
    return torch.as_tensor(rgb, dtype=torch.float32, device="cuda")


def tear_mask(pts, edges, rest):
    """Per Gaussian: True if any of its k-NN edges is torn by the tear metric's own definition."""
    return torn_points(pts, edges, rest, tear=TEAR)


def save(img, path):
    from PIL import Image
    Image.fromarray((img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(path)


def render_set(models, graphs, pose, R, t, K, res, prefix, maps=True):
    """Render every model at `pose` from one camera; returns per-model numbers for that view."""
    cam = make_cam(R.numpy(), t.numpy(), K, res, res)
    bg = torch.zeros(3, device="cuda")
    out = {}
    for name, (g, d, _) in models.items():
        pts, tr, tl, tcov, _ = d(pose)
        kw = dict(transforms=tr, translation=tl, transforms_cov=tcov)
        save(render(cam, g, PIPE, bg, **kw)["render"], f"{prefix}_{name}_rgb.png" if maps else f"{prefix}_{name}.png")
        if not maps:
            continue
        det = torch.linalg.det(tcov[0]).abs()
        e, r0 = graphs[name]
        torn = tear_mask(pts, e, r0)
        save(render(cam, g, PIPE, bg, override_color=vol_colours(det), **kw)["render"], f"{prefix}_{name}_vol.png")
        col = torch.full((pts.shape[0], 3), 0.55, device="cuda")
        col[torn] = torch.tensor([0.9, 0.05, 0.05], device="cuda")
        save(render(cam, g, PIPE, bg, override_color=col, **kw)["render"], f"{prefix}_{name}_tear.png")
        out[name] = {"tear": drift_stats(pts, e, r0)["tear"], "torn_gaussians": float(torn.float().mean()),
                     "det_mean": float(det.mean()), "det_min": float(det.min())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic")
    ap.add_argument("--subject", default="subj0")
    ap.add_argument("--variants", nargs="+", default=["B0", "A4", "A6", "A6f"])
    ap.add_argument("--joints", nargs="+", default=["l_elbow", "l_shoulder", "l_knee"])
    ap.add_argument("--angles", nargs="+", type=int, default=[90, 135, 180])
    ap.add_argument("--motions", default="data/poses/test_motions.npz")
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--out", default="results/qualitative_ta2/subj0")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    smpl = SMPLLite("assets/SMPL_NEUTRAL.pkl", device="cuda")
    cpu = SMPLLite("assets/SMPL_NEUTRAL.pkl")
    variants = [v for v in a.variants if os.path.exists(os.path.join(ROOT, "output", a.dataset, f"{v}_{a.subject}_s0", "cfg_args"))]
    assert variants and variants[0] == a.variants[0], f"the first variant (baseline) must exist: {a.variants[0]}"
    models = {v: load(f"{a.dataset}/{v}_{a.subject}_s0") for v in variants}
    graphs = {v: knn_graph(m[0].get_xyz, k=KNN) for v, m in models.items()}
    g0, d0, cam0 = models[variants[0]]
    betas = cam0.smpl_param["shapes"].reshape(1, -1)[:, :10]
    gt = a.dataset == "synthetic" and not a.subject.startswith("cape")     # CAPE's truth is the clothed mesh, not SMPL
    canon = cpu.forward(torch.zeros(1, 72), betas.cpu())[0][0]
    part_v = cpu.weights.argmax(1)

    def gt_image(pose, R, t, K, path):
        if gt:
            from PIL import Image
            v, _, _ = smpl.forward(pose.cuda(), betas)
            im, _ = render_view(cpu, v[0].cpu(), R.float(), t.float(), torch.tensor(K).float(), a.res, a.res, canon, part_v)
            Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(path)

    info = {"dataset": a.dataset, "subject": a.subject, "variants": variants,
            "rule": "worst = held-out frame (stride 4) with the highest baseline tear rate; zoom centre = mean of the "
                    "baseline's torn Gaussians there; twists from the T-pose about the bone axis, camera on the joint",
            "thresholds": {"tear": TEAR, "knn": KNN, "vol_cmap": "RdYlGn on [0, 1]", "zoom_dist_m": ZOOM_DIST}}

    # 1. twists at the joints, zoomed camera on the joint (same for every method and angle)
    _, Jt, _ = smpl.forward(torch.zeros(1, 72, device="cuda"), betas)
    info["twist"] = {}
    W0 = {name: d(torch.zeros(1, 72))[4] for name, (_, d, _) in models.items()}    # T-pose skinning weights
    for jn in a.joints:
        j, child, parent = TWIST_JOINTS[jn]
        ax_t, _ = twist_and_bend_axes(Jt[0], j, child)
        R, t, K = camera(Jt[0][j].cpu().double(), ZOOM_DIST, 0.0, a.res)
        for th in a.angles:
            pose = axis_pose(j, ax_t, math.radians(th)).cpu().float()
            prefix = f"{a.out}/{jn}_t{th}"
            gt_image(pose, R, t, K, f"{prefix}_GT.png")
            nums = render_set(models, graphs, pose, R, t, K, a.res, prefix)
            for name, (_, d, _) in models.items():      # same joint region as the E6 metric
                region = joint_region(W0[name], parent, j)
                det = torch.linalg.det(d(pose)[3][0]).abs()
                nums[name]["det_region_mean"] = float(det[region].mean()) if region.any() else float("nan")
            info["twist"][f"{jn}_{th}"] = nums

    # 2. held-out motion: the frame where the baseline tears most
    edges, rest = graphs[variants[0]]
    motions = np.load(a.motions)
    best = (-1.0, None, None)
    for name in motions.files:
        for i in range(0, len(motions[name]), 4):
            p = torch.as_tensor(motions[name][i]).float()[None].clone(); p[:, :3] = 0
            tear = drift_stats(d0(p)[0], edges, rest)["tear"]
            if tear > best[0]:
                best = (tear, name, i)
    worst = torch.as_tensor(motions[best[1]][best[2]]).float()[None].clone(); worst[:, :3] = 0
    info["worst_frame"] = {"motion": best[1], "frame": best[2], "B0_tear": best[0]}
    v, _, _ = smpl.forward(worst.cuda(), betas)
    body = v[0].mean(0).cpu().double()
    info["worst_views"] = {}
    for k in range(8):
        R, t, K = camera(body, 3.0, k * math.pi / 4, a.res)
        gt_image(worst, R, t, K, f"{a.out}/worst_v{k}_GT.png")
        info["worst_views"][str(k)] = render_set(models, graphs, worst, R, t, K, a.res, f"{a.out}/worst_v{k}")
    pts0 = d0(worst)[0]
    torn = tear_mask(pts0, edges, rest)
    centre = (pts0[torn].mean(0) if torn.any() else pts0.mean(0)).cpu().double()
    az = math.atan2(float(centre[0] - body[0]), float(centre[2] - body[2]))   # look at the torn side from outside
    R, t, K = camera(centre, ZOOM_DIST, az, a.res)
    gt_image(worst, R, t, K, f"{a.out}/worst_zoom_GT.png")
    info["worst_zoom"] = render_set(models, graphs, worst, R, t, K, a.res, f"{a.out}/worst_zoom")
    info["worst_zoom_centre"] = centre.tolist()
    for name in models:     # old key names kept for the README notebook
        info[name] = {"tear_worst": info["worst_zoom"][name]["tear"],
                      "tear_twist": info["twist"].get(f"{a.joints[0]}_{max(a.angles)}", {}).get(name, {}).get("tear")}
    json.dump(info, open(f"{a.out}/info.json", "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("worst_frame", "variants")}))


if __name__ == "__main__":
    main()
