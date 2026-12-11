"""A synthetic subject whose ground truth is NOT SMPL (TA question 1): one CAPE subject in clothes, with the
procedural texture and cameras of tools/make_synthetic.py, written in the same folder format.

CAPE (cape.is.tue.mpg.de, licensed, stays on the lab server) has captured clothed people registered to the SMPL
topology (6890 vertices). Every frame <seq>/<seq>.NNNNNN.npz holds v_posed (clothed, posed, in metres, with transl
added), pose (72) and transl (3); minimal_body_shape/<subj>/<subj>_minimal.npy is the subject's body without clothes.

Choice by a fixed rule (10 Dec 2026, before any training): the first subject in alphabetical order that has a
clothing type with at least 5 sequences, and the first such clothing type. Within it, the first sequence in
alphabetical order with at least 100 frames trains; the next 4 test; the first remaining one gives validation frames.

The avatar gets SMPL parameters: the CAPE pose and 10 betas fitted to the minimal body by linear least squares on the
SMPL shape directions. The ground truth (smpl_vertices) is the CLOTHED mesh, so neither DQS nor LBS matches it by
construction. smpl_joints are the SMPL joints of the fitted body. The global rotation and translation are removed, and
the same turning angle and cameras as make_synthetic.py are applied.

  python tools/make_cape.py --cape ~/3dcv/data/cape/cape_release --smpl assets/SMPL_NEUTRAL.pkl --out data/synthetic/cape0
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.make_synthetic import render_view  # noqa: E402
from vpskin.raster import look_at  # noqa: E402
from vpskin.smpl_lite import SMPLLite, rodrigues  # noqa: E402

MAX_MEAN_CM = 3.0     # check before training: fitted SMPL vs clothed mesh, mean distance over all frames
MAX_SHIFT_CM = 3.0    # and the centroid offset in every frame (a rotated or shifted body shows up here)


def frames_of(seq_dir):
    return sorted(glob.glob(os.path.join(seq_dir, "*.npz")))


def choose(cape_root, min_seqs=5, min_train=100, n_test=4):
    """The fixed selection rule (module docstring). Returns (subject, clothing, train, tests, val or None)."""
    root = os.path.join(cape_root, "sequences")
    for subj in sorted(os.listdir(root)):
        by = defaultdict(list)
        for q in sorted(os.listdir(os.path.join(root, subj))):
            if frames_of(os.path.join(root, subj, q)):
                by[q.split("_")[0]].append(q)
        for cloth in sorted(by):
            seqs = by[cloth]
            if len(seqs) < min_seqs:
                continue
            long_ = [q for q in seqs if len(frames_of(os.path.join(root, subj, q))) >= min_train]
            if not long_:
                continue
            train = long_[0]
            rest = seqs[seqs.index(train) + 1:]
            if len(rest) < n_test:
                continue
            tests = rest[:n_test]
            unused = [q for q in seqs if q != train and q not in tests]
            return subj, cloth, train, tests, (unused[0] if unused else None)
    raise SystemExit("no CAPE subject satisfies the rule")


def fit_betas(smpl, minimal):
    """10 SMPL betas for the minimal (unclothed) body: least squares on the shape directions."""
    A = smpl.shapedirs.reshape(-1, 10).cpu().numpy().astype(np.float64)
    b = (minimal - smpl.v_template.cpu().numpy()).reshape(-1)
    betas = np.linalg.lstsq(A, b, rcond=None)[0]
    res = np.linalg.norm((A @ betas - b).reshape(-1, 3), axis=1)
    return betas, float(res.mean() * 100), float(res.max() * 100)


def unroot(smpl, frame, betas):
    """CAPE frame -> (clothed vertices, fitted SMPL vertices, SMPL joints, pose with zero root), root-free.
    SMPL rotates about the rest pelvis J0: v = R0 (v' - J0) + J0 (+ transl), so v' = R0^T (v - transl - J0) + J0."""
    dt = smpl.dtype
    pose = torch.as_tensor(frame["pose"], dtype=dt).reshape(1, 72)
    b = torch.as_tensor(betas, dtype=dt)[None]
    R0 = rodrigues(pose[:, :3])[0]
    J0 = torch.einsum("jv,vc->jc", smpl.J_regressor, smpl.v_template + torch.einsum("vcl,l->vc", smpl.shapedirs, b[0]))[0]
    clothed = torch.as_tensor(frame["v_posed"] - frame["transl"][None], dtype=dt)
    clothed = (clothed - J0) @ R0 + J0                  # row-vector form of R0^T (v - J0) + J0
    p0 = pose.clone(); p0[:, :3] = 0
    v, J, _ = smpl.forward(p0, b)
    return clothed, v[0], J[0], p0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cape", required=True, help="CAPE release folder (has sequences/ and minimal_body_shape/)")
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--focal", type=float, default=1.15, help="focal length in units of image width")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_views", type=int, default=8)
    ap.add_argument("--n_test_per_seq", type=int, default=12, help="12 x 4 = 48 test frames, as in make_synthetic.py")
    ap.add_argument("--n_val", type=int, default=8)
    ap.add_argument("--min_train", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="write the subject even if the fit check fails")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    torch.set_grad_enabled(False)
    dt = torch.float64
    smpl = SMPLLite(a.smpl, dtype=dt)

    subj, cloth, train_seq, test_seqs, val_seq = choose(a.cape, min_train=a.min_train)
    seq_root = os.path.join(a.cape, "sequences", subj)
    minimal = np.load(os.path.join(a.cape, "minimal_body_shape", subj, f"{subj}_minimal.npy"))
    betas, fit_mean, fit_max = fit_betas(smpl, minimal)
    print(f"subject {subj} ({cloth}); train {train_seq}; test {test_seqs}; val {val_seq}; "
          f"shape fit residual {fit_mean:.2f} cm mean, {fit_max:.2f} cm max")

    def pick(seq, n):
        fs = frames_of(os.path.join(seq_root, seq))
        return [fs[i] for i in np.linspace(0, len(fs) - 1, n).astype(int)]

    tr = frames_of(os.path.join(seq_root, train_seq))
    tr_idx = np.linspace(0, len(tr) - 1, a.n_train).astype(int)
    train_files = [tr[i] for i in tr_idx]
    if val_seq:
        val_files = pick(val_seq, a.n_val)
    else:   # no spare sequence: training-motion frames halfway between the ones used for training
        mid = sorted(set(((tr_idx[:-1] + tr_idx[1:]) // 2).tolist()) - set(tr_idx.tolist()))
        val_files = [tr[i] for i in np.array(mid)[np.linspace(0, len(mid) - 1, a.n_val).astype(int)]]
    test_files = [f for q in test_seqs for f in pick(q, a.n_test_per_seq)]

    canon, _, _ = smpl.forward(torch.zeros(1, 72, dtype=dt), torch.as_tensor(betas, dtype=dt)[None])
    canon = canon[0]             # texture coordinates: fixed per vertex, so the pattern is printed on the cloth
    part_v = smpl.weights.argmax(1)

    H = W = a.res
    f = a.focal * W
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=dt)
    frames = []
    for i, p in enumerate(train_files):
        frames.append((p, 2 * math.pi * i / a.n_train, [0], "train"))
    for p in val_files:
        frames.append((p, rng.uniform(0, 2 * math.pi), list(range(1, a.n_views + 1)), "val"))
    for p in test_files:
        frames.append((p, rng.uniform(0, 2 * math.pi), list(range(1, a.n_views + 1)), "test"))

    centre = np.array([0.0, float(canon[:, 1].mean()), 0.0])
    cams = {"K": [], "D": [], "R": [], "T": []}
    for v in range(a.n_views + 1):
        az = 0.0 if v == 0 else 2 * math.pi * (v - 1) / a.n_views + math.pi / a.n_views
        eye = centre + 3.6 * np.array([math.sin(az), 0.15, math.cos(az)])
        R, t = look_at(eye, centre)
        cams["K"].append(K.numpy()); cams["D"].append(np.zeros((5, 1)))
        cams["R"].append(R.numpy()); cams["T"].append((t.numpy() * 1000.0)[:, None])   # mm

    # check before writing anything: the fitted SMPL body must lie close to the clothed mesh in every frame
    checks = []
    for path, *_ in frames:
        clothed, body, _, _ = unroot(smpl, np.load(path), betas)
        d = (clothed - body).norm(dim=1)
        checks.append({"frame": os.path.basename(path), "mean_cm": float(d.mean() * 100),
                       "p95_cm": float(d.quantile(0.95) * 100),
                       "shift_cm": float((clothed.mean(0) - body.mean(0)).norm() * 100)})
    worst_mean = max(c["mean_cm"] for c in checks)
    worst_shift = max(c["shift_cm"] for c in checks)
    ok = np.mean([c["mean_cm"] for c in checks]) < MAX_MEAN_CM and worst_shift < MAX_SHIFT_CM
    print(f"fit check: mean distance {np.mean([c['mean_cm'] for c in checks]):.2f} cm (worst frame {worst_mean:.2f}), "
          f"worst centroid shift {worst_shift:.2f} cm -> {'OK' if ok else 'FAILED'}")
    os.makedirs(a.out, exist_ok=True)
    json.dump(checks, open(os.path.join(a.out, "fit_check.json"), "w"), indent=1)
    if not ok and not a.force:
        raise SystemExit(f"FIT CHECK FAILED (limits {MAX_MEAN_CM} cm mean, {MAX_SHIFT_CM} cm shift); see fit_check.json")

    for d in ("smpl_params", "smpl_vertices", "smpl_joints"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    ims = []
    for fi, (path, yaw, views, kind) in enumerate(frames):
        clothed, _, J, pose = unroot(smpl, np.load(path), betas)
        Rh = np.array([[0.0, yaw, 0.0]])
        Rw = rodrigues(torch.as_tensor(Rh, dtype=dt))[0]
        vw, Jw = clothed @ Rw.T, J @ Rw.T              # world = R_h x + Th, Th = 0
        np.save(os.path.join(a.out, "smpl_vertices", f"{fi}.npy"), vw.numpy().astype(np.float32))
        np.save(os.path.join(a.out, "smpl_joints", f"{fi}.npy"), Jw.numpy().astype(np.float32))
        np.save(os.path.join(a.out, "smpl_params", f"{fi}.npy"),
                {"Rh": Rh.astype(np.float32), "Th": np.zeros((1, 3), np.float32),
                 "shapes": betas[None].astype(np.float32), "poses": pose.numpy().astype(np.float32)})
        row = []
        for v_id in range(a.n_views + 1):
            rel = f"images/{v_id:02d}/{fi:06d}.jpg"
            row.append(rel)
            if v_id not in views:
                continue
            img, msk = render_view(smpl, vw, torch.as_tensor(cams["R"][v_id]), torch.as_tensor(cams["T"][v_id][:, 0] / 1000.0),
                                   K, H, W, canon, part_v)
            os.makedirs(os.path.join(a.out, "images", f"{v_id:02d}"), exist_ok=True)
            os.makedirs(os.path.join(a.out, "mask", f"{v_id:02d}"), exist_ok=True)
            cv2.imwrite(os.path.join(a.out, rel), (img[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(a.out, rel.replace("images", "mask").replace(".jpg", ".png")), msk.astype(np.uint8) * 255)
        ims.append({"ims": row, "kind": kind})
        if fi % 20 == 0:
            print(f"frame {fi}/{len(frames)} ({kind})")

    np.save(os.path.join(a.out, "annots.npy"), {"cams": cams, "ims": ims})
    idx = {k: [i for i, fr in enumerate(frames) if fr[3] == k] for k in ("train", "val", "test")}
    test_views = list(range(1, a.n_views + 1))
    base = {"image_scaling": 1.0, "train": {"views": [0], "frames": idx["train"]}}
    json.dump({**base, "test": {"views": test_views, "frames": idx["test"]}}, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    json.dump({**base, "test": {"views": test_views, "frames": idx["val"]}}, open(os.path.join(a.out, "split_val.json"), "w"), indent=1)
    json.dump({"source": "CAPE", "subject": subj, "clothing": cloth, "train_motion": train_seq, "test_motions": test_seqs,
               "val_motion": val_seq, "betas": betas.tolist(), "shape_fit_cm": {"mean": fit_mean, "max": fit_max},
               "fit_check_cm": {"mean": float(np.mean([c["mean_cm"] for c in checks])), "worst_frame_mean": worst_mean,
                                "worst_shift": worst_shift},
               "frames": {k: len(v) for k, v in idx.items()}, "res": a.res, "seed": a.seed},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("done:", {k: len(v) for k, v in idx.items()}, "->", a.out)


if __name__ == "__main__":
    main()
