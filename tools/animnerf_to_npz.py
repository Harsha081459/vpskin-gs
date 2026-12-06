"""Merge Anim-NeRF-refined SMPL fits (ARAH/3DGS-Avatar per-frame npz) into one full-length pose file for
tools/prep_peoplesnapshot.py --poses_npz.

The refined fits exist only for the split frames (every 4th/6th frame). All other frames keep People-Snapshot's
original fit (reconstructed_poses.hdf5); they are not in any split, so they are never trained on or tested.

Per-frame input keys: root_orient (3), pose_body (63), pose_hand (6), trans (3), betas (1, 10).

    python tools/animnerf_to_npz.py --raw /data/people_snapshot_public/female-3-casual \
        --refined /data/animnerf_poses/female-3-casual --out data/ps_poses/female-3-casual.npz
"""
import argparse
import glob
import os

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="People-Snapshot subject folder (reconstructed_poses.hdf5)")
    ap.add_argument("--refined", required=True, help="folder of per-frame NNNNNN.npz refined fits")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with h5py.File(os.path.join(a.raw, "reconstructed_poses.hdf5"), "r") as h:
        poses = np.asarray(h["pose"], np.float32).reshape(-1, 72).copy()
        trans = np.asarray(h["trans"], np.float32).reshape(-1, 3).copy()
    files = sorted(glob.glob(os.path.join(a.refined, "*.npz")))
    assert files, f"no refined fits in {a.refined}"
    betas, used = [], []
    for f in files:
        i = int(os.path.splitext(os.path.basename(f))[0])
        if i >= len(poses):
            continue
        d = np.load(f, allow_pickle=False)
        poses[i] = np.concatenate([d["root_orient"], d["pose_body"], d["pose_hand"]]).astype(np.float32)
        trans[i] = d["trans"].astype(np.float32)
        betas.append(np.asarray(d["betas"], np.float32).reshape(-1)[:10])
        used.append(i)
    betas = np.stack(betas)
    spread = float(np.abs(betas - betas[0]).max())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, poses=poses, trans=trans, betas=betas.mean(0), refined_frames=np.asarray(used))
    print(f"{a.out}: {len(used)} refined of {len(poses)} frames, betas spread across frames {spread:.2e}")


if __name__ == "__main__":
    main()
