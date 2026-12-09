"""Lay out one ZJU-MoCap subject (official CoreView_XXX archive) the way GauHuman's reader expects (my_XXX).

GauHuman's `readCamerasZJUMoCapRefine` wants, under data/zju_mocap_refine/my_XXX/:
  annots.npy                 cams + per-frame image lists, image paths containing "images/"
  images/<cam>/<frame>.jpg   (the mask path is the image path with images->mask, jpg->png)
  mask/<cam>/<frame>.png
  smpl_params/<i>.npy        dict with Rh, Th, poses, shapes      (i = frame number from the file name)
  smpl_vertices/<i>.npy      (6890, 3) world-space SMPL vertices

The official archive has Camera_B*/ image folders, mask folders, SMPL parameter and vertex folders and an annots.npy
whose image paths are "Camera_B1/000000.jpg". This script builds the expected layout with symlinks (nothing is
copied) and rewrites annots.npy with an "images/" prefix. It prefers the refined SMPL fits (new_params,
new_vertices) and the CIHP masks when present, and prints every choice.

Usage: python tools/zju_prepare.py --src /tmp/raw/CoreView_377 --dst data/zju_mocap_refine/my_377
"""
import argparse
import os

import numpy as np

MASK_DIRS = ["mask_cihp", "mask", "schp"]
PARAM_DIRS = ["new_params", "smpl_params", "params"]
VERT_DIRS = ["new_vertices", "smpl_vertices", "vertices"]


def first_existing(src, names, probe):
    for n in names:
        if os.path.exists(os.path.join(src, n, probe)):
            return n
    raise FileNotFoundError(f"none of {names} in {src} contains {probe}")


def link(target, name):
    if os.path.islink(name) or os.path.exists(name):
        return
    os.symlink(os.path.abspath(target), name)


def prepare(src, dst):
    annots = np.load(os.path.join(src, "annots.npy"), allow_pickle=True).item()
    ims0 = list(annots["ims"][0]["ims"])
    cam_dirs = sorted({p.split("/")[0] for p in ims0})
    probe_img = ims0[0]                                    # e.g. Camera_B1/000000.jpg
    frame0 = int(os.path.splitext(os.path.basename(probe_img))[0])
    mask_dir = first_existing(src, MASK_DIRS, os.path.splitext(probe_img)[0] + ".png")
    param_dir = first_existing(src, PARAM_DIRS, f"{frame0}.npy")
    vert_dir = first_existing(src, VERT_DIRS, f"{frame0}.npy")

    os.makedirs(os.path.join(dst, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst, "mask"), exist_ok=True)
    for c in cam_dirs:
        link(os.path.join(src, c), os.path.join(dst, "images", c))
        link(os.path.join(src, mask_dir, c), os.path.join(dst, "mask", c))
    link(os.path.join(src, param_dir), os.path.join(dst, "smpl_params"))
    link(os.path.join(src, vert_dir), os.path.join(dst, "smpl_vertices"))

    out = dict(annots)
    out["ims"] = [dict(f, ims=["images/" + p for p in f["ims"]]) for f in annots["ims"]]
    np.save(os.path.join(dst, "annots.npy"), out, allow_pickle=True)

    p = np.load(os.path.join(dst, "smpl_params", f"{frame0}.npy"), allow_pickle=True).item()
    missing = [k for k in ("Rh", "Th", "poses", "shapes") if k not in p]
    assert not missing, f"SMPL params lack {missing}"
    assert os.path.exists(os.path.join(dst, out["ims"][0]["ims"][0]))
    print(f"{os.path.basename(dst)}: {len(annots['ims'])} frames x {len(cam_dirs)} cameras | masks: {mask_dir} | "
          f"SMPL: {param_dir}, {vert_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    prepare(a.src, a.dst)


if __name__ == "__main__":
    main()
