"""tools/zju_prepare.py on a tiny fake CoreView archive: the result must be readable by GauHuman's path logic."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.zju_prepare import prepare  # noqa: E402


@pytest.mark.skipif(sys.platform.startswith("win"), reason="symlinks need admin rights on Windows")
def test_layout_matches_gauhuman_reader(tmp_path):
    src = tmp_path / "CoreView_377"
    cams = ["Camera_B1", "Camera_B2"]
    for c in cams:
        for d in (c, f"mask_cihp/{c}"):
            (src / d).mkdir(parents=True)
        for f in range(2):
            (src / c / f"{f:06d}.jpg").write_bytes(b"jpg")
            (src / "mask_cihp" / c / f"{f:06d}.png").write_bytes(b"png")
    for d in ("new_params", "new_vertices"):
        (src / d).mkdir()
    for f in range(2):
        np.save(src / "new_params" / f"{f}.npy", {"Rh": np.zeros((1, 3)), "Th": np.zeros((1, 3)),
                                                  "poses": np.zeros((1, 72)), "shapes": np.zeros((1, 10))})
        np.save(src / "new_vertices" / f"{f}.npy", np.zeros((6890, 3)))
    annots = {"cams": {"K": [np.eye(3)] * 2},
              "ims": [{"ims": [f"{c}/{f:06d}.jpg" for c in cams]} for f in range(2)]}
    np.save(src / "annots.npy", annots, allow_pickle=True)

    dst = tmp_path / "zju_mocap_refine" / "my_377"
    prepare(str(src), str(dst))

    out = np.load(dst / "annots.npy", allow_pickle=True).item()
    for fr in out["ims"]:
        for rel in fr["ims"]:
            img = os.path.join(dst, rel)                                   # the reader's own path rules:
            assert os.path.exists(img)
            assert os.path.exists(img.replace("images", "mask").replace("jpg", "png"))
            i = int(os.path.basename(img)[:-4])
            assert os.path.exists(dst / "smpl_params" / f"{i}.npy")
            assert os.path.exists(dst / "smpl_vertices" / f"{i}.npy")
    assert out["cams"]["K"][0].shape == (3, 3)
