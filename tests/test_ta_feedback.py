"""Checks for the TA's three points (10 Dec): the fixed-beta variants (TA3), the CAPE subject converter (TA1, on a
FAKE CAPE release made from the mock SMPL) and the aggregate tables that answer both. CPU only."""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests.mock_smpl import make_mock_smpl  # noqa: E402
from vpskin.smpl_lite import SMPLLite, rodrigues  # noqa: E402


# ---------------- TA3: beta fixed at 0.5 ----------------

def test_fixed_beta_variants_registered():
    from tools import run_experiments as rx
    for v in ("A6f", "A6t", "A6ft"):
        assert rx.VARIANTS[v] == rx.VARIANTS["A6"] and v in rx.POST_HOC
    assert "--beta_lr 0" in rx.VARIANT_ARGS["A6f"] and "--beta_lr 0" in rx.VARIANT_ARGS["A6ft"]
    assert "--beta_lr" not in rx.VARIANT_ARGS["A6t"] and "--reg_iso_tol 0.2" in rx.VARIANT_ARGS["A6t"]
    src = open(os.path.join(ROOT, "tools", "run_experiments.py")).read()
    for v in ("A6f", "A6t", "A6ft"):          # lab_step3.sh finds new variants with grep '^    "<v>":'
        assert re.search(rf'^    "{v}":', src, re.M)


def test_beta_lr_zero_keeps_blend_at_half():
    pytest.importorskip("torch")
    from nets.beta_field import BetaField
    f = BetaField()
    opt = torch.optim.Adam([{"params": f.parameters(), "lr": 0.0, "name": "beta_field"}])
    x = torch.rand(1, 500, 3)
    for _ in range(5):
        opt.zero_grad()
        loss = (torch.sigmoid(f(x)) - 0.9).pow(2).mean()   # pulls beta away from 0.5
        loss.backward()
        opt.step()
    b = torch.sigmoid(f(x))
    assert torch.allclose(b, torch.full_like(b, 0.5))


def test_torn_points_match_tear_metric():
    """TA2 tear maps must use the metric's definition: coincident twins (rest < 1 mm) are not torn by tiny moves."""
    from vpskin.regularizers import drift_stats, torn_points
    xyz = torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]])
    edges = torch.tensor([[0, 1], [1, 2], [2, 3]])
    rest = (xyz[edges[:, 0]] - xyz[edges[:, 1]]).norm(dim=1)
    posed = xyz.clone()
    posed[1, 1] = 0.0002                       # twins drift 0.2 mm apart: below the 1 mm floor, not a tear
    posed[3, 0] = 0.4                          # edge 2-3 doubles: a tear
    m = torn_points(posed, edges, rest)
    assert m.tolist() == [False, False, True, True]
    assert drift_stats(posed, edges, rest)["tear"] == pytest.approx(1 / 3)


# ---------------- TA1: CAPE converter on a fake release ----------------

def fake_cape(root, smpl_path, seed=0):
    """Two subjects: 00001 has only 2 sequences (skipped by the rule), 00002 has 6 'shortlong' ones."""
    rng = np.random.default_rng(seed)
    smpl = SMPLLite(smpl_path, dtype=torch.float64)
    betas = torch.as_tensor(rng.normal(0, 1, (1, 10)))
    lens = {"shortlong_a": 4, "shortlong_b": 12, "shortlong_c": 5, "shortlong_d": 6, "shortlong_e": 5, "shortlong_f": 5}
    for subj, seqs in (("00001", {"longlong_x": 12, "longlong_y": 12}), ("00002", lens)):
        os.makedirs(os.path.join(root, "minimal_body_shape", subj), exist_ok=True)
        vmin = smpl.v_template + torch.einsum("vcl,l->vc", smpl.shapedirs, betas[0])
        np.save(os.path.join(root, "minimal_body_shape", subj, f"{subj}_minimal.npy"), vmin.numpy())
        for q, n in seqs.items():
            d = os.path.join(root, "sequences", subj, q)
            os.makedirs(d, exist_ok=True)
            for i in range(n):
                pose = torch.as_tensor(rng.normal(0, 0.2, (1, 72)))
                pose[0, :3] = torch.as_tensor(rng.normal(0, 0.5, 3))          # global rotation, to be removed
                transl = rng.normal(0, 0.5, 3)
                v, _, _ = smpl.forward(pose, betas)
                cloth = 0.01 * rng.standard_normal(v[0].shape)                # 1 cm of "clothing"
                np.savez(os.path.join(d, f"{q}.{i + 1:06d}.npz"), pose=pose[0].numpy(), transl=transl,
                         v_posed=v[0].numpy() + cloth + transl[None], v_cano=vmin.numpy())
    return betas[0].numpy()


@pytest.fixture(scope="module")
def cape(tmp_path_factory):
    pytest.importorskip("cv2")
    tmp = tmp_path_factory.mktemp("cape")
    smpl = make_mock_smpl(str(tmp / "SMPL_MOCK.pkl"))
    betas = fake_cape(str(tmp / "release"), smpl)
    r = subprocess.run([sys.executable, "tools/make_cape.py", "--cape", str(tmp / "release"), "--smpl", smpl,
                        "--out", str(tmp / "cape0"), "--res", "64", "--n_train", "6", "--n_views", "2",
                        "--n_test_per_seq", "2", "--n_val", "2", "--min_train", "10"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return tmp, smpl, betas


def test_cape_selection_rule():
    from tools.make_cape import choose
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        smpl = make_mock_smpl(os.path.join(t, "s.pkl"))
        fake_cape(os.path.join(t, "r"), smpl)
        subj, cloth, train, tests, val = choose(os.path.join(t, "r"), min_train=10)
    assert (subj, cloth) == ("00002", "shortlong")                    # 00001 has fewer than 5 sequences
    assert train == "shortlong_b"                                     # first with >= 10 frames (a has 4)
    assert tests == ["shortlong_c", "shortlong_d", "shortlong_e", "shortlong_f"] and val == "shortlong_a"


def test_cape_layout_and_truth(cape):
    tmp, smpl_path, betas = cape
    out = tmp / "cape0"
    meta = json.load(open(out / "meta.json"))
    assert meta["source"] == "CAPE" and meta["frames"] == {"train": 6, "val": 2, "test": 8}
    assert np.allclose(meta["betas"], betas, atol=1e-6)               # least squares recovers the shape exactly
    sp = json.load(open(out / "split.json"))
    assert sp["train"]["views"] == [0] and len(sp["test"]["frames"]) == 8
    smpl = SMPLLite(smpl_path, dtype=torch.float64)
    for f in sp["test"]["frames"][:3]:
        p = np.load(out / "smpl_params" / f"{f}.npy", allow_pickle=True).item()
        assert np.allclose(p["poses"][0, :3], 0) and np.allclose(p["Th"], 0)
        v, J, _ = smpl.forward(torch.as_tensor(p["poses"], dtype=torch.float64), torch.as_tensor(p["shapes"], dtype=torch.float64))
        Rw = rodrigues(torch.as_tensor(p["Rh"], dtype=torch.float64))[0]
        body = (v[0] @ Rw.T).numpy()
        gt = np.load(out / "smpl_vertices" / f"{f}.npy")
        d = np.linalg.norm(gt - body, axis=1)
        assert d.mean() < 0.03 and d.mean() > 0.005                   # clothed truth: near SMPL, but not SMPL
        assert np.linalg.norm(gt.mean(0) - body.mean(0)) < 0.005      # root rotation and translation removed
        assert np.allclose(np.load(out / "smpl_joints" / f"{f}.npy"), (J[0] @ Rw.T).numpy(), atol=1e-5)
    assert json.load(open(out / "fit_check.json"))[0]["mean_cm"] < 3


# ---------------- aggregate: TA3 verdict, CAPE kept out of the averages ----------------

def _write(out, ds, name, psnr, jc, tear, beta=None):
    d = out / ds / name
    d.mkdir(parents=True)
    json.dump({"psnr": psnr, "ssim": 0.96, "lpips_x1000": 30.0, "tag": ""}, open(d / "metrics_test_1200.json", "w"))
    em = {"E5": {"tear": tear, "drift": 0.1}, "E4": {"joint_chamfer": jc, "all_chamfer": jc - 0.2}}
    if beta is not None:
        em["beta"] = {"mean": beta, "region_mean": {"l_elbow": beta, "l_knee": beta}}
    json.dump(em, open(d / "eval_motion.json", "w"))


@pytest.mark.parametrize("learned_better", [True, False])
def test_aggregate_ta3_and_cape(tmp_path, learned_better):
    pytest.importorskip("pandas"); pytest.importorskip("matplotlib")
    out = tmp_path / "output"
    for i in range(6):
        s = f"subj{i}"
        _write(out, "synthetic", f"B0_{s}_s0", 33.0, 1.20, 0.010)
        _write(out, "synthetic", f"A6_{s}_s0", 33.0, 1.30 if learned_better else 1.40, 0.002, beta=0.3)
        _write(out, "synthetic", f"A6f_{s}_s0", 33.0, 1.35, 0.002, beta=0.5)
    _write(out, "synthetic", "B0_cape0_s0", 30.0, 9.99, 0.5)
    _write(out, "synthetic", "A1_cape0_s0", 30.0, 9.50, 0.5)
    res = tmp_path / "results"
    subprocess.run([sys.executable, "tools/aggregate.py", "--output", str(out), "--results", str(res)],
                   cwd=ROOT, check=True, capture_output=True)
    md = open(res / "tables.md", encoding="utf-8").read()
    dec = json.load(open(res / "decisions.json"))
    assert dec["beta"] == ("learned" if learned_better else "fixed")
    assert "beta = 0.500 in every region" in md
    assert "TA1: CAPE subject cape0" in md and "| A1 − B0 (DQS vs LBS, no losses) | -0.490" in md
    t2 = md.split("### T2")[1].split("###")[0]
    assert "9.99" not in t2 and "| B0 GauHuman (LBS) |" in t2      # CAPE is not in the main averages


def test_aggregate_matched_reruns_decide(tmp_path):
    """A6 re-runs tagged -lab replace the original A6 in the TA3 rule; the original reading is still reported, and the
    tagged runs stay out of the main tables."""
    pytest.importorskip("pandas"); pytest.importorskip("matplotlib")
    out = tmp_path / "output"
    for i in range(6):
        s = f"subj{i}"
        _write(out, "synthetic", f"B0_{s}_s0", 33.0, 1.20, 0.010)
        _write(out, "synthetic", f"A6_{s}_s0", 33.0, 1.40, 0.002, beta=0.3)       # original: fixed beta would win
        _write(out, "synthetic", f"A6f_{s}_s0", 33.0, 1.35, 0.002, beta=0.5)
        if i < 3:
            _write(out, "synthetic", f"A6-lab_{s}_s0", 33.0, 1.30, 0.002, beta=0.3)
    res = tmp_path / "results"
    subprocess.run([sys.executable, "tools/aggregate.py", "--output", str(out), "--results", str(res)],
                   cwd=ROOT, check=True, capture_output=True)
    md = open(res / "tables.md", encoding="utf-8").read()
    # old subjects use the -lab runs (1.30 < 1.35), new ones the originals (1.40): 3/3 old but 0/3 new, so still fixed
    assert "A6 lower joint CD on 3/3 old and 0/3 new" in md
    assert "A6 lower joint CD on 0/3 old and 0/3 new" in md          # the first, unmatched reading
    assert json.load(open(res / "decisions.json"))["beta"] == "fixed"
    t2 = md.split("### T2")[1].split("###")[0]
    assert "1.300" not in t2
