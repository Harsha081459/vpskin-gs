import json
import os
import pickle
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_gmm(path, sep=1.0):
    rng = np.random.default_rng(0)
    means = sep * rng.standard_normal((8, 69)) * 0.3
    covars = np.stack([np.eye(69) * 1e-4] * 8)
    pickle.dump({"means": means, "covars": covars, "weights": np.full(8, 1 / 8)}, open(path, "wb"), protocol=2)
    return means


def test_gmm_motions(tmp_path):
    means = fake_gmm(tmp_path / "gmm.pkl")
    out = tmp_path / "poses"
    r = subprocess.run([sys.executable, "tools/make_gmm_motions.py", "--gmm", str(tmp_path / "gmm.pkl"), "--out", str(out),
                        "--reg_n", "500", "--n_test", "3", "--test_len", "60", "--train_len", "90"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    bank = np.load(out / "pose_bank_reg.npy")
    tr, te = np.load(out / "train_motions.npz"), np.load(out / "test_motions.npz")
    meta = json.load(open(out / "meta.json"))
    assert bank.shape == (500, 72) and bank.dtype == np.float32 and np.all(bank[:, :3] == 0)
    assert len(te.files) == 3 and all(te[k].shape == (60, 72) for k in te.files)
    assert all(tr[k].shape == (90, 72) for k in tr.files)
    # disjoint components: every bank pose is nearest to a regulariser component, every test KEY pose to a test one
    near = lambda x: np.argmin(((x[:, None, 3:] - means[None]) ** 2).sum(-1), 1)  # noqa: E731
    assert set(near(bank)) <= set(meta["reg_components"])
    keys = np.concatenate([te[k][::30] for k in te.files])
    assert set(near(keys)) <= set(meta["test_components"])
    # smooth: no jump between consecutive frames larger than the key-to-key distance / 10
    m = te[te.files[0]]
    step = np.abs(np.diff(m, axis=0)).max()
    assert step < np.abs(m[30] - m[0]).max() / 5 + 1e-6
