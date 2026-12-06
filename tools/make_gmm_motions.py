"""Pose bank + motions from the SMPLify GMM pose prior (fallback when AMASS is not available).

The prior (gmm_08.pkl, Bogo et al. 2016) is an 8-component Gaussian mixture over the 69-d SMPL body pose,
fitted on CMU motion capture. It ships with SMPLify / PyMAF-X data, so it needs no extra registration.

Disjointness (replaces "AMASS CMU vs ACCAD+BMLmovi"): the mixture components are split.
    regulariser bank + synthetic TRAINING motion : components NOT in --test_components
    held-out TEST motions                        : only --test_components (default 3, 4: 13% of the mass)
So the regulariser never sees a pose drawn from the test components. Note: the components overlap in pose
space, so this split is weaker than disjoint AMASS subsets. The report must say so.

Motions: key poses drawn every --key_every frames, joined by per-joint quaternion slerp (smooth, 30 fps).

Usage:
    python tools/make_gmm_motions.py --gmm /path/gmm_08.pkl --out data/poses
Outputs (same format as tools/make_pose_bank.py, so every other tool works unchanged):
    pose_bank_reg.npy (P, 72), train_motions.npz {name: (T, 72)}, test_motions.npz {name: (T, 72)}, meta.json
"""
import argparse
import json
import os
import pickle

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def load_gmm(path):
    g = pickle.load(open(path, "rb"), encoding="latin1")
    return np.asarray(g["means"], np.float64), np.asarray(g["covars"], np.float64), np.asarray(g["weights"], np.float64)


def sample(means, covars, weights, comps, n, rng):
    """n body poses (n, 69) from the mixture restricted to `comps` (weights renormalised)."""
    w = weights[comps] / weights[comps].sum()
    k = rng.choice(comps, size=n, p=w)
    out = np.empty((n, means.shape[1]))
    for c in np.unique(k):
        idx = np.where(k == c)[0]
        out[idx] = rng.multivariate_normal(means[c], covars[c], size=len(idx))
    return out


def to72(body69):
    out = np.zeros((len(body69), 72), np.float32)       # root (joint 0) = 0, as in pose_prior.py
    out[:, 3:] = body69
    return out


def motion(keys69, key_every):
    """Slerp each of the 23 joints between consecutive key poses -> ((len(keys)-1)*key_every, 69)."""
    K = len(keys69)
    t_key = np.arange(K) * key_every
    t = np.arange((K - 1) * key_every)
    out = np.empty((len(t), 69))
    for j in range(23):
        r = Rotation.from_rotvec(keys69[:, 3 * j:3 * j + 3])
        out[:, 3 * j:3 * j + 3] = Slerp(t_key, r)(t).as_rotvec()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gmm", required=True)
    ap.add_argument("--out", default="data/poses")
    ap.add_argument("--test_components", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--reg_n", type=int, default=50000)
    ap.add_argument("--n_train_motions", type=int, default=2)
    ap.add_argument("--train_len", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=20)
    ap.add_argument("--test_len", type=int, default=120)
    ap.add_argument("--key_every", type=int, default=30, help="frames between key poses (1 s at 30 fps)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    means, covars, weights = load_gmm(a.gmm)
    allc = list(range(len(weights)))
    test_c = sorted(set(a.test_components))
    reg_c = [c for c in allc if c not in test_c]
    assert test_c and reg_c and set(test_c) <= set(allc)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    bank = to72(sample(means, covars, weights, reg_c, a.reg_n, rng))
    np.save(os.path.join(a.out, "pose_bank_reg.npy"), bank)

    def motions(comps, n, length, tag):
        nk = int(np.ceil(length / a.key_every)) + 1
        return {f"{tag}_{i:02d}": to72(motion(sample(means, covars, weights, comps, nk, rng), a.key_every)[:length])
                for i in range(n)}

    tr = motions(reg_c, a.n_train_motions, a.train_len, "gmm_train")
    te = motions(test_c, a.n_test, a.test_len, "gmm_test")
    np.savez(os.path.join(a.out, "train_motions.npz"), **tr)
    np.savez(os.path.join(a.out, "test_motions.npz"), **te)
    meta = {"source": os.path.basename(a.gmm), "reg_components": reg_c, "test_components": test_c,
            "reg_mass": float(weights[reg_c].sum()), "test_mass": float(weights[test_c].sum()),
            "reg_n": a.reg_n, "train_motions": list(tr), "test_motions": list(te), "key_every": a.key_every,
            "seed": a.seed}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"bank {bank.shape} from components {reg_c} (mass {meta['reg_mass']:.2f}); "
          f"{len(tr)} train motions; {len(te)} test motions x {a.test_len} from components {test_c} "
          f"(mass {meta['test_mass']:.2f})")


if __name__ == "__main__":
    main()
