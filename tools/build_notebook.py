"""Generate notebooks/vpskin_kaggle.ipynb (run: python tools/build_notebook.py)."""
import json
import os

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r"""
# VP-Skin: reproducible Kaggle notebook (AID 836, Problem Statement 2)
**Baseline:** GauHuman (CVPR'24) @ `732ec0d`. **Ours:** volume-preserving rigid skinning (DQS for means *and*
covariances), a learned LBS↔DQS blend field, and image-free isometry/volume regularisation at poses from a motion prior.

**Reported results** (`results/synthetic_gmm/`) use `POSE_SOURCE = "gmm"`, `MODE = "synthetic"`, 3 subjects,
seeds 0 (all variants) and 0–2 (B0, A6). Same pipeline as `tools/ps2_server.sh`.

**Accelerator:** GPU T4 ×1 (16 GB). Every train/render/eval step appends peak VRAM, wall-clock and GPU-hours to
`results/runs.csv`.

**Inputs.** Licences forbid redistribution, so each user creates these as *private* Kaggle datasets from their own
downloads (see README):

| Kaggle dataset | Contents | Needed for |
|---|---|---|
| `smpl-models` | `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl` (or `SMPL_NEUTRAL.pkl`) **and** `gmm_08.pkl` (both from SMPLify) | everything |
| `amass-npz` (optional) | AMASS SMPL-H npz folders `CMU/`, `ACCAD/`, `BMLmovi/` | `POSE_SOURCE = "amass"` only |
| `zju-mocap-refine` | `my_377 … my_394` (Instant-NVR release) | E1, E3 |
| `people-snapshot` | raw `male-3-casual/ …` folders | E2 |
| `vpskin-wheels` (optional) | CUDA wheels exported by a previous run | fast install |
""")
code(r"""
# ---------------- configuration ----------------
MODE     = "smoke"      # smoke | synthetic | zju | ps | all
VARIANTS = ["all"]      # or e.g. ["B0", "A1", "A4", "A6"]
SEEDS    = [0]          # main table; use [0, 1, 2] for the B0-vs-A6 seed study
REPO_URL = "https://github.com/Harsha081459/vpskin-gs.git"
BRANCH   = "vpskin"
INPUT, WORK = "/kaggle/input", "/kaggle/working"
POSE_SOURCE = "gmm"     # gmm (SMPLify prior, as reported) | amass | fake (smoke test only, never reported)
SUBJECTS = ["subj0", "subj1", "subj2"]
""")
code(r"""
import subprocess, sys, os, glob, torch
print(sys.version)
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nvcc --version | tail -1",
                     shell=True, capture_output=True, text=True).stdout)
""")
code(r"""
%cd {WORK}
!git clone -q -b {BRANCH} {REPO_URL} vpskin-gs 2>/dev/null || (cd vpskin-gs && git pull -q)
%cd {WORK}/vpskin-gs
!git log --oneline -1
""")
code(r"""
# ---------------- install: cached wheels or a one-time build (~10 min) ----------------
os.environ["TORCH_CUDA_ARCH_LIST"] = "%d.%d" % torch.cuda.get_device_capability(0)   # 7.5 on a T4
cached = glob.glob(f"{INPUT}/vpskin-wheels/*.whl")
if cached:
    !pip install -q {" ".join(cached)}
else:
    for ext in ["simple-knn", "diff-gaussian-rasterization"]:
        r = subprocess.run(f"pip install --no-build-isolation --no-deps submodules/{ext}",
                           shell=True, capture_output=True, text=True)
        if r.returncode:                                  # show the compiler's own error, not pip's summary
            print(r.stdout[-6000:], r.stderr[-6000:])
            raise RuntimeError(f"building {ext} failed")
!pip install -q plyfile lpips==0.1.4 h5py
import diff_gaussian_rasterization, simple_knn; print("CUDA extensions OK")
""")
code(r"""
# ---------------- data preparation ----------------
os.makedirs("assets", exist_ok=True); os.makedirs("data", exist_ok=True)
if MODE == "smoke":
    # No licensed data needed: a mock SMPL and fake AMASS motions. This only checks that the whole pipeline
    # (build, data generation, train, render, evaluation, aggregation) runs; its numbers mean nothing.
    sys.path.insert(0, os.getcwd())
    for m in [m for m in sys.modules if m == "tests" or m.startswith("tests.")]:
        del sys.modules[m]          # Kaggle's image ships its own `tests` package; use the repo's
    from tests.mock_smpl import make_mock_smpl
    from tests.test_data_pipeline import fake_amass
    make_mock_smpl("assets/SMPL_NEUTRAL.pkl")
    fake_amass(f"{WORK}/fake_amass", ["CMU", "ACCAD", "BMLmovi"])
    POSES = "data/poses_smoke"
    !python tools/make_pose_bank.py --amass_root {WORK}/fake_amass --out {POSES} --n_test 2 --test_len 60 --train_len 150
    !python tools/make_synthetic.py --smpl assets/SMPL_NEUTRAL.pkl --motions {POSES} --out data/synthetic/subj0 --res 256 --n_train 30 --n_views 4 --n_test_motions 1 --test_stride 20 --n_val 2
    P = f"--pose_bank {POSES}/pose_bank_reg.npy --motions {POSES}/test_motions.npz"
else:
  smpl_src = (glob.glob(f"{INPUT}/smpl-models/**/basicModel_neutral*.pkl", recursive=True) +
              glob.glob(f"{INPUT}/smpl-models/**/SMPL_NEUTRAL.pkl", recursive=True))[0]
  !python tools/clean_smpl.py "{smpl_src}" assets/SMPL_NEUTRAL.pkl

  POSES = "data/poses"
  if not os.path.exists(f"{POSES}/pose_bank_reg.npy"):
      if POSE_SOURCE == "gmm":
          gmm = glob.glob(f"{INPUT}/smpl-models/**/gmm_08.pkl", recursive=True)[0]
          !python tools/make_gmm_motions.py --gmm "{gmm}" --out {POSES}
      else:
          if POSE_SOURCE == "fake":   # smoke test only
              from tests.test_data_pipeline import fake_amass
              fake_amass(f"{WORK}/fake_amass", ["CMU", "ACCAD", "BMLmovi"]); amass_root = f"{WORK}/fake_amass"
          else:
              amass_root = glob.glob(f"{INPUT}/amass-npz*")[0]
          !python tools/make_pose_bank.py --amass_root "{amass_root}" --out {POSES}
  P = f"--pose_bank {POSES}/pose_bank_reg.npy --motions {POSES}/test_motions.npz"

  if MODE in ("synthetic", "all"):
      for i, subj in enumerate(SUBJECTS):
          if not os.path.exists(f"data/synthetic/{subj}/split_val.json"):
              !python tools/make_synthetic.py --smpl assets/SMPL_NEUTRAL.pkl --motions {POSES} --out data/synthetic/{subj} --seed {i}

  if MODE in ("zju", "all"):
      !ln -sfn {INPUT}/zju-mocap-refine data/zju_mocap_refine
      !python tools/make_splits.py --zju_root data/zju_mocap_refine --out configs/splits

  if MODE in ("ps", "all"):
      ps_root = glob.glob(f"{INPUT}/people-snapshot*")[0]
      for s in ["male-3-casual", "male-4-casual", "female-3-casual", "female-4-casual"]:
          if not os.path.exists(f"data/people_snapshot/{s}/split.json"):
              !python tools/prep_peoplesnapshot.py --root "{ps_root}" --subject {s} --out data/people_snapshot/{s}
""")
code(r"""
!python -m pytest -q tests
""")
md(r"""
## Experiments
`tools/run_experiments.py` runs every (variant, subject, seed): train → render (E1/E2/E4 image metrics) →
novel-pose render (E3) → `eval_motion` (E4 geometry, E5 held-out motions, E6 twist/bend). Steps that already
finished are skipped, so you can re-run after a session timeout.
""")
code(r"""
v = " ".join(VARIANTS); s = " ".join(map(str, SEEDS))
if MODE == "smoke":
    !python tools/run_experiments.py --datasets synthetic --subjects subj0 --variants B0 A6 --iters 200 {P}
else:
    subs = " ".join(SUBJECTS)
    if MODE in ("synthetic", "all"):
        !python tools/run_experiments.py --datasets synthetic --subjects {subs} --variants {v} --seeds {s} {P}
    for ds in {"zju": ["zju"], "ps": ["ps"], "all": ["zju", "ps"]}.get(MODE, []):
        !python tools/run_experiments.py --datasets {ds} --variants {v} --seeds {s} {P}
""")
code(r"""
!python tools/aggregate.py
from IPython.display import Image, display
for f in sorted(glob.glob("results/figures/*.png")):
    display(Image(f))
""")
code(r"""
# ---------------- export (then 'Save Version' to keep /kaggle/working) ----------------
!mkdir -p {WORK}/export && cp -r results {WORK}/export/ && (cp -r {WORK}/wheels {WORK}/export/ 2>/dev/null || true)
!cd output && find . -name "*.json" | tar -czf {WORK}/export/metrics_json.tgz -T -
!ls -la {WORK}/export
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs("notebooks", exist_ok=True)
json.dump(nb, open("notebooks/vpskin_kaggle.ipynb", "w"), indent=1)
print("wrote notebooks/vpskin_kaggle.ipynb with", len(cells), "cells")
