"""Build and execute notebooks/vpskin_results.ipynb: every headline number recomputed from the shipped CSVs.

Needs no GPU and no licensed data, so anyone can run it (Colab, Kaggle or a laptop). Run from the repo root:

    python tools/build_results_notebook.py
"""
import os

import nbformat as nbf
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks", "vpskin_results.ipynb")
RAW = "https://github.com/Harsha081459/vpskin-gs/blob/vpskin/notebooks/"
COLAB = "https://colab.research.google.com/github/Harsha081459/vpskin-gs/blob/vpskin/notebooks/vpskin_results.ipynb"
KAGGLE = "https://kaggle.com/kernels/welcome?src=" + RAW + "vpskin_results.ipynb"

MD, CODE = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    MD(f"""# VP-Skin: results, recomputed from the raw run files

AID 836, Problem Statement 2. [Open in Colab]({COLAB}) | [Open in Kaggle]({KAGGLE}) | [Report](../report/report.pdf)

This notebook needs **no GPU and no licensed data** and runs in under a minute. It reads the per-run CSV files in
`results/` and recomputes the main numbers of the report, including the ones that go against us. To *train* the models
yourself, use [`vpskin_kaggle.ipynb`](vpskin_kaggle.ipynb)."""),
    CODE("""import os, subprocess, sys
for p in (".", "..", "vpskin-gs"):
    if os.path.exists(os.path.join(p, "results", "synthetic_gmm", "all_runs.csv")):
        ROOT = os.path.abspath(p); break
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "vpskin",
                    "https://github.com/Harsha081459/vpskin-gs.git"], check=True)
    ROOT = os.path.abspath("vpskin-gs")
sys.path.insert(0, ROOT)
import pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display

def runs(path, ds):
    d = pd.read_csv(os.path.join(ROOT, "results", path), keep_default_na=True)
    return d[(d.dataset == ds) & d.tag.isna()]

syn_all = runs("synthetic_gmm/all_runs.csv", "synthetic")
syn = syn_all[syn_all.seed == 0]
psr, ps = runs("real/ps_all_runs.csv", "psr"), runs("real/ps_all_runs.csv", "ps")
zju = runs("real/zju_all_runs.csv", "zju")
SETS = {"synthetic (3D ground truth)": syn, "People-Snapshot, refined poses": psr,
        "People-Snapshot, original poses": ps, "ZJU-MoCap": zju}
NAMES = {"B0": "B0 GauHuman (baseline)", "B1": "B1 quaternion averaging", "A1": "A1 DQS (C1)", "A2": "A2 iso @ training poses",
         "A3": "A3 iso @ motion prior (C3)", "A3n": "A3n iso @ noisy poses", "A4": "A4 DQS + A3", "A6": "A6 full method",
         "A7": "A7 full @ training poses"}
print({k: f"{v.subject.nunique()} subjects, {v.variant.nunique()} variants" for k, v in SETS.items()})"""),
    MD("""## 1. Main result: fewer tears at the same image quality

*Tear rate:* share of neighbouring Gaussian pairs that end up more than 50% further apart, on 20 motions never used in
training. *PSNR:* held-out images."""),
    CODE("""rows = []
for name, d in SETS.items():
    m = d.groupby("variant")[["E5_tear", "test_psnr"]].mean()
    rows.append({"test set": name, "tears B0 (%)": 100 * m.E5_tear.B0, "tears A6 (%)": 100 * m.E5_tear.A6,
                 "fewer tears": f"{m.E5_tear.B0 / m.E5_tear.A6:.1f}x", "PSNR B0": m.test_psnr.B0, "PSNR A6": m.test_psnr.A6,
                 "PSNR change (dB)": m.test_psnr.A6 - m.test_psnr.B0})
pd.DataFrame(rows).set_index("test set").round(2)"""),
    CODE("""order = list(NAMES); x = range(len(order)); w = 0.2
fig, ax = plt.subplots(figsize=(9, 2.9))
for k, (name, d) in enumerate(SETS.items()):
    t = 100 * d.groupby("variant").E5_tear.mean().reindex(order)
    ax.bar([i + (k - 1.5) * w for i in x], t, w - 0.03, label=name, color=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"][k])
ax.axvspan(2.5, 8.5, color="#f2f2f2", zorder=0); ax.text(5.5, 1.9, "with our isometry loss type", ha="center", color="#555")
ax.set_xticks(list(x), order); ax.set_ylabel("tear rate (%)"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=2, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.3)); plt.show()"""),
    MD("""## 2. Does it matter where the extra poses come from?

Same loss, different poses: motion prior (A3, A6) against training poses (A2, A7). Each pair is one subject."""),
    CODE("""rows = []
for name, d in list(SETS.items())[1:]:
    for a, b in (("A3", "A2"), ("A6", "A7")):
        for col, lab in (("E5_drift_median", "drift"), ("E5_tear", "tears")):
            p = d.pivot_table(index="subject", columns="variant", values=col)
            rows.append({"test set": name, "pair": f"{a} vs {b}", "metric": lab, "prior wins": int((p[a] < p[b]).sum()), "of": len(p)})
t = pd.DataFrame(rows).pivot_table(index=["test set", "pair"], columns="metric", values=["prior wins", "of"], aggfunc="first")
drift = [r for r in rows if r["metric"] == "drift"]
print(f"Drift is lower with motion-prior poses in {sum(r['prior wins'] for r in drift)} of {sum(r['of'] for r in drift)} paired comparisons on real video.")
t"""),
    MD("""On synthetic data this advantage does **not** appear: the synthetic training motion already comes from the same
prior. The pairs share subjects and one seed, so they show consistency, not independent samples.

## 3. All nine planned variants on synthetic data (report, Table I)"""),
    CODE("""t = syn.groupby("variant")[["test_psnr", "test_lpips_x1000", "E4_all_chamfer", "E4_joint_chamfer", "E5_tear", "E6_twist180", "E6_radius180"]].mean().reindex(order)
t["E5_tear"] *= 100; t.index = [NAMES[i] for i in t.index]
t.columns = ["PSNR", "LPIPS x1000", "Chamfer (cm)", "joint Chamfer (cm)", "tears (%)", "volume kept, 180° twist", "radius kept, 180° twist"]
t.round(3)"""),
    MD("""## 4. What it costs: 3D accuracy

The avatar is more coherent but less accurate. *Off-surface* is the share of Gaussians more than 3 cm from the true
surface. No loss is related to it, and the threshold was fixed before measuring. These runs were added after the planned
study (post hoc): A3v adds the volume loss, A3p and A6p apply isometry only within one body part, `-iso0.1` and `-iso0.3`
weaken the loss, and A3t ignores stretch below 20%. A3t keeps A3's tear rate with clearly less 3D error, but GauHuman (B0)
stays the most accurate. One seed, synthetic data only."""),
    CODE("""ph = pd.read_csv(os.path.join(ROOT, "results", "synthetic_posthoc", "all_runs.csv"))
ph["id"] = ph.variant + ph.tag.fillna("")
ph = ph[ph.stray_stray3.notna()]
ph = ph[ph.groupby("id").subject.transform("nunique") == 3]
t = ph.groupby("id")[["test_psnr", "E5_tear", "E4_joint_chamfer", "stray_stray3"]].mean()
t[["E5_tear", "stray_stray3"]] *= 100
t.columns = ["PSNR", "tears (%)", "joint Chamfer (cm)", "off-surface (%)"]
t.loc[[i for i in ["B0", "A3", "A3v", "A3p", "A3t", "A3-iso0.1", "A3-iso0.3", "A6", "A6p"] if i in t.index]].round(3)"""),
    CODE("""s = syn_all[syn_all.variant.isin(["B0", "A6"])].groupby(["variant", "seed"])[["test_psnr", "E4_joint_chamfer"]].mean()
print("Three seeds x three subjects, mean and spread over seeds:")
s.groupby("variant").agg(["mean", "std"]).round(3)"""),
    MD("""## 5. Rendered avatars

Held-out frame where the baseline tears most (top) and a 180° elbow twist (bottom). The change is geometric and hard to
see: the images look almost alike."""),
    CODE("""display(Image(os.path.join(ROOT, "results", "readme", "avatars.png"), width=760))"""),
    MD("""## 6. Checks requested after the study

`results/ta/all_runs.csv` holds the later runs. Learning β counts only if A6 has a lower joint Chamfer than A6f
(β fixed at 0.5) on all 3 original subjects and on at least 2 of 3 new ones. A6 rows tagged `-lab` are the re-run on
the same GPU as A6f, and those are the ones compared. The clothed CAPE subject is kept out of the mean."""),
    CODE("""ta = pd.read_csv(os.path.join(ROOT, "results", "ta", "all_runs.csv"))
ta = ta[(ta.dataset == "synthetic") & (ta.seed == 0) & ~ta.subject.str.startswith("cape")]
lab = ta[ta.tag == "-lab"]
base = ta[ta.tag.isna() & ~ta.exp.isin(lab.exp.str.replace("-lab", "", regex=False))]
use = pd.concat([base, lab.assign(tag=pd.NA)])
rows = []
for s, g in use[use.variant.isin(["A6", "A6f"])].groupby("subject"):
    j = g.set_index("variant").E4_joint_chamfer
    rows.append({"subject": s, "A6": j.get("A6"), "A6f": j.get("A6f"), "A6 lower": j.get("A6") < j.get("A6f")})
t = pd.DataFrame(rows).sort_values("subject")
print(f"A6 lower on {int(t['A6 lower'].sum())} of {len(t)} subjects")
t.round(3)"""),
    MD("""## 7. The volume formula, checked numerically

Linear blend skinning scales the volume of a Gaussian between two bones at angle θ by
$1-2w(1-w)(1-\\cos\\theta)$. Dual-quaternion skinning keeps it at 1. This uses the repository's own skinning code."""),
    CODE("""import math
try:
    import torch
    from vpskin.skinning import dqs, lbs
    out = []
    for deg in (0, 60, 120, 180):
        th = math.radians(deg); G = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
        G[1, :2, :2] = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=torch.float64)
        for wt in (0.25, 0.5):
            W = torch.tensor([[1 - wt, wt]], dtype=torch.float64)
            det = lambda f: abs(torch.linalg.det(f(W, G)[2])[0].item())
            out.append({"angle (deg)": deg, "weight w": wt, "formula": 1 - 2 * wt * (1 - wt) * (1 - math.cos(th)), "LBS code": det(lbs), "DQS code": det(dqs)})
    display(pd.DataFrame(out).round(4))
except ImportError:
    print("PyTorch is not installed here; this check is optional.")"""),
]


def main():
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
    for c in nb.cells:
        c.metadata.pop("execution", None)
    nbf.write(nb, OUT)
    print("wrote", OUT, "cells with output:", sum(bool(c.get("outputs")) for c in nb.cells))


if __name__ == "__main__":
    main()
