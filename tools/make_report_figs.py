"""Report figures that need no GPU and no licensed data.

  fig_toy_limb.pdf   our skinning code (vpskin/skinning.py) on a toy two-bone limb: twist and bend, LBS / DQS / blend
  fig_prop1.pdf      Proposition 1 in closed form: det M vs relative angle for several weights
  fig_motion.pdf     tear rate and median drift per variant on all three datasets (small multiples)
  fig_paired.pdf     real video: drift with training-pose vs motion-prior-pose regularisation, per subject
  fig_tradeoff.pdf   synthetic: joint Chamfer vs tear rate per variant (the accuracy/robustness trade-off)

Usage: python tools/make_report_figs.py   (reads results/synthetic_gmm/all_runs.csv and results/real/ps_all_runs.csv)
"""
import csv
import json
import math
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vpskin.skinning import skin, volume_factor  # noqa: E402

OUT = os.path.join(ROOT, "report", "figs")
# validated categorical palette (light surface), fixed order; text stays in text inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # categorical slots 1-4, validated
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
VARIANTS = ["B0", "B1", "A1", "A2", "A3", "A3n", "A4", "A6", "A7"]


# ------------------------------------------------------------------ toy limb (our real skinning code)
def toy_limb(n_x=61, n_phi=28, r=0.25):
    xs = np.linspace(0.0, 2.0, n_x)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    X, P = np.meshgrid(xs, phi, indexing="ij")
    pts = np.stack([X, r * np.cos(P), r * np.sin(P)], -1).reshape(-1, 3)
    s = np.clip((pts[:, 0] - 0.6) / 0.8, 0, 1)
    w2 = s * s * (3 - 2 * s)                          # smooth weights across the joint at x = 1
    W = np.stack([1 - w2, w2], 1)
    return torch.tensor(pts, dtype=torch.float64), torch.tensor(W, dtype=torch.float64), X.shape


def bone2(axis, theta, joint=(1.0, 0.0, 0.0)):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K
    j = np.asarray(joint)
    G = np.eye(4); G[:3, :3] = R; G[:3, 3] = j - R @ j
    return torch.tensor(np.stack([np.eye(4), G]), dtype=torch.float64)


def fig_toy_limb():
    pts, W, shape = toy_limb()
    cases = [("twist 180°", bone2([1, 0, 0], math.pi), (0, 2)),      # side view x-z
             ("bend 110°", bone2([0, 1, 0], math.radians(110)), (0, 2))]
    modes = [("LBS (GauHuman)", "lbs", None), ("DQS (C1)", "dqs", None), ("blend β = ½ (C2)", "blend", 0.5)]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 2.45))
    cmap = plt.get_cmap("Blues")
    for i, (cname, G, (u, v)) in enumerate(cases):
        for j, (mname, mode, b) in enumerate(modes):
            beta = None if b is None else torch.full((pts.shape[0],), b, dtype=torch.float64)
            M, t, Mc = skin(W, G, mode, beta)
            p = (M @ pts[..., None]).squeeze(-1) + t
            vol = volume_factor(Mc).numpy()
            ax = axs[i, j]
            ax.grid(False)
            P = p.numpy().reshape(*shape, 3)
            # rest pose outline (secondary ink), then the skinned surface points coloured by |det M|
            ax.plot([0, 2], [0.25, 0.25], color=AXIS, lw=0.6, ls="--")
            ax.plot([0, 2], [-0.25, -0.25], color=AXIS, lw=0.6, ls="--")
            sc = ax.scatter(P[..., u].ravel(), P[..., v].ravel(), c=vol, cmap=cmap, vmin=0, vmax=1,
                            s=2.2, linewidths=0)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(mname, color=INK)
            if j == 0:
                ax.set_ylabel(cname, color=INK)
            ax.set_xlabel(f"min |det M| = {vol.min():.2f}", fontsize=6.5, color=INK2, labelpad=1)
    cb = fig.colorbar(sc, ax=axs, fraction=0.025, pad=0.01)
    cb.set_label("Gaussian volume kept, |det M|", color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(OUT, "fig_toy_limb.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Proposition 1
def fig_prop1():
    th = np.linspace(0, np.pi, 200)
    fig, ax = plt.subplots(figsize=(3.4, 1.45))
    for w, c in ((0.1, AQUA), (0.25, ORANGE), (0.5, BLUE)):
        d = 1 - 2 * w * (1 - w) * (1 - np.cos(th))
        ax.plot(np.degrees(th), d, color=c, lw=1.6)
        ax.text(182, d[-1], f"w = {w:g}", va="center", fontsize=7, color=INK)
    ax.axhline(1, color=AXIS, lw=0.8, ls="--")
    ax.text(5, 1.02, "DQS: 1 at every angle (Prop. 2)", fontsize=6.5, color=INK2, va="bottom")
    ax.set_xlim(0, 180); ax.set_ylim(0, 1.12); ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel("relative bone angle θ (degrees)")
    ax.set_ylabel("volume kept, det M")
    fig.savefig(os.path.join(OUT, "fig_prop1.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ results
def load(path, ds):
    return [r for r in csv.DictReader(open(path)) if r["dataset"] == ds and not r["tag"] and r["seed"] == "0"]


def mean(rows, v, col):
    x = [float(r[col]) for r in rows if r["variant"] == v and r[col] not in ("", "nan")]
    return st.mean(x) if x else float("nan")


def fig_motion(syn, psr, ps, zju):
    """fig_motion.pdf: tear rate only (report, one column). fig_motion_full.pdf: tear rate and drift (supplement)."""
    sets = [("synthetic (3D GT)", syn, BLUE), ("People-Snapshot, refined poses", psr, ORANGE),
            ("People-Snapshot, original poses", ps, AQUA), ("ZJU-MoCap", zju, YELLOW)]
    tear, drift = ("E5_tear", 100, "tear rate (%)"), ("E5_drift_median", 1, "median neighbour drift")
    x = np.arange(len(VARIANTS)); bw = 0.2
    for out, panels, size, anchor, ncol in (("fig_motion.pdf", [tear], (3.45, 1.35), (0.5, 1.34), 2),
                                            ("fig_motion_full.pdf", [tear, drift], (7.0, 1.7), (1.1, 1.22), 4)):
        fig, axs = plt.subplots(1, len(panels), figsize=size, squeeze=False)
        for ax, (col, scale, lab) in zip(axs[0], panels):
            for k, (name, rows, c) in enumerate(sets):
                vals = [mean(rows, v, col) * scale for v in VARIANTS]
                ax.bar(x + (k - 1.5) * bw, vals, bw - 0.03, color=c, label=name, linewidth=0)
            ax.set_xticks(x, VARIANTS)
            ax.set_ylabel(lab)
            ax.axvspan(2.5, 8.5, color="#f4f4f4", zorder=0, lw=0)
            ax.text(5.5, ax.get_ylim()[1] * 0.97, "with $\\mathcal{L}_{iso}$", ha="center", va="top", fontsize=6.5,
                    color=INK2)
            ax.grid(axis="x", visible=False)
        axs[0, 0].legend(loc="upper center", bbox_to_anchor=anchor, ncol=ncol, frameon=False, columnspacing=1.2,
                         handlelength=1.2)
        fig.savefig(os.path.join(OUT, out))
        if out == "fig_motion.pdf":
            os.makedirs(os.path.join(ROOT, "results", "readme"), exist_ok=True)
            fig.savefig(os.path.join(ROOT, "results", "readme", "tears.png"), dpi=250, facecolor="white")
        plt.close(fig)


def fig_paired(psr, ps, zju):
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.6), sharey=True)
    for ax, (a, b, title) in zip(axs, (("A2", "A3", "LBS + iso: A2 → A3"), ("A7", "A6", "full: A7 → A6"))):
        for rows, c, name in ((psr, ORANGE, "PS, refined poses"), (ps, AQUA, "PS, original poses"),
                              (zju, YELLOW, "ZJU-MoCap")):
            subs = sorted({r["subject"] for r in rows})
            for s in subs:
                ya = [float(r["E5_drift_median"]) for r in rows if r["variant"] == a and r["subject"] == s][0]
                yb = [float(r["E5_drift_median"]) for r in rows if r["variant"] == b and r["subject"] == s][0]
                ax.plot([0, 1], [ya, yb], color=c, lw=1.0, marker="o", ms=3,
                        label=name if s == subs[0] else None)
        ax.set_xticks([0, 1], ["training\nposes", "prior\nposes"])
        ax.set_xlim(-0.25, 1.25)
        ax.set_title(title, color=INK)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("median drift (per subject)")
    h, l = axs[0].get_legend_handles_labels()       # one entry per dataset, not one per panel
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.55, -0.1), ncol=3, frameon=False, fontsize=6.5)
    fig.savefig(os.path.join(OUT, "fig_paired.pdf"))
    plt.close(fig)


def fig_tradeoff(syn):
    fig, ax = plt.subplots(figsize=(3.4, 1.65))
    colour = {"lbs": BLUE, "dqs": ORANGE, "blend": AQUA}
    skinof = {"B0": "lbs", "B1": "lbs", "A1": "dqs", "A2": "lbs", "A3": "lbs", "A3n": "lbs", "A4": "dqs",
              "A6": "blend", "A7": "blend"}
    # direct labels: the five L_iso variants sit in a tight cluster, so they get leader lines to a label column
    lab_xy = {"B0": (1.56, 1.200), "B1": (1.36, 1.228), "A1": (1.52, 1.268), "A4": (0.36, 1.410),
              "A7": (0.55, 1.390), "A6": (0.55, 1.372), "A3n": (0.55, 1.354), "A3": (0.55, 1.336), "A2": (0.55, 1.318)}
    seen = set()
    for v in VARIANTS:
        xv, yv = mean(syn, v, "E5_tear") * 100, mean(syn, v, "E4_joint_chamfer")
        sk = skinof[v]
        lab = {"lbs": "LBS means", "dqs": "DQS", "blend": "learned blend"}[sk]
        ax.scatter(xv, yv, s=22, color=colour[sk], edgecolor="white", linewidth=1.0, zorder=3,
                   label=None if sk in seen else lab)
        seen.add(sk)
        cluster = v in ("A2", "A3", "A3n", "A6", "A7")
        ax.annotate(v, (xv, yv), xytext=lab_xy[v], fontsize=6.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=1, shrinkB=3) if cluster else None)
    ax.set_xlabel("tear rate under held-out motions (%)  ← better")
    ax.set_ylabel("joint Chamfer (cm)  ← better")
    ax.set_xlim(0.1, 1.75)
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    fig.savefig(os.path.join(OUT, "fig_tradeoff.pdf"))
    plt.close(fig)


def fig_qualitative():
    """Renders from tools/make_qualitative.py: held-out frame where B0 tears most (top), 180 deg elbow twist (bottom)."""
    src = os.path.join(ROOT, "results", "qualitative")
    info = json.load(open(os.path.join(src, "info.json")))
    cols = [("GT", "SMPL surface"), ("B0", "B0 GauHuman"), ("A3", "A3 iso@prior"), ("A6", "A6 full")]
    rows = [("worst", (255, 190, 515, 450)), ("twist", (140, 240, 540, 640))]
    fig, axs = plt.subplots(2, 4, figsize=(3.45, 1.78), gridspec_kw={"wspace": 0.03, "hspace": 0.03})
    for r, (tag, box) in enumerate(rows):
        for c, (v, name) in enumerate(cols):
            ax = axs[r, c]
            ax.imshow(plt.imread(os.path.join(src, f"{tag}_v0_{v}.png"))[box[1]:box[3], box[0]:box[2], :3])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=6, pad=2)
            if v != "GT":
                ax.text(0.97, 0.03, f"tears {100 * info[v]['tear_' + tag]:.1f}%", transform=ax.transAxes, ha="right",
                        va="bottom", fontsize=5.5, color="white")
    fig.savefig(os.path.join(OUT, "fig_qualitative.pdf"), dpi=400)
    os.makedirs(os.path.join(ROOT, "results", "readme"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "results", "readme", "avatars.png"), dpi=300, facecolor="white")
    plt.close(fig)


def appendix_tables():
    """Per-subject People-Snapshot tables for the report appendix, parsed from the generated markdown."""
    out = []
    for fn, cap, lab in (("ps_refined_poses.md", r"Anim-NeRF-refined poses (the protocol of Table~II of the main report)",
                          "tab:psr_full"),
                         ("ps_original_poses.md", "the dataset's original SMPL fits", "tab:ps_full")):
        lines = open(os.path.join(ROOT, "results", "real", fn), encoding="utf-8").read().splitlines()
        rows = [l for l in lines if l.startswith("| ") and not l.startswith(("| Method", "|---"))]
        out += [r"\begin{table*}[!t]\centering\footnotesize\setlength{\tabcolsep}{3.2pt}",
                r"\caption{People-Snapshot per subject, " + cap + r". Each cell: PSNR / SSIM / LPIPS$^\mathrm{A}$"
                r" ($\times10^3$). Seed 0, 2000 iterations.}\label{" + lab + "}",
                r"\begin{tabular}{lccccc}\toprule",
                r"Method & female-3 & female-4 & male-3 & male-4 & mean\\\midrule"]
        for l in rows:
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            name = c[0].replace(" (published)", " (pub.)")
            cells = [x.replace("/0.", "/.").replace("/", " / ") for x in c[1:6]]
            out.append(name + " & " + " & ".join(cells) + r"\\" + (r"\midrule" if "InstantAvatar" in name else ""))
        out.append(r"\bottomrule\end{tabular}\end{table*}")
    with open(os.path.join(ROOT, "report", "appendix_tables.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


ZJU_ORDER = ["B0", "B1", "A1", "A2", "A3", "A3n", "A4", "A6", "A7"]
ZJU_NAMES = {"B0": "B0 GauHuman (ours)", "B1": "B1 quat.\\ avg.", "A1": "A1 DQS", "A2": "A2 iso@train",
             "A3": "A3 iso@prior", "A3n": "A3n iso@noise", "A4": "A4 DQS+iso", "A6": "A6 full",
             "A7": "A7 full@train"}


def zju_table():
    """Main-text ZJU-MoCap table (GauHuman's split) from results/real/zju_all_runs.csv, if present."""
    path = os.path.join(ROOT, "results", "real", "zju_all_runs.csv")
    if not os.path.exists(path):
        return
    import pandas as pd
    d = pd.read_csv(path)
    d = d[d.seed == 0]
    cols = ["test_psnr", "test_ssim", "test_lpips_x1000", "np_psnr", "np_lpips_x1000", "E5_tear", "E5_drift_median"]
    g = d.groupby("variant")[cols].mean()
    n = d.groupby("variant").subject.nunique()
    out = [r"\begin{table}[!t]\centering\small\setlength{\tabcolsep}{2.6pt}",
           r"\caption{ZJU-MoCap, GauHuman's protocol (train on view 4, 100 frames, 1200 iterations; novel views: 22 "
           r"held-out cameras; novel poses: held-out frames). Mean over 6 subjects, seed 0. LPIPS$^*$ = "
           r"LPIPS-VGG$\times10^3$. Tear (\%) and median drift under 20 held-out motions.}\label{tab:zju}",
           r"\resizebox{\linewidth}{!}{\begin{tabular}{lccccccc}\toprule",
           r" & \multicolumn{3}{c}{novel view} & \multicolumn{2}{c}{novel pose} & & \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
           r" & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$^*\!\downarrow$ & PSNR$\uparrow$ & LPIPS$^*\!\downarrow$ & "
           r"Tear$\downarrow$ & Drift$\downarrow$\\\midrule",
           r"GauHuman (pub.)~\cite{gauhuman} & 31.34 & .965 & 30.51 & -- & -- & -- & --\\\midrule"]
    for v in [v for v in ZJU_ORDER if v in g.index]:
        r = g.loc[v]
        mark = "" if n[v] == 6 else f"$^{{{n[v]}}}$"
        frac = lambda x, nd: f"{x:.{nd}f}".lstrip("0")          # .965, .0352 (journal style, no leading zero)
        out.append(f"{ZJU_NAMES[v]}{mark} & {r.test_psnr:.2f} & {frac(r.test_ssim, 3)} & {r.test_lpips_x1000:.2f}"
                   f" & {r.np_psnr:.2f} & {r.np_lpips_x1000:.2f} & {100 * r.E5_tear:.2f}"
                   f" & {frac(r.E5_drift_median, 4)}" + r"\\")
    out.append(r"\bottomrule\end{tabular}}\end{table}")
    with open(os.path.join(ROOT, "report", "zju_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def zju_subject_table():
    """Supplement: ZJU-MoCap per subject (novel-view PSNR, tear rate, median drift), from the per-run CSV."""
    import pandas as pd
    d = pd.read_csv(os.path.join(ROOT, "results", "real", "zju_all_runs.csv"))
    d = d[d.seed == 0]
    subs = sorted(d.subject.unique())
    out = [r"\begin{table*}[!t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
           r"\caption{ZJU-MoCap per subject. Each cell: novel-view PSNR (dB) / tear rate (\%) / median drift "
           r"($\times10^{3}$). Seed 0, 1200 iterations.}\label{tab:zju_full}",
           r"\begin{tabular}{l" + "c" * (len(subs) + 1) + r"}\toprule",
           "Method & " + " & ".join(x.replace("my_", "") for x in subs) + r" & mean\\\midrule"]
    cell = lambda x: f"{x.test_psnr:.2f} / {100 * x.E5_tear:.2f} / {1000 * x.E5_drift_median:.1f}"
    cols = ["test_psnr", "E5_tear", "E5_drift_median"]
    for v in ZJU_ORDER:
        g = d[d.variant == v].set_index("subject")[cols]
        out.append(f"{v} & " + " & ".join(cell(g.loc[x]) for x in subs) + f" & {cell(g.mean())}" + r"\\")
    out.append(r"\bottomrule\end{tabular}\end{table*}")
    with open(os.path.join(ROOT, "report", "zju_subject_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def fig_posthoc():
    """Post-hoc trade-off: tears against joint Chamfer and off-surface share (results/synthetic_posthoc)."""
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "synthetic_posthoc", "all_runs.csv"))))
    m = lambda v, tag, c, k=1: k * st.mean(float(r[c]) for r in rows if r["variant"] == v and r["tag"] == tag)
    curve = [("A3", "", "A3"), ("A3", "-iso0.3", "0.3×"), ("A3", "-iso0.1", "0.1×"), ("B0", "", "B0")]
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw={"wspace": 0.42})
    for ax, (c, k, lab) in zip(axs, (("E4_joint_chamfer", 1, "joint Chamfer (cm)"), ("stray_stray3", 100, "off-surface (%)"))):
        x = [m(v, t, "E5_tear", 100) for v, t, _ in curve]; y = [m(v, t, c, k) for v, t, _ in curve]
        ax.plot(x, y, "-o", color=BLUE, lw=1.2, ms=4)
        for (_, _, n), a, b in zip(curve, x, y):
            ax.annotate(n, (a, b), xytext=(5, 3), textcoords="offset points", fontsize=6.5, color=INK2)
        for v, col, off in (("A3p", AQUA, (5, 1)), ("A3t", ORANGE, (-9, -10))):
            a, b = m(v, "", "E5_tear", 100), m(v, "", c, k)
            ax.plot([a], [b], "o", color=col, ms=5)
            ax.annotate(v, (a, b), xytext=off, textcoords="offset points", fontsize=6.5, color=INK2)
        ax.set_xlabel("tear rate (%)"); ax.set_ylabel(lab); ax.set_xlim(0, 1.75)
    fig.savefig(os.path.join(OUT, "fig_posthoc.pdf"))
    plt.close(fig)


def posthoc_table():
    """Post-hoc synthetic runs (3 subjects, seed 0, RTX 4050): what each part of C3 does, and at what loss strength."""
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "synthetic_posthoc", "all_runs.csv")))]
    order = [("B0", "", "B0 GauHuman"), ("A3", "", "A3 iso@prior"), ("A3v", "", "A3v = A3 + vol"),
             ("A3p", "", "A3p = A3, part-aware"), ("A6", "", "A6 full"), ("A6p", "", "A6p = A6, part-aware"),
             ("A3t", "", "A3t = A3, 20\\% tolerance"), ("A3", "-iso0.1", "A3, $0.1\\lambda_\\mathrm{iso}$"), ("A3", "-iso0.3", "A3, $0.3\\lambda_\\mathrm{iso}$")]
    cols = [("test_psnr", 1, "{:.2f}"), ("E5_tear", 100, "{:.2f}"), ("E4_joint_chamfer", 1, "{:.3f}"),
            ("stray_stray3", 100, "{:.1f}")]
    out, short = [], []
    for v, tag, name in order:
        g = [r for r in rows if r["variant"] == v and r["tag"] == tag and r["seed"] == "0" and r["stray_stray3"]]
        if len(g) != 3:
            print("posthoc_table: skipped", v + tag, len(g), "subjects"); continue
        out.append(" & ".join([name] + [f.format(st.mean(float(r[c]) for r in g) * k) for c, k, f in cols]) + "\\\\")
        if (v, tag) not in (("A6p", ""), ("A3", "-iso0.3")):       # these two only appear in the supplement
            short.append(out[-1])
    for name, lines in (("posthoc_table.tex", short), ("posthoc_table_full.tex", out)):
        with open(os.path.join(ROOT, "report", name), "w", encoding="utf-8", newline="\n") as f:
            f.write("% generated by tools/make_report_figs.py from results/synthetic_posthoc/all_runs.csv\n" + "\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    appendix_tables()
    zju_table()
    zju_subject_table()
    posthoc_table()
    syn = load(os.path.join(ROOT, "results/synthetic_gmm/all_runs.csv"), "synthetic")
    real = os.path.join(ROOT, "results/real/ps_all_runs.csv")
    psr, ps = load(real, "psr"), load(real, "ps")
    zju = load(os.path.join(ROOT, "results/real/zju_all_runs.csv"), "zju")
    assert syn and psr and ps and zju, (len(syn), len(psr), len(ps), len(zju))
    fig_toy_limb(); fig_prop1(); fig_motion(syn, psr, ps, zju); fig_paired(psr, ps, zju); fig_tradeoff(syn)
    fig_qualitative(); fig_posthoc()
    print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("fig_")))


if __name__ == "__main__":
    main()
