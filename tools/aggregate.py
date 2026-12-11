"""Collect every run under output/ into the report tables (T1-T3, seeds) and figures.

Reads metrics_test_*.json (render.py), eval_motion.json (tools/eval_motion.py) and
results/runs.csv (utils/runlog.py). Writes results/tables.md, results/tables.tex,
results/all_runs.csv and results/figures/*.png.

Usage: python tools/aggregate.py [--output output] [--results results]
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ORDER = ["B0", "B1", "A1", "A2", "A3", "A3n", "A4", "A6", "A7", "A3v", "A3p", "A6p", "A3t", "A6f", "A6t", "A6ft"]
NAMES = {"B0": "GauHuman (LBS)", "B1": "Quat. avg. [2509.11411]", "A1": "DQS (C1)", "A2": "LBS + iso@train",
         "A3": "LBS + iso@AMASS (C3)", "A3n": "LBS + iso@noise", "A4": "DQS + iso@AMASS", "A6": "Full (C1+C2+C3)",
         "A7": "Full, reg@train", "A3v": "A3 + vol (post hoc)",
         "A3p": "A3, part-aware iso (post hoc)", "A6p": "Full, part-aware iso (post hoc)",
         "A3t": "A3, iso with 20% tolerance (post hoc)", "A6f": "Full, beta fixed at 0.5 (post hoc)",
         "A6t": "Full, iso with 20% tolerance (post hoc)", "A6ft": "Full, fixed beta + tolerance (post hoc)"}
OLD_SUBJECTS, NEW_SUBJECTS = ["subj0", "subj1", "subj2"], ["subj3", "subj4", "subj5"]
TEAR_MARGIN = 0.0005    # TA3 rule: learned beta may tear at most 0.05 percentage points more (tear is a fraction)
MATCHED_TAG = "-lab"    # re-runs on the lab GPU; TA3 and job B use them in place of the original run (see matched())


def parse_exp(ds, name):
    vidtag = name.split("_")[0]
    vid = vidtag.split("-")[0]
    m = re.match(r".*_s(\d+)$", name)
    seed = int(m.group(1)) if m else 0
    subj = name[len(vidtag) + 1: name.rfind("_s")]
    return {"dataset": ds, "variant": vid, "tag": vidtag[len(vid):], "subject": subj, "seed": seed, "exp": f"{ds}/{name}"}


def collect(out_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(out_dir, "*", "*"))):
        if not os.path.isdir(d):
            continue
        ds, name = d.replace("\\", "/").split("/")[-2:]
        r = parse_exp(ds, name)
        for f in glob.glob(os.path.join(d, "metrics_test*.json")):
            j = json.load(open(f))
            key = "np" if j.get("tag") else "test"          # tagged = novel-pose split (E3)
            for k in ("psnr", "ssim", "lpips_x1000", "fps_sync", "n_gaussians"):
                r[f"{key}_{k}"] = j.get(k)
        em = os.path.join(d, "eval_motion.json")
        if os.path.exists(em):
            j = json.load(open(em))
            for k, v in j.get("E5", {}).items():
                r[f"E5_{k}"] = v
            for k, v in j.get("E4", {}).items():
                r[f"E4_{k}"] = v
            r["E6_twist180"] = j.get("E6_summary", {}).get("twist180_region_mean")
            r["E6_radius180"] = j.get("E6_summary", {}).get("twist180_radius_ratio")
            r["beta_mean"] = j.get("beta", {}).get("mean")
            reg = list(j.get("beta", {}).get("region_mean", {}).values())
            r["beta_region_spread"] = float(np.ptp(reg)) if reg else None
            r["_E6"] = j.get("E6")
        ema = os.path.join(d, "eval_motion_amass.json")   # lab_step3.sh part 4: same models, AMASS test motions
        if os.path.exists(ema):
            for k, v in json.load(open(ema)).get("E5", {}).items():
                r[f"amass_E5_{k}"] = v
        for fn, pre in (("eval_stray.json", "stray_"), ("eval_stray_amass.json", "amass_stray_")):
            es = os.path.join(d, fn)                  # tools/eval_stray.py: distance of Gaussians to the true surface
            if os.path.exists(es):
                j = json.load(open(es))
                for k in ("stray2", "stray3", "stray5", "p95_cm", "p99_cm", "mean_cm"):
                    r[f"{pre}{k}"] = j[k]
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(m, s=None, nd=2):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "–"
    return f"{m:.{nd}f}" if s is None or np.isnan(s) or s == 0 else f"{m:.{nd}f}±{s:.{nd}f}"


def table(df, cols, title, seed0=True):
    """Variant x metric table, mean over subjects (seed 0 unless seed0=False)."""
    d = df[df.seed == 0] if seed0 else df
    lines = [f"### {title}", "", "| Variant | " + " | ".join(c[0] for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    tex = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Variant & " + " & ".join(c[0] for c in cols) + r" \\", r"\midrule"]
    for v in [v for v in ORDER if v in set(d.variant)]:
        cells = []
        for _, ds, col, nd in cols:
            x = d[(d.variant == v) & (d.dataset == ds)] if ds else d[d.variant == v]
            x = x[col].dropna() if col in x else pd.Series(dtype=float)
            cells.append(fmt(x.mean(), None, nd) if len(x) else "–")
        lines.append(f"| {v} {NAMES.get(v, '')} | " + " | ".join(cells) + " |")
        tex.append(f"{v} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n", "\n".join(tex) + "\n"


def cost_table(runs):
    if runs is None or runs.empty:
        return "### T3 Cost\n\n(no runs.csv)\n", ""
    r = runs[runs.run.str.startswith("train:")].copy()
    r["exp"] = r.run.str[len("train:"):].str.replace("\\", "/")
    r["variant"] = r.exp.str.split("/").str[-1].str.split("_").str[0].str.split("-").str[0]
    g = r.groupby("variant").agg(train_s=("wall_clock_s", "mean"), gpu_h=("gpu_hours", "sum"),
                                 peak_mb=("peak_alloc_mb", "max"), runs=("run", "count"))
    lines = ["### T3 Cost (training runs)", "", "| Variant | runs | mean train time (s) | total GPU-h | peak VRAM (MB) |",
             "|---|---|---|---|---|"]
    for v in [v for v in ORDER if v in g.index]:
        x = g.loc[v]
        lines.append(f"| {v} | {int(x.runs)} | {x.train_s:.0f} | {x.gpu_h:.3f} | {x.peak_mb:.0f} |")
    tot = runs.gpu_hours.sum()
    lines.append(f"\nAll logged steps (train + render + eval): **{tot:.2f} GPU-h**, max peak VRAM "
                 f"**{runs.peak_alloc_mb.max():.0f} MB** on {', '.join(sorted(set(runs.gpu)))}.\n")
    return "\n".join(lines) + "\n", ""


def seeds_table(df):
    """Per dataset and variant: mean ± std over seeds of the subject mean, on the subjects run with every seed."""
    cols = [c for c in ("test_psnr", "E5_tear", "E5_drift", "E5_vol_dev", "E5_hole", "E4_joint_chamfer") if c in df]
    lines = ["### Seeds (mean ± std over seeds of the subject mean; subjects run with every seed)", "",
             "| Dataset | Variant | seeds | subjects | " + " | ".join(cols) + " |", "|---|---|---|---|" + "---|" * len(cols)]
    for (ds, v), d in df.groupby(["dataset", "variant"], sort=False):
        seeds = sorted(d.seed.unique())
        if len(seeds) < 2:
            continue
        per = d.groupby("subject").seed.nunique()
        subs = sorted(per[per == len(seeds)].index)
        x = d[d.subject.isin(subs)].groupby("seed")[cols].mean()
        lines.append(f"| {ds} | {v} | {len(seeds)} | {len(subs)} | " +
                     " | ".join(fmt(x[c].mean(), x[c].std(), 3) for c in cols) + " |")
    return "\n".join(lines) + "\n" if len(lines) > 3 else ""


def _val(df, ds, v, subj, col):
    x = df[(df.dataset == ds) & (df.variant == v) & (df.subject == subj) & (df.seed == 0) & (df.tag == "")]
    return float(x[col].iloc[0]) if col in x and len(x) and pd.notna(x[col].iloc[0]) else float("nan")


def _mean(df, ds, v, col, subjects=None):
    x = df[(df.dataset == ds) & (df.variant == v) & (df.seed == 0) & (df.tag == "")]
    if subjects is not None:
        x = x[x.subject.isin(subjects)]
    return float(x[col].mean()) if col in x and x[col].notna().any() else float("nan")


def learned_vs_fixed(df, learned, fixed):
    """TA3 rule (fixed 10 Dec, before the runs): learning beta counts as useful only if `learned` has a lower joint
    Chamfer than `fixed` on all 3 old subjects and on at least 2 of the 3 new ones, with a mean tear rate at most
    TEAR_MARGIN higher. Returns (markdown, verdict) with verdict in {"learned", "fixed", "incomplete"}."""
    lines = [f"| Subject | {learned} joint CD (cm) | {fixed} joint CD (cm) | difference | {learned} tear % | {fixed} tear % |",
             "|---|---|---|---|---|---|"]
    wins, missing, tl, tf = {"old": 0, "new": 0}, [], [], []
    for s in OLD_SUBJECTS + NEW_SUBJECTS:
        cl, cf = _val(df, "synthetic", learned, s, "E4_joint_chamfer"), _val(df, "synthetic", fixed, s, "E4_joint_chamfer")
        el, ef = _val(df, "synthetic", learned, s, "E5_tear"), _val(df, "synthetic", fixed, s, "E5_tear")
        if np.isnan(cl) or np.isnan(cf):
            missing.append(s)
        else:
            wins["old" if s in OLD_SUBJECTS else "new"] += int(cl < cf)
            tl.append(el); tf.append(ef)
        lines.append(f"| {s} | {fmt(cl, nd=3)} | {fmt(cf, nd=3)} | {fmt(cl - cf, nd=3)} | {fmt(100 * el, nd=3)} | {fmt(100 * ef, nd=3)} |")
    if missing:
        verdict = "incomplete"
        why = f"missing runs on {', '.join(missing)}"
    else:
        dt = float(np.mean(tl) - np.mean(tf))
        ok = wins["old"] == 3 and wins["new"] >= 2 and dt <= TEAR_MARGIN
        verdict = "learned" if ok else "fixed"
        why = (f"{learned} lower joint CD on {wins['old']}/3 old and {wins['new']}/3 new subjects; mean tear "
               f"{'+' if dt >= 0 else ''}{100 * dt:.3f} points (limit +{100 * TEAR_MARGIN:.2f})")
    text = {"learned": "learning beta helps", "fixed": "learning beta is not needed: the fixed blend is the method",
            "incomplete": "not decided yet"}[verdict]
    return "\n".join(lines) + f"\n\n**Rule:** {why}. **Verdict: {text}.**\n", verdict


def beta_check(df, fixed="A6f"):
    """The fixed variants must report beta = 0.500 everywhere (eval_motion.json, beta.mean and region_mean)."""
    d = df[df.variant.isin([fixed, fixed + "t"]) & df.beta_mean.notna()] if "beta_mean" in df else df.iloc[:0]
    if d.empty:
        return ""
    bad = d[((d.beta_mean - 0.5).abs() > 1e-3) | (d.beta_region_spread.fillna(0) > 1e-3)]
    if bad.empty:
        return f"Fixed-beta check: beta = 0.500 in every region for all {len(d)} fixed-beta runs.\n"
    return "**WARNING: beta moved in fixed-beta runs:** " + ", ".join(bad.exp) + "\n"


def real_rows(df, variants, ds="psr"):
    cols = [("PSNR", "test_psnr", 2, 1), ("tear %", "E5_tear", 3, 100), ("drift med", "E5_drift_median", 4, 1),
            ("V 180", "E6_twist180", 3, 1), ("r 180", "E6_radius180", 3, 1), ("beta mean", "beta_mean", 3, 1)]
    lines = ["| Variant | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for v in variants:
        if not ((df.dataset == ds) & (df.variant == v)).any():
            continue
        lines.append(f"| {v} | " + " | ".join(fmt(k * _mean(df, ds, v, c), nd=nd) for _, c, nd, k in cols) + " |")
    return "\n".join(lines) + "\n" if len(lines) > 2 else ""


def matched(df):
    """Runs tagged MATCHED_TAG are re-runs on the GPU that trained the post-hoc variants; they replace the original
    untagged run of the same experiment, so every TA3 / job B pair is trained on the same hardware."""
    lab = df[df.tag == MATCHED_TAG]
    if lab.empty:
        return df, False
    key = ["dataset", "variant", "subject", "seed"]
    gone = df[df.tag == ""].merge(lab[key], on=key, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    orig = df[df.tag == ""][~gone]
    return pd.concat([orig, lab.assign(tag="")], ignore_index=True), True


def ta3_section(df):
    """TA question 3: does learning beta help, or is a fixed blend (beta = 0.5) as good?"""
    syn = df[~df.subject.str.startswith("cape")]
    if not ((syn.variant == "A6f") | (syn.variant == "A6ft")).any():
        return "", "incomplete"
    out = []
    syn, is_matched = matched(syn)
    if is_matched:
        md0, v0 = learned_vs_fixed(df[~df.subject.str.startswith("cape")], "A6", "A6f")
        out += ["### TA3 as first run: original A6 (RTX 4060 Ti) vs A6f (lab GPU), not on matched hardware", "", md0]
    md, verdict = learned_vs_fixed(syn, "A6", "A6f")
    out += ["### TA3: learned beta (A6) vs beta fixed at 0.5 (A6f), synthetic, seed 0"
            + (", same GPU (decides)" if is_matched else ""), "", md]
    if (syn.variant == "A6ft").any():
        md_t, _ = learned_vs_fixed(syn, "A6t", "A6ft")
        out += ["### TA3 with the 20% tolerance: A6t vs A6ft (secondary)", "", md_t]
    out.append(beta_check(syn))
    rr = real_rows(matched(df)[0], ["B0", "A6", "A6f", "A6t", "A6ft"])
    if rr:
        out += ["### TA3 on real video (People-Snapshot, refined poses, mean of 4 subjects, seed 0"
                f"{'; A6 re-run on the lab GPU' if is_matched else ''})", "", rr]
    return "\n".join(out) + "\n", verdict


def tolerance_section(df, beta_verdict):
    """Job B rule: tolerance on if joint CD and off-surface share are lower than without it on all 3 old subjects and
    the mean tear rate is below half of B0's; then the same comparison on the 3 new subjects (confirmed or not)."""
    if beta_verdict == "incomplete":
        return "", None
    base, tol = ("A6", "A6t") if beta_verdict == "learned" else ("A6f", "A6ft")
    syn = matched(df[~df.subject.str.startswith("cape")])[0]
    res = {}
    for group, subs in (("old", OLD_SUBJECTS), ("new", NEW_SUBJECTS)):
        n_ok, n = 0, 0
        for s in subs:
            c0, c1 = _val(syn, "synthetic", base, s, "E4_joint_chamfer"), _val(syn, "synthetic", tol, s, "E4_joint_chamfer")
            o0, o1 = _val(syn, "synthetic", base, s, "stray_stray3"), _val(syn, "synthetic", tol, s, "stray_stray3")
            if np.isnan([c0, c1, o0, o1]).any():
                continue
            n += 1
            n_ok += int(c1 < c0 and o1 < o0)
        tear_tol, tear_b0 = _mean(syn, "synthetic", tol, "E5_tear", subs), _mean(syn, "synthetic", "B0", "E5_tear", subs)
        res[group] = (n_ok, n, tear_tol, tear_b0)
    n_ok, n, tt, tb = res["old"]
    if n < 3 or np.isnan([tt, tb]).any():
        return f"### Job B: tolerance ({tol} vs {base})\n\nNot decided yet: runs missing on the old subjects.\n", None
    on = n_ok == 3 and tt < 0.5 * tb
    final = tol if on else base
    m_ok, m, mt, mb = res["new"]
    conf = "not run" if m < 3 else ("confirmed" if (m_ok == 3 and mt < 0.5 * mb) else "not confirmed")
    md = (f"### Job B: tolerance ({tol} vs {base})\n\n"
          f"Old subjects: {tol} lower in joint CD and off-surface share on {n_ok}/3, mean tear {100 * tt:.3f}% "
          f"vs half of B0 {50 * tb:.3f}%. Tolerance **{'on' if on else 'off'}**.\n"
          f"New subjects: {m_ok}/{m} lower, mean tear {100 * mt:.3f}% vs half of B0 {50 * mb:.3f}%.\n\n"
          f"**Final method: {final}** (chosen on three subjects, {conf} on three new ones).\n")
    return md, final


def cape_section(df):
    """TA question 1: one subject with clothed (non-SMPL) ground truth; kept out of every average."""
    d = df[df.subject.str.startswith("cape") & (df.seed == 0) & (df.tag == "")]
    if d.empty:
        return ""
    cols = [("joint CD (cm)", "E4_joint_chamfer", 3, 1), ("overall CD (cm)", "E4_all_chamfer", 3, 1),
            ("PSNR", "test_psnr", 2, 1), ("tear %", "E5_tear", 3, 100), ("V 180", "E6_twist180", 3, 1)]
    out = []
    for subj in sorted(set(d.subject)):
        x = d[d.subject == subj]
        out += [f"### TA1: CAPE subject {subj} (clothed ground truth, not SMPL; not in any average)", "",
                "| Variant | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for v in [v for v in ORDER if v in set(x.variant)]:
            out.append(f"| {v} {NAMES.get(v, '')} | " + " | ".join(
                fmt(k * _val(x, "synthetic", v, subj, c), nd=nd) for _, c, nd, k in cols) + " |")
        out += ["", "| Comparison (on this subject) | joint CD diff (cm) | overall CD diff (cm) | tear diff (points) |",
                "|---|---|---|---|"]
        for a_, b_, what in (("A1", "B0", "DQS vs LBS, no losses"), ("A4", "A3", "DQS vs LBS, with L_iso"),
                             ("A6", "A3v", "blend vs LBS, same losses"), ("A6", "A4", "blend vs pure DQS"),
                             ("A6f", "A6", "fixed vs learned beta")):
            g = lambda v, c: _val(x, "synthetic", v, subj, c)  # noqa: E731
            if np.isnan(g(a_, "E4_joint_chamfer")) or np.isnan(g(b_, "E4_joint_chamfer")):
                continue
            out.append(f"| {a_} − {b_} ({what}) | {g(a_, 'E4_joint_chamfer') - g(b_, 'E4_joint_chamfer'):+.3f} | "
                       f"{g(a_, 'E4_all_chamfer') - g(b_, 'E4_all_chamfer'):+.3f} | "
                       f"{100 * (g(a_, 'E5_tear') - g(b_, 'E5_tear')):+.3f} |")
        out.append("\nNegative = the first method is closer to the clothed surface. One subject is not proof.\n")
    return "\n".join(out) + "\n"


def amass_section(df, final=None):
    """Job C: the trained models re-tested on AMASS (ACCAD, BMLmovi) motions, no retraining."""
    if "amass_E5_tear" not in df:
        return ""
    variants = [v for v in ["B0", "A2", "A3", "A6", final] if v]
    variants = list(dict.fromkeys(variants))
    out = ["### AMASS test motions (ACCAD + BMLmovi, 20 sequences, no retraining; seed 0; synthetic: subj0-2, "
           "where every variant was trained)", "",
           "| Dataset | Variant | tear % | B0 / variant | drift med | abs(1−V) | hole | tear % on sampled motions |",
           "|---|---|---|---|---|---|---|---|"]
    syn = df[~df.subject.str.startswith("cape") & ((df.dataset != "synthetic") | df.subject.isin(OLD_SUBJECTS))]
    for ds in ("synthetic", "psr", "ps"):
        b0 = _mean(syn, ds, "B0", "amass_E5_tear")
        for v in variants:
            t = _mean(syn, ds, v, "amass_E5_tear")
            if np.isnan(t):
                continue
            out.append(f"| {ds} | {v} | {100 * t:.3f} | {fmt(b0 / t if t > 0 else float('nan'), nd=1)} | "
                       f"{fmt(_mean(syn, ds, v, 'amass_E5_drift_median'), nd=4)} | {fmt(_mean(syn, ds, v, 'amass_E5_vol_dev'), nd=4)} | "
                       f"{fmt(_mean(syn, ds, v, 'amass_E5_hole'), nd=4)} | {fmt(100 * _mean(syn, ds, v, 'E5_tear'), nd=3)} |")
    return "\n".join(out) + "\n" if len(out) > 4 else ""


def plots(df, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[(df.seed == 0) & df["_E6"].notna()] if "_E6" in df else df.iloc[:0]
    if d.empty:
        return []
    os.makedirs(fig_dir, exist_ok=True)
    made = []
    for key in ("l_elbow_twist", "l_elbow_bend", "l_knee_twist", "l_shoulder_twist"):
        fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=150)
        theory = None
        for v in [v for v in ORDER if v in set(d.variant)]:
            curves = [r[key] for r in d[d.variant == v]["_E6"] if r and key in r]
            if not curves:
                continue
            th = [p["theta"] for p in curves[0]]
            y = np.nanmean([[p["region_mean"] for p in c] for c in curves], 0)
            ax.plot(th, y, marker="o", ms=2.5, lw=1.4, label=v)
            theory = (th, [p["theory_w05"] for p in curves[0]])
        if theory and key.endswith("twist"):
            ax.plot(*theory, "k--", lw=1, label="Prop. 1 (w=½)")
        ax.set_xlabel(f"{key.replace('_', ' ')} angle (deg)")
        ax.set_ylabel("mean |det M| in joint region")
        ax.set_ylim(-0.02, 1.15)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        p = os.path.join(fig_dir, f"{key}.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="output")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles
    except Exception:
        pass
    df = collect(a.output)
    os.makedirs(a.results, exist_ok=True)
    if df.empty:
        print("no runs found under", a.output)
        return
    df.drop(columns=[c for c in df if c.startswith("_")]).to_csv(os.path.join(a.results, "all_runs.csv"), index=False)
    runs_p = os.path.join(a.results, "runs.csv")
    runs = pd.read_csv(runs_p) if os.path.exists(runs_p) else None
    # the CAPE subject (clothed, non-SMPL truth) gets its own table and never enters the averages; the synthetic means
    # use the three subjects every variant was trained on (subj3-5 only have the TA3 variants and get their own table)
    main_df = df[(df.tag == "") & ~df.subject.str.startswith("cape")
                 & ((df.dataset != "synthetic") | df.subject.isin(OLD_SUBJECTS))]

    t1 = [("ZJU-NV PSNR↑", "zju", "test_psnr", 2), ("SSIM↑", "zju", "test_ssim", 4), ("LPIPS*↓", "zju", "test_lpips_x1000", 2),
          ("ZJU-NP PSNR↑", "zju", "np_psnr", 2), ("LPIPS*↓", "zju", "np_lpips_x1000", 2),
          ("PS-NP PSNR↑", "ps", "test_psnr", 2), ("LPIPS*↓", "ps", "test_lpips_x1000", 2),
          ("PS-ref PSNR↑", "psr", "test_psnr", 2), ("SSIM↑", "psr", "test_ssim", 4), ("LPIPS*↓", "psr", "test_lpips_x1000", 2),
          ("Syn PSNR↑", "synthetic", "test_psnr", 2), ("LPIPS*↓", "synthetic", "test_lpips_x1000", 2)]
    t2 = [("Tear↓", None, "E5_tear", 4), ("Drift med↓", None, "E5_drift_median", 4),
          ("|1−V|↓", None, "E5_vol_dev", 4), ("Hole↓", None, "E5_hole", 4),
          ("Twist180 V↑", None, "E6_twist180", 3), ("Twist180 r↑", None, "E6_radius180", 3),
          ("Syn CD↓ cm", "synthetic", "E4_all_chamfer", 3),
          ("Syn CD joints↓ cm", "synthetic", "E4_joint_chamfer", 3),
          (">3cm off surface↓", "synthetic", "stray_stray3", 4)]
    md1, tex1 = table(main_df, t1, "T1 Image metrics (mean over subjects, seed 0)")
    md2, tex2 = table(main_df, t2, "T2 Animation & geometry (E4–E6, mean over subjects/datasets, seed 0)")
    md3, _ = cost_table(runs)
    md4 = seeds_table(main_df)
    md_ta3, beta_verdict = ta3_section(df)
    md_tol, final = tolerance_section(df, beta_verdict)
    md_cape = cape_section(df)
    md_amass = amass_section(df, final)
    figs = plots(main_df, os.path.join(a.results, "figures"))
    with open(os.path.join(a.results, "tables.md"), "w", encoding="utf-8") as f:
        f.write("# Results (auto-generated by tools/aggregate.py)\n\n" + md1 + "\n" + md2 + "\n" + md3 + "\n" + md4)
        for md in (md_ta3, md_tol, md_cape, md_amass):
            if md:
                f.write("\n" + md)
        f.write("\nFigures: " + ", ".join(os.path.basename(p) for p in figs) + "\n")
    json.dump({"beta": beta_verdict, "final_method": final}, open(os.path.join(a.results, "decisions.json"), "w"), indent=1)
    with open(os.path.join(a.results, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("% T1\n" + tex1 + "\n% T2\n" + tex2)
    print(open(os.path.join(a.results, "tables.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
