"""TA question 2 figures from the renders of tools/make_qualitative.py (no GPU needed).

Every method gets two tiles from the same camera: the rendered avatar with its torn Gaussians (a k-NN neighbour
stretched by more than 50%) painted red, and the Gaussians coloured by the volume they keep, |det M| (red = lost).
All tiles of a row share one crop: the union of the non-empty pixels of every tile in that row.
The real subject is chosen by rule: the one whose baseline tears most in its worst held-out frame.

    python tools/make_ta2_figs.py                 # final method from results/decisions.json (tools/aggregate.py)
    python tools/make_ta2_figs.py --final A6f
Writes report/figs/fig_ta2_main.pdf (report: truth, B0, final method), fig_ta2.pdf (with DQS), fig_ta2_<joint>.pdf,
fig_ta2_real.pdf and fig_ta2_zoom.pdf (supplement), and results/readme/ta2.png.
"""
import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "qualitative_ta2")
LABEL = {"true surface": "truth", "B0": "B0 (LBS)", "A4": "A4 (DQS)", "A6": "A6 (learned β)", "A6f": "A6f (β = 0.5)",
         "A6t": "A6t (learned β)", "A6ft": "A6ft (β = 0.5)"}


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def with_tears(rgb, tear):
    """Paint the torn Gaussians (red in the tear map) onto the rendered avatar."""
    red = tear[..., 0] - np.maximum(tear[..., 1], tear[..., 2]) > 0.2     # semi-transparent red still counts
    out = rgb.copy()
    out[red] = [0.95, 0.05, 0.05]
    return out


def crop_box(images, pad=0.06, aspect=1.0, thresh=0.04):
    """One box (y0, y1, x0, x1) holding the non-empty pixels of all images, padded, at a fixed aspect ratio."""
    m = np.zeros(images[0].shape[:2], bool)
    for im in images:
        m |= im.max(2) > thresh
    if not m.any():
        return 0, m.shape[0], 0, m.shape[1]
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = (y1 - y0) * (1 + 2 * pad), (x1 - x0) * (1 + 2 * pad)
    h, w = max(h, w / aspect), max(w, h * aspect)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    H, W = m.shape
    h, w = min(h, H), min(w, W)
    y0 = int(np.clip(cy - h / 2, 0, H - h)); x0 = int(np.clip(cx - w / 2, 0, W - w))
    return y0, y0 + int(h), x0, x0 + int(w)


def pick_view(folder, base="B0"):
    """Rule for the held-out frame: of the 8 full-body views, the one where the baseline's tear map is most red."""
    best = (-1, 0)
    for k in range(8):
        p = os.path.join(folder, f"worst_v{k}_{base}_tear.png")
        if os.path.exists(p):
            t = load(p)
            best = max(best, (int((t[..., 0] - np.maximum(t[..., 1], t[..., 2]) > 0.2).sum()), k))
    return best[1]


def held_out(folder, info, methods):
    k = pick_view(folder)
    return k, row_tiles(folder, f"worst_v{k}", methods, info["worst_views"][str(k)])


def row_tiles(folder, prefix, methods, info_view):
    """[(title, image, note)] for one row: GT (if any), then per method the render with tears and the volume map."""
    tiles = []
    gt = os.path.join(folder, f"{prefix}_GT.png")
    tiles.append(("true surface", load(gt) if os.path.exists(gt) else None, ""))
    for m in methods:
        rgb, tear, vol = (os.path.join(folder, f"{prefix}_{m}_{k}.png") for k in ("rgb", "tear", "vol"))
        if not os.path.exists(rgb):
            tiles += [(m, None, ""), (m, None, "")]
            continue
        n = info_view.get(m, {})
        v = n.get("det_region_mean", n.get("det_mean"))
        tiles.append((f"{m}", with_tears(load(rgb), load(tear)), f"tears {100 * n.get('tear', float('nan')):.1f}%"))
        tiles.append(("volume", load(vol), f"V {v:.2f}" if v is not None else ""))
    return tiles


def draw(rows, path_pdf, path_png=None, tile_in=0.62, labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    n_c = max(len(t) for _, t in rows)
    fig, axs = plt.subplots(len(rows), n_c, figsize=(tile_in * n_c + 0.35, tile_in * len(rows) + 0.15), squeeze=False,
                            gridspec_kw={"wspace": 0.02, "hspace": 0.04})
    for r, (name, tiles) in enumerate(rows):
        box = crop_box([im for _, im, _ in tiles if im is not None])
        for c in range(n_c):
            ax = axs[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c >= len(tiles):
                continue
            title, im, note = tiles[c]
            if im is not None:
                ax.imshow(im[box[0]:box[1], box[2]:box[3]])
            else:
                ax.set_facecolor("black")
                if c == 0:
                    ax.text(0.5, 0.5, "no ground\ntruth", transform=ax.transAxes, ha="center", va="center",
                            fontsize=4.5, color="0.6")
            if r == 0:
                ax.set_title((labels or {}).get(title, title), fontsize=5, pad=2)
            if note:
                ax.text(0.97, 0.03, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=4.5, color="white")
            if c == 0:
                ax.set_ylabel(name, fontsize=5, labelpad=2)
    right = axs[0, -1].get_position().x1
    cax = fig.add_axes([right + 0.012, 0.3, 0.01, 0.4])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), colormaps["RdYlGn"]), cax=cax, orientation="vertical")
    cb.set_label("volume kept |det M|", fontsize=4.5, labelpad=1)
    cb.ax.tick_params(labelsize=4, length=1.5, pad=1)
    os.makedirs(os.path.dirname(path_pdf), exist_ok=True)
    fig.savefig(path_pdf, dpi=400, bbox_inches="tight", pad_inches=0.01)
    if path_png:
        os.makedirs(os.path.dirname(path_png), exist_ok=True)
        fig.savefig(path_png, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--final", default="", help="final method (default: results/decisions.json, else A6)")
    ap.add_argument("--synthetic", default="subj0")
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "figs"))
    ap.add_argument("--readme", default=os.path.join(ROOT, "results", "readme", "ta2.png"))
    ap.add_argument("--decisions", default=os.path.join(ROOT, "results", "decisions.json"))
    a = ap.parse_args()
    final = a.final
    if not final and os.path.exists(a.decisions):
        final = json.load(open(a.decisions)).get("final_method") or ""
    final = final or "A6"
    methods = list(dict.fromkeys(["B0", "A4", final]))
    syn = os.path.join(a.src, a.synthetic)
    info = json.load(open(os.path.join(syn, "info.json")))

    real = []           # rule: the real subject whose baseline tears most in its worst held-out frame
    for d in sorted(os.listdir(a.src)):
        p = os.path.join(a.src, d, "info.json")
        if d.startswith("psr_") and os.path.exists(p):
            real.append((json.load(open(p))["worst_frame"]["B0_tear"], d))
    twist = {jn: (f"{jn[2:]} twist\n180°", row_tiles(syn, f"{jn}_t180", methods, info["twist"][f"{jn}_180"]))
             for jn in ("l_elbow", "l_knee") if f"{jn}_180" in info["twist"]}
    k_syn, syn_row = held_out(syn, info, methods)
    held = [("held-out\nsynthetic", syn_row)]
    chosen, k_real = None, None
    if real:
        chosen = max(real)[1]
        ri = json.load(open(os.path.join(a.src, chosen, "info.json")))
        k_real, real_row = held_out(os.path.join(a.src, chosen), ri, methods)
        held.append((f"held-out real\n{chosen[4:].replace('-casual', '')}", real_row))
    draw(list(twist.values()) + held, os.path.join(a.out, "fig_ta2.pdf"), a.readme, labels=LABEL)
    # report version: truth, B0 and the final method only (tiles are truth, then two per method in `methods` order)
    main = [(n, t[:3] + t[-2:]) for n, t in ([twist["l_elbow"]] if "l_elbow" in twist else []) + held]
    draw(main, os.path.join(a.out, "fig_ta2_main.pdf"), os.path.join(a.out, "fig_ta2_main.png"), tile_in=0.62, labels=LABEL)

    for jn in ("l_elbow", "l_shoulder", "l_knee"):          # supplement: every angle, plus the other variants
        sup = [(f"{th}°", row_tiles(syn, f"{jn}_t{th}", methods + [m for m in ("A6", "A6f") if m not in methods],
                                    info["twist"][f"{jn}_{th}"]))
               for th in (90, 135, 180) if f"{jn}_{th}" in info["twist"]]
        if sup:
            draw(sup, os.path.join(a.out, f"fig_ta2_{jn}.pdf"), labels=LABEL)
    real_rows = []
    for _, d in sorted(real):
        ri = json.load(open(os.path.join(a.src, d, "info.json")))
        real_rows.append((d[4:].replace("-casual", ""), held_out(os.path.join(a.src, d), ri, methods)[1]))
    if real_rows:
        draw(real_rows, os.path.join(a.out, "fig_ta2_real.pdf"), labels=LABEL)
    zoom = [("synthetic", row_tiles(syn, "worst_zoom", methods, info["worst_zoom"]))]
    if chosen:
        zoom.append((chosen[4:].replace("-casual", ""), row_tiles(os.path.join(a.src, chosen), "worst_zoom", methods, ri["worst_zoom"])))
    draw(zoom, os.path.join(a.out, "fig_ta2_zoom.pdf"), labels=LABEL)
    summary = {"final": final, "methods": methods, "real_subject": chosen, "view_synthetic": k_syn, "view_real": k_real,
               "real_rule": "largest B0 tear rate in its worst held-out frame",
               "view_rule": "of 8 full-body views, the one with the most red pixels in B0's tear map",
               "worst_frame_synthetic": info["worst_frame"]}
    json.dump(summary, open(os.path.join(a.src, "figure_choice.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
