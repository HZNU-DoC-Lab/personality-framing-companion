"""Draw manuscript panels from the five plotting tables with editable or original schematics."""

import argparse
from decimal import Decimal
from pathlib import Path

from ipm.assets import asset

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    FancyArrow,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

ROOT = Path(__file__).resolve().parents[2]

TABLES = ("behavior", "readout", "interventions", "norms", "prediction")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=list(DRAW),
        default=list(DRAW),
        help="Figure IDs to export, e.g. 1 3 S2.",
    )
    parser.add_argument(
        "--formats", nargs="+", choices=["pdf", "svg", "png"], default=["pdf", "svg", "png"]
    )
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution. Default 600 dpi.")
    parser.add_argument(
        "--artwork",
        action="store_true",
        help="Use the supplied PNG diagrams in figures/artwork instead of drawing them in Python.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory. Defaults to build/editable or build/paper.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Directory of five CSV files, in the supplied row order. Default uses data/panels.",
    )
    options = parser.parse_args()
    if options.dpi < 1:
        parser.error("DPI must be positive.")
    if (
        options.artwork
        and any(k.isdigit() for k in options.figures)
        and not (ROOT / "figures" / "artwork").is_dir()
    ):
        parser.error("The --artwork option requires figures/artwork.")
    return options


SAND, CLAY, OLIVE, TEAL, RUST, INK = [
    "#" + x for x in "d3c9bd cc9b88 918149 4e7b77 a14228 2a3238".split()
]
BLACK = "#000000"
mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=[TEAL, RUST, OLIVE, CLAY, SAND, INK])
mpl.rcParams["lines.color"] = TEAL
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.9,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": INK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.55,
        "lines.solid_capstyle": "round",
        "axes.unicode_minus": True,
    }
)
tasks = ["Change detection", "Emotion matching", "Conflict", "Cue following", "Anticipation"]
models = ["4B", "0.8B", "2B Base", "OLMo"]
names = ["Qwen3.5 4B", "Qwen3.5 0.8B", "Qwen3.5 2B Base", "OLMo 2 1B Instruct"]


X = [0.012, 0.516]


def begin(h):
    # All figure canvases are 7.15 inches wide. Vertical positions are inches from the top.
    global f, H
    H = h
    f = plt.figure(figsize=(7.15, H), facecolor="white")


def txt(x, y, s, sz=8, c=BLACK, bold=False, ha="left", **kw):
    return f.text(
        x,
        1 - y / H,
        s,
        fontsize=sz,
        va="center",
        ha=ha,
        color=c,
        fontweight="bold" if bold else "normal",
        **kw,
    )


def title(x, y, L, s):
    txt(x, y, L, 11.5, BLACK, True)
    txt(x + 0.035, y, s, 8.9, BLACK, True)


def ax(x, y, w, h):
    z = f.add_axes([x, 1 - (y + h) / H, w, h / H])
    z.tick_params(length=2, pad=3, width=0.55)
    return z


# Editable diagrams, drawn in a 1,000-unit coordinate system with y increasing down.
# Each diagram preserves the aspect ratio of the supplied panel.
def schematic(code, x, y, w):
    if args.artwork:
        image = plt.imread(asset(f"figures/artwork/{code}.png"))
        h = 7.15 * w * image.shape[0] / image.shape[1]
        z = ax(x, y, w, h)
        z.set_axis_off()
        z.imshow(image, interpolation="none", aspect="equal")
        return
    height = {"1A": 560, "2A": 1237, "3A": 906, "4A": 465}[code] * 1000 / 2441
    z = ax(x, y, w, 7.15 * w * height / 1000)
    z.set(xlim=(0, 1000), ylim=(height, 0))
    z.set_axis_off()

    def text(x, y, s, fs=7.35, weight="normal", ha="center"):
        z.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=fs,
            fontweight=weight,
            color=BLACK,
            linespacing=1.06,
            clip_on=False,
            zorder=8,
        )

    def line(pts, c=INK, lw=0.7, ls="-"):
        z.plot(*zip(*pts), lw=lw, color=c, linestyle=ls, zorder=2)

    def box(x, y, w, h, edge=INK, fill="white", rnd=0, lw=0.7):
        z.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={rnd}",
                facecolor=fill,
                edgecolor=edge,
                lw=lw,
                zorder=3,
            )
        )

    def arrow(x, y, X, Y, c=INK, lw=0.85, head=5.5, curve=0):
        z.add_patch(
            FancyArrowPatch(
                (x, y),
                (X, Y),
                connectionstyle=f"arc3,rad={curve}",
                arrowstyle="-|>",
                mutation_scale=head,
                color=c,
                lw=lw,
                shrinkA=0,
                shrinkB=0,
                capstyle="butt",
                joinstyle="miter",
                zorder=4,
            )
        )

    def disk(x, y, r, edge, fill):
        z.add_patch(Circle((x, y), r, edgecolor=edge, facecolor=fill, lw=0.7, zorder=5))

    def poly(pts, edge, fill="white", lw=0.7):
        z.add_patch(Polygon(pts, closed=True, edgecolor=edge, facecolor=fill, lw=lw, zorder=3))

    if code == "1A":
        text(50, 101, "Same\nitem", 6.75)
        line([(105, 31), (95, 31), (95, 170), (105, 170)])
        for yc, word, col in [(61, "High trait", TEAL), (140, "Low trait", RUST)]:
            line([(320, yc), (474, yc)])
            box(118, yc - 30, 205, 60, rnd=9)
            box(118, yc - 30, 15, 60, fill=col, rnd=5)
            text(225, yc, word, 7.15)
        text(414, 100, "Swap\nlabels", 6.45)
        for side, d in [(475, 24), (675, -24)]:
            line([(side + d, 31), (side, 31), (side, 170), (side + d, 170)])
        for row, yc in enumerate([61, 140]):
            for j, xc in enumerate([545, 637]):
                text(xc - 32, yc, "AB"[j], 7.4)
                if j == row:
                    disk(xc, yc, 12, RUST, RUST)
                else:
                    box(xc - 12, yc - 12, 24, 24, edge=OLIVE, rnd=2)
        arrow(675, 100, 744, 100, head=5)
        box(752, 31, 226, 139, rnd=10)
        text(865, 63, "Keyed margin", 6.4, "bold")
        text(865, 106, "correct − other", 6.25)
        text(865, 145, "High − low", 6.35)
        disk(607, 202, 12, RUST, RUST)
        text(652, 201, "Key", 6.6)
    elif code == "2A":
        text(157, 92, "Layer state\nh", 7.1)
        for k in range(5):
            box(139, 138 + k * 34, 36, 34, fill="#F4F5F5")
        line([(175, 223), (246, 223)])
        line([(246, 223), (246, 153), (250, 140), (261, 129), (277, 125), (295, 125)], TEAL)
        arrow(285, 125, 309, 125, TEAL)
        box(316, 93, 125, 65, edge=TEAL, fill="#EEE7DF")
        text(378, 125, "J-lens", 7.0)
        arrow(441, 125, 496, 125, TEAL)
        arrow(246, 223, 496, 223, OLIVE)
        for yc, col, word, fill in [
            (125, TEAL, "Anchor\nscore", "#EEF4F3"),
            (223, OLIVE, "Direct\nscore", "#F6F4EE"),
        ]:
            poly([(503, yc - 40), (585, yc - 20), (585, yc + 20), (503, yc + 40)], col, fill)
            text(544, yc, "Head", 6.6)
            arrow(585, yc, 636, yc, col)
            text(715, yc, word, 7.15)
        line([(246, 223), (246, 287), (249, 299), (260, 311), (281, 320), (490, 320)], RUST)
        arrow(485, 320, 513, 320, RUST)
        disk(246, 223, 3, INK, INK)
        disk(544, 320, 28, RUST, "#F7EBE7")
        text(544, 319, "μ", 8.0)
        arrow(574, 320, 636, 320, RUST)
        text(715, 320, "State\nmean", 7.15)
        line([(797, 94), (810, 94), (810, 254), (797, 254)])
        text(900, 174, "High − low", 6.6)
        line([(32, 412), (963, 412)], SAND)
        poly([(241, 455), (258, 438), (275, 455), (258, 472)], RUST)
        text(319, 455, "Neutral items test selectivity", 7.35, ha="left")
    elif code == "3A":
        for xc, label in [(160, "Decomposition"), (494, "Normalization"), (858, "Editing")]:
            text(xc, 24, label, 8.25, "bold")
        for xc in (348, 646):
            line([(xc, 52), (xc, 296)], INK, 0.4, (0, (3, 4)))
            arrow(xc - 21, 178, xc + 24, 178, INK, 1.7, 9)
        line([(22, 265), (295, 265)], TEAL, 1)
        line([(196, 265), (196, 136)], INK, 0.8, "--")
        line([(184, 264), (184, 245), (205, 245)], INK)
        arrow(43, 265, 201, 123, INK, 1.9, 9)
        arrow(43, 265, 204, 265, TEAL, 1.9, 9)
        arrow(206, 265, 206, 123, RUST, 1.9, 9)
        text(108, 171, "v", 11, "bold")
        text(275, 133, "Orthogonal", 7.9)
        text(103, 298, "Aligned", 8.0)
        text(172, 344, "Readout span", 8.0)
        text(496, 83, "Match requested lengths", 8)
        text(425, 171, "Aligned", 8)
        text(568, 215, "Orthogonal", 7.65)

        def thick(x, y, u, v, c):
            z.add_patch(
                FancyArrow(
                    x,
                    y,
                    u,
                    v,
                    width=9,
                    head_width=23,
                    head_length=23,
                    color=c,
                    linewidth=0,
                    length_includes_head=True,
                    zorder=4,
                )
            )

        thick(380, 211, 98, 0, TEAL)
        thick(507, 242, 0, -91, RUST)
        text(496, 303, "Each scaled to ‖v‖", 8)
        for yy, label, equation in [
            (142, "Removal", r"$h_{\mathrm{high}}-d\times\mathrm{edit}$"),
            (215, "Transfer", r"$h_{\mathrm{neutral}}+d\times\mathrm{edit}$"),
        ]:
            box(678, yy - 16, 107, 32, edge="none", fill=SAND, rnd=3)
            text(731.5, yy, label, 9.0, "bold")
            arrow(791, yy, 826, yy, INK, 1.6, 8)
            text(901, yy, equation, 8.5)
        line([(689, 265), (957, 265)])
        for dose in [-2, -1, -0.5, 0, 0.5, 1, 2]:
            xx = 823 + 67 * dose
            line([(xx, 265), (xx, 273)])
            text(xx, 288, f"{dose:g}".replace("-", "−"), 7.3)
    elif code == "4A":
        for k in range(3):
            x0, y0 = 13 + 8 * k, 80 - 11 * k
            poly(
                [(x0, y0), (x0 + 61, y0 - 23), (x0 + 92, y0), (x0 + 31, y0 + 23)],
                INK,
                ["#F4F1EE", "#FBF9F6", "white"][k],
            )
        line([(121, 29), (132, 29), (132, 107), (121, 107)])
        text(176, 70, "One question", 6.0)
        arrow(219, 74, 236, 74, lw=0.7)
        for i in range(5):
            x0 = 243 + 30 * i
            box(x0, 61, 25, 25, fill=SAND if i == 4 else "white", rnd=1.3)
            text(x0 + 12.5, 74, str(i + 1), 7.15)
        arrow(340, 43, 291, 43, lw=0.7, curve=0.5)
        text(315, 100, "Hold out one fold", 6.5)
        text(115, 146, "2 mappings × 3 layers × 2 modes", 6.45)
        arrow(397, 74, 432, 74, lw=0.7)
        for j, (s, c) in enumerate(
            zip(
                ["Baseline", "Baseline + R", "Baseline + G", "Baseline + R + G"],
                [OLIVE, TEAL, RUST, CLAY],
            )
        ):
            yy = 35 + 25 * j
            box(442, yy - 4, 8, 8, edge="none", fill=c)
            text(459, yy, s, 6.35, ha="left")
        text(459, 158, "R  Readout\nG  Gradient", 6.45, ha="left")
        arrow(565, 74, 598, 74, lw=0.7)
        box(634, 20, 111, 48, rnd=1.5)
        text(690, 44, "Model\nregression", 6.6)
        arrow(746, 44, 765, 44, lw=0.7)
        text(824, 44, "Predicted gap", 6.55)
        line([(665, 101), (665, 145), (715, 145)])
        xx = np.linspace(669, 715, 50)
        z.plot(xx, 141 - 36 / (1 + np.exp(-(xx - 692) / 4)), color=INK, lw=0.75)
        text(690, 168, r"$|β_{\mathrm{aligned}}| - |β_{\mathrm{orthogonal}}|$", 7.1)
        arrow(722, 130, 758, 130, lw=0.7)
        text(824, 130, "Measured gap", 6.55)
        box(900, 61, 92, 51, rnd=2)
        text(946, 86, "Absolute\nerror", 6.4)
        for yy, yy2 in [(44, 58), (130, 115)]:
            line([(888, yy), (946, yy)], lw=0.7)
            arrow(946, yy, 946, yy2, lw=0.7)


def finish(k):
    # Enforce black text on every axis, including scale annotations and panel letters.
    for label in f.findobj(mpl.text.Text):
        label.set_color(BLACK)
    for ext in args.formats:
        for z in f.axes:
            for artwork in z.images:
                artwork.set_interpolation("none" if ext != "png" else "lanczos")
        f.savefig(P / ("Figure_" + k + "." + ext), dpi=args.dpi, facecolor="white")
    plt.close(f)


def legend(y, items):
    for x, s, col, m, open_ in items:
        f.add_artist(
            Line2D(
                [x],
                [1 - y / H],
                transform=f.transFigure,
                marker=m,
                mec=col,
                mfc="white" if open_ else col,
                ms=5,
                mew=1,
                ls="",
            )
        )
        txt(x + 0.016, y, s, 7.65)


def hor(z, labels, xlim, ticks, ymax=4):
    z.set_yticks(range(ymax + 1), labels)
    z.tick_params(axis="y", length=0)
    z.set_ylim(ymax + 0.55, -0.55)
    z.set_xlim(*xlim)
    z.set_xticks(ticks)
    z.grid(axis="x", lw=0.42, color=SAND, alpha=0.88)
    z.set_axisbelow(True)
    z.axvline(0, color=INK, lw=0.68, alpha=0.95)
    for i in range(0, ymax + 1, 2):
        z.axhspan(i - 0.49, i + 0.49, fc=SAND, alpha=0.21, ec="none", zorder=-5)


def interval(z, row, c, y, col, m="o", hollow=False, scale=1):
    x = row[c] * scale
    lo = row[c + "_lo"] * scale
    hi = row[c + "_hi"] * scale
    z.plot([lo, hi], [y, y], c=col, lw=1.18, zorder=2)
    z.plot([lo, hi], [y, y], ls="", marker="|", ms=3.6, mew=0.72, c=col)
    z.plot(
        x, y, marker=m, ms=4.2, mec=col, mfc="white" if hollow else col, mew=1, ls="", zorder=4
    )


def grid(x, y, cols, mat, labs=tasks, h=1.55):
    z = ax(x + 0.15, y + 0.42, 0.305, h)
    z.set(xlim=(-0.5, len(cols) - 0.5), ylim=(len(labs) - 0.5, -0.5))
    z.set_yticks(range(len(labs)), labs)
    z.set_xticks(range(len(cols)), cols)
    z.xaxis.tick_top()
    z.tick_params(length=0, pad=4)
    z.spines["bottom"].set_visible(False)
    for i, row in enumerate(mat):
        for j, code in enumerate(row):
            z.add_patch(
                Rectangle((j - 0.478, i - 0.46), 0.956, 0.92, fc=SAND, alpha=0.28, ec="none")
            )
            if code == "na":
                z.text(j, i, "—", ha="center", va="center", color=BLACK, fontsize=10)
            elif code == "no":
                z.plot(j, i, "o", ms=5.5, mec=OLIVE, mew=0.58, mfc="white")
            elif code == "yes":
                z.plot(j, i, "o", ms=6.3, mec=TEAL, mfc=TEAL)
            elif code == "sel":
                z.plot(j, i, "D", ms=5, mec=RUST, mfc=RUST)
    return z


def figure_1():
    """Framing, detection, reliability and specificity."""
    begin(6.32)
    title(0.012, 0.16, "A", "One question, two answer mappings")
    schematic("1A", 0.009, 0.42, 0.494)
    txt(
        0.257, 1.47, "Both mappings were tested under each framing.", 7.65, BLACK, False, "center"
    )
    title(0.516, 0.16, "B", "Successive behavioral criteria")
    specificity = (
        b["specific"]
        if "specific" in b
        else pd.read_csv(asset("data/aggregates/behavior.csv")).H3
    )
    for i, (s, v) in enumerate(
        zip(
            ["Tested", "Detected", "Reliable", "Specific"],
            [
                len(b),
                int(b.detected.sum()),
                int((b.detected & b.reliable).sum()),
                int(specificity.sum()),
            ],
        )
    ):
        y = 0.52 + 0.295 * i
        txt(0.553, y, s)
        txt(0.969, y, str(v), 8, BLACK, True, "right")
        for j in range(20):
            f.add_artist(
                Line2D(
                    [0.667 + j * 0.0135],
                    [1 - y / H],
                    marker="s",
                    ls="",
                    markersize=3.6,
                    mfc=[INK, TEAL, RUST, OLIVE][i] if j < v else "white",
                    mec=[INK, TEAL, RUST, OLIVE][i] if j < v else CLAY,
                    alpha=1 if j < v else 0.85,
                    mew=0.52,
                    transform=f.transFigure,
                )
            )
    legend(
        1.91,
        [
            (0.14, "Below detection criterion", OLIVE, "o", True),
            (0.455, "Detected only", TEAL, "o", False),
            (0.704, "Detected and reliable", RUST, "D", False),
        ],
    )
    for i, m in enumerate(models):
        x = X[i % 2]
        y = [2.26, 4.25][i // 2]
        title(x, y, "CDEF"[i], names[i])
        z = ax(x + 0.15, y + 0.18, 0.303, 1.33)
        hor(z, tasks, (-0.055, 0.125), [-0.05, 0, 0.05, 0.10])
        for j, (_, row) in enumerate(b[b.model == m].iterrows()):
            interval(
                z,
                row,
                "margin",
                j,
                RUST if row.reliable else TEAL if row.detected else OLIVE,
                "D" if row.reliable else "o",
                not row.detected,
            )
    txt(
        0.5,
        6.18,
        "High − low framing difference in keyed margin (logits)",
        8,
        BLACK,
        False,
        "center",
    )
    finish("1")


def figure_2():
    """Readout tests and full-direction interventions."""
    begin(5.32)
    title(0.012, 0.16, "A", "From a hidden state to a readout")
    schematic("2A", 0.006, 0.32, 0.478)
    title(0.516, 0.16, "B", "Two criteria for a process claim")
    grid(
        0.516,
        0.16,
        ["4B", "0.8B", "2B Base"],
        [
            [
                "yes" if u.q < 0.05 else "sel" if u.selective else "no"
                for u in r[r.task == t].itertuples()
            ]
            for t in b.task.unique()
        ],
        h=1.63,
    )
    legend(
        2.48,
        [
            (0.083, "Readout comparison only", TEAL, "o", False),
            (0.414, "Development selectivity only", RUST, "D", False),
            (0.818, "Neither", OLIVE, "o", True),
        ],
    )
    for i, m in enumerate(models[:2]):
        x = X[i]
        title(x, 2.91, "CD"[i], names[i] + "  ·  prompts and full edits")
        a = b[b.model == m]
        g = e[(e.model == m) & (e.precision == "BF16")]
        grid(
            x,
            2.91,
            ["Prompt", "Stable", "Remove", "Transfer"],
            [
                ["na" if pd.isnull(v) else "yes" if v else "no" for v in vv]
                for vv in zip(
                    a.detected,
                    a.detected & a.reliable,
                    g.removal_q < 0.05,
                    [None if pd.isnull(v) else v < 0.05 for v in g.transfer_q],
                )
            ],
            h=1.44,
        )
    legend(
        5.08,
        [(0.085, "Criterion met", TEAL, "o", False), (0.34, "Criterion unmet", OLIVE, "o", True)],
    )
    txt(0.61, 5.08, "—   Orientation unavailable", 7.65, BLACK)
    finish("2")


def figure_3():
    """Signed and absolute slope differences."""
    begin(7.45)
    title(0.012, 0.16, "A", "Two components of the same framing direction")
    schematic("3A", 0.010, 0.31, 0.980)
    legend(
        3.09, [(0.20, "BF16 edit", TEAL, "o", False), (0.46, "Local FP32 edit", RUST, "s", True)]
    )
    txt(0.739, 3.09, "95% intervals", 7.2)
    for i in range(4):
        m = models[i // 2]
        x = X[i % 2]
        y = [3.39, 5.40][i // 2]
        c = ["signed", "strength"][i % 2]
        title(
            x,
            y,
            "BCDE"[i],
            m + "  ·  " + ["signed slope difference", "absolute slope difference"][i % 2],
        )
        z = ax(x + 0.15, y + 0.19, 0.305, 1.38)
        hor(z, tasks, (-45, 9), [-40, -30, -20, -10, 0])
        for k, pr in enumerate(["BF16", "FP32"]):
            for j, (_, row) in enumerate(e[(e.model == m) & (e.precision == pr)].iterrows()):
                interval(
                    z,
                    row,
                    c,
                    j + [-0.145, 0.145][k],
                    [TEAL, RUST][k],
                    ["o", "s"][k],
                    k == 1,
                    1000,
                )
    txt(
        0.5,
        7.32,
        "Readout-aligned − orthogonal (10⁻³ logits per dose unit)",
        8,
        BLACK,
        False,
        "center",
    )
    finish("3")


def figure_4():
    """Held-out prediction and paired error reductions."""
    begin(5.70)
    title(0.012, 0.16, "A", "Grouped prediction on held-out questions")
    schematic("4A", 0.005, 0.36, 0.990)
    for i, m in enumerate(models[:2]):
        x = X[i]
        y = 2.07
        title(x, y, "BC"[i], names[i] + "  ·  prediction error")
        z = ax(x + 0.124, y + 0.22, 0.32, 1.46)
        hor(
            z, ["Baseline", "+ Readout", "+ Gradient", "+ Both"], (0, 22.7), [0, 5, 10, 15, 20], 3
        )
        for j, (c, col) in enumerate(
            zip(["baseline", "readout", "gradient", "both"], [OLIVE, TEAL, RUST, CLAY])
        ):
            v = p.loc[i, c] * 1000
            z.barh(j, v, 0.46, color=col)
            z.text(v + 0.32, j, f"{v:.3f}", va="center", size=7.6)
        z.set_xlabel("Mean absolute error (× 10⁻³)", labelpad=4)
    title(0.012, 4.35, "D", "Error reduction when the gradient replaces the readout")
    z = ax(0.16, 4.57, 0.807, 0.62)
    hor(z, ["4B", "0.8B"], (-0.15, 10), [0, 2, 4, 6, 8, 10], 1)
    for i, u in p.iterrows():
        interval(z, u, "reduction", i, TEAL, "D", False, 1000)
        z.text(
            u.reduction_hi * 1000 + 0.18,
            i,
            f"{u.reduction * 1000:.2f}",
            va="center",
            color=BLACK,
            weight="bold",
        )
    z.set_xlabel("Readout error − gradient error (× 10⁻³)", labelpad=4)
    finish("4")


def figure_S1():
    """Net accuracy changes in percentage points."""
    begin(4.96)
    for i, m in enumerate(models):
        x = X[i % 2]
        y = [0.17, 2.41][i // 2]
        title(x, y, "ABCD"[i], names[i])
        z = ax(x + 0.15, y + 0.22, 0.306, 1.55)
        hor(z, tasks, (-3.1, 4.7), [-2, -1, 0, 1, 2, 3, 4])
        for j, u in enumerate(b[b.model == m].itertuples()):
            v = u.accuracy_pp
            col = TEAL if v > 0 else RUST if v < 0 else OLIVE
            z.plot([0, v], [j, j], lw=1.6, c=col)
            z.plot(
                v,
                j,
                marker="D" if u.reliable else "o",
                ms=4.5,
                mfc=col if u.detected else "white",
                mec=col,
            )
            z.text(
                v + (0.19 if v >= 0 else -0.19),
                j,
                (f"{v:+.2f}" if v else "0").replace("-", "−"),
                size=7.3,
                ha="left" if v >= 0 else "right",
                va="center",
                color=BLACK,
            )
    legend(
        4.62,
        [
            (0.135, "Margin undetected", OLIVE, "o", True),
            (0.421, "Margin detected", OLIVE, "o", False),
            (0.687, "Margin reliable", OLIVE, "D", False),
        ],
    )
    txt(0.5, 4.85, "High − low accuracy (percentage points)", 8, BLACK, False, "center")
    finish("S1")


def figure_S2():
    """Full-direction tests and delivered edit lengths."""
    begin(6.20)
    for i in range(4):
        x = X[i % 2]
        y = [0.18, 2.25][i // 2]
        m = models[i // 2]
        col = ["removal_q", "transfer_q"][i % 2]
        title(x, y, "ABCD"[i], m + "  ·  " + ["full removal", "oriented transfer"][i % 2])
        z = ax(x + 0.145, y + 0.18, 0.303, 1.39)
        hor(z, tasks, (-0.25, 4.20), [0, 1, 2, 3, 4])
        z.axvline(-np.log10(0.05), ls="--", lw=0.8, c=OLIVE)
        for j, t in enumerate(e.task.unique()):
            g = e[(e.task == t) & (e.model == m)]
            if g[col].isna().all():
                z.text(
                    2.04, j, "No orientation", ha="center", va="center", fontsize=6.5, color=BLACK
                )
            else:
                for k, q in enumerate(g[col]):
                    z.plot(
                        -np.log10(q),
                        j + [-0.14, 0.14][k],
                        marker=["o", "s"][k],
                        mfc=[TEAL, "white"][k],
                        mec=[TEAL, RUST][k],
                        ms=4.5,
                        mew=1,
                    )
    legend(4.16, [(0.04, "BF16", TEAL, "o", False), (0.21, "Local FP32", RUST, "s", True)])
    txt(0.459, 4.16, "−log₁₀(q)    /    dashed line at q = 0.05", 7.8)
    title(0.012, 4.55, "E", "Delivered edit pairs within the relative norm tolerance")
    z = ax(0.206, 4.77, 0.545, 1.08)
    hor(
        z,
        [
            "4B  ·  BF16",
            "4B  ·  local FP32",
            "0.8B  ·  BF16",
            "0.8B  ·  local FP32",
            "4B  ·  rank controls",
        ],
        (-0.01, 1.01),
        [0, 0.25, 0.5, 0.75, 1],
    )
    z.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    for i, u in enumerate(n.itertuples()):
        v = u.delivered / u.pairs
        col = [TEAL, RUST, TEAL, RUST, OLIVE][i]
        z.plot([0, v], [i, i], c=col, lw=1.9)
        z.plot(v, i, "o", c=col, ms=4)
        z.text(1.05, i, f"{u.delivered:,} / {u.pairs:,}", va="center", clip_on=False, color=BLACK)
    finish("S2")


DRAW = {
    "1": figure_1,
    "2": figure_2,
    "3": figure_3,
    "4": figure_4,
    "S1": figure_S1,
    "S2": figure_S2,
}


def main():
    global args, P, b, r, e, n, p
    args = parse_args()
    P = args.out or ROOT / "build" / ("paper" if args.artwork else "editable")
    P.mkdir(parents=True, exist_ok=True)
    needs = {"1": "b", "2": "bre", "3": "e", "4": "p", "S1": "b", "S2": "en"}
    selected = set("".join(needs[k] for k in args.figures))
    source = ROOT / "data" / "panels"
    original = args.data is None or args.data.resolve() == source

    def table(name):
        csv_file = asset(f"data/panels/{name}.csv") if original else args.data / (name + ".csv")
        frame = pd.read_csv(csv_file)
        if not original:
            # Independent values must retain the task layout and unambiguous headings.
            required = pd.read_csv(asset(f"data/panels/{name}.csv"), nrows=0).columns
            if not set(required).issubset(frame):
                raise ValueError("Missing columns in " + name)
        if (
            frame.drop(columns=["transfer_q"], errors="ignore").isna().any().any()
            or np.isinf(frame.select_dtypes("number")).any().any()
        ):
            raise ValueError("Nonfinite values in " + name)
        for col in {"q", "signed_q", "strength_q", "transfer_q", "removal_q", "adjusted_p"} & set(
            frame
        ):
            if not frame[col].dropna().between(0, 1).all():
                raise ValueError("Invalid probability in " + name)
        return frame

    b, r, e, n, p = [table(t) if c in selected else None for c, t in zip("brenp", TABLES)]
    order = [(m, f"T{i}") for m in models for i in range(1, 6)]
    if b is not None and (list(zip(b.model, b.task)) != order or not b.n.eq(120).all()):
        raise ValueError("Unexpected behavior model/task order or denominator")
    if r is not None and list(zip(r.model, r.task)) != order[:15]:
        raise ValueError("Unexpected readout order")
    if e is not None and list(zip(e.model, e.precision, e.task)) != [
        (m, v, f"T{i}") for m in models[:2] for v in ("BF16", "FP32") for i in range(1, 6)
    ]:
        raise ValueError("Unexpected edit order")
    if p is not None and (
        list(p.model) != ["qwen35_4b", "qwen35_08b"]
        or not p.n.eq(50).all()
        # Subtract the reported decimals before comparing at half a displayed unit.
        or any(
            abs(Decimal(str(t.readout)) - Decimal(str(t.gradient)) - Decimal(str(t.reduction)))
            > Decimal("0.000005")
            for t in p.itertuples()
        )
    ):
        raise ValueError("Prediction model, denominator or contrast mismatch")
    if n is not None and (
        list(n.node) != ["M6E0", "M6F0", "M6E1", "M6F1", "M8B0"]
        or not n.request.eq(n.pairs).all()
        or not n.delivered.between(0, n.pairs).all()
    ):
        raise ValueError("Unexpected length audit")
    for key in args.figures:
        print(f"Figure {key} -> {P}", flush=True)
        DRAW[key]()


if __name__ == "__main__":
    main()
