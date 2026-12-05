"""Report draft figures (matplotlib). Reads numbers from the existing csv files only; recomputes nothing and reruns no experiment.

    python3 src/report/make_figures.py
Output goes to figures/ (each figure as PNG 300 dpi + SVG); the data tables behind the figures are in figures/data/*.csv.

  fig2_ladder              information ladder: A ROC-AUC of LR / RF x R0 -> R0d -> R1 (each fold and the mean) and the increment of each fold
                           source: 05_report_tables/g_fold_auc.csv, a_main_A.csv, b_paired_A.csv
  fig3_behavior_groups     marginal contribution of the behavior-feature groups (LR): added to R0d, removed from R1
                           source: 02_analysis/ablation_lr_paired.csv
  fig4_cross_school        R0d-R0 and R1-R0d under the student split vs the school-group split (LR, RF)
                           source: 05_report_tables/e_cross_school.csv
  fig5_error_analysis      error analysis: (a) forest plot of the segment delta-AUC (R1 - R0d); (b) calibration curves of R1 (LR, RF)
                           source: 02_analysis/error_segments.csv, error_calibration.csv, error_calibration_ece.csv

Visual rules (the same for all figures): color = feature set (R0 / R0d / R1, Okabe-Ito color-blind-friendly palette); shape = model (LR circle, RF square);
the points of a fold are the fold values themselves; the thick horizontal line / thick line is the mean in the csv (not recomputed here).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R2, R5 = "results/02_analysis/", "results/05_report_tables/"
FIG, DATA = "figures/", "figures/data/"
FOLDS = [f"fold{k}" for k in range(5)]
COLORS = {"R0": "#0072B2", "R0d": "#E69F00", "R1": "#009E73"}     # Okabe-Ito: blue, orange, green
MARKERS = {"LR": "o", "RF": "s"}
GRAY = "#8c8c8c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "svg.hashsalt": "kt-behavior-features", "svg.fonttype": "path"})


def rd(path):
    """float_precision='round_trip': the floats read back correspond exactly to the strings in the file."""
    return pd.read_csv(path, float_precision="round_trip", dtype={"max_depth": str}, keep_default_na=False, na_values=[""])


BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=1.0)       # white (opaque) background of the labels, so lines do not run through them


def fmt(x, signed=False, nd=3):
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


# ====================================================================== data tables (behind the figures)
def data_fig2():
    g, a, b = rd(R5 + "g_fold_auc.csv"), rd(R5 + "a_main_A.csv"), rd(R5 + "b_paired_A.csv")
    levels = []
    for _, r in g.iterrows():
        mean = a[(a["model_type"] == r["model_type"]) & (a["features"] == r["features"])]["roc_auc_mean"].iloc[0]
        for k in range(5):
            levels.append(dict(model_type=r["model_type"], features=r["features"], fold=k, roc_auc=r[f"roc_fold{k}"], mean_roc_auc=mean))
    inc = []
    for mt, an in [("LR", "main"), ("RF", "own_best")]:
        for step, comp in [("R0->R0d", "R0d - R0"), ("R0d->R1", "R1 - R0d")]:
            r = b[(b["model_type"] == mt) & (b["analysis"] == an) & (b["comparison"] == comp)].iloc[0]
            for k in range(5):
                inc.append(dict(model_type=mt, step=step, fold=k, delta_auc=r[f"fold{k}"], mean_delta_auc=r["delta_mean"]))
    return pd.DataFrame(levels), pd.DataFrame(inc)


GROUPS = ["hint", "time", "att", "scaffold"]
GAP3 = 1.4                       # x spacing of the groups in figure 3 (leaving room for the mean labels)


def data_fig3():
    p = rd(R2 + "ablation_lr_paired.csv")
    p = p[p["eval"] == "A"]
    rows = []
    for panel, prefix, ref in [("a_add_to_R0d", "R0d+", "R0d"), ("b_remove_from_R1", "R1-", "R1")]:
        for g in GROUPS:
            r = p[(p["model"] == prefix + g) & (p["reference"] == ref)]
            assert len(r) == 1, (prefix, g)
            r = r.iloc[0]
            for k in range(5):
                rows.append(dict(panel=panel, group=g, reference=ref, fold=k, delta_auc=r[f"fold{k}"], mean_delta_auc=r["delta_auc"]))
    return pd.DataFrame(rows)


def data_fig3_refs():
    """The two horizontal reference lines of figure 3: the A mean of R1 - R0d (LR main, from b_paired_A); (b) takes the negative sign (removing all behavior features = R0d vs R1)."""
    b = rd(R5 + "b_paired_A.csv")
    v = b[(b["model_type"] == "LR") & (b["analysis"] == "main") & (b["comparison"] == "R1 - R0d")]["delta_mean"].iloc[0]
    return pd.DataFrame([
        dict(panel="a_add_to_R0d", label="all behavior groups (R1 − R0d)", value=v, source="05_report_tables/b_paired_A.csv: LR main R1 - R0d delta_mean"),
        dict(panel="b_remove_from_R1", label="all behavior groups removed (R0d vs R1)", value=-v, source="same value with the sign flipped"),
    ])


SEG5 = [("position", "Position", [("1", "1"), ("2-4", "2–4"), ("5-10", "5–10"), (">=11", "≥ 11")]),
        ("skill", "Skill", [("47", "47"), ("311", "311")]),
        ("item_diff", "Item difficulty (tertile)", [("low (<=q33)", "low"), ("mid (q33-q67]", "mid"), ("high (>q67)", "high")]),
        ("hint_history", "Hint history", [("hint_rate=0 (incl. t=1)", "hint_rate = 0"), ("hint_rate>0", "hint_rate > 0")])]


def data_fig5a():
    """Segment delta-AUC (R1 - R0d) with 95% CI and number of rows: taken directly from error_segments.csv (not recomputed)."""
    seg = rd(R2 + "error_segments.csv")
    d = seg[(seg["model"] == "R1 - R0d") & (seg["metric"] == "delta_roc_auc")]
    rows, order = [], 0
    for stype, _, items in SEG5:
        for name, _ in items:
            for mt in ["LR", "RF"]:
                r = d[(d["model_type"] == mt) & (d["segment_type"] == stype) & (d["segment"] == name)]
                assert len(r) == 1, (mt, stype, name)
                r = r.iloc[0]
                assert pd.notna(r["ci_low"]) and pd.notna(r["ci_high"]), f"{mt} {stype} {name} is missing the CI"
                rows.append(dict(row_order=order, segment_type=stype, segment=name, model_type=mt, n_rows=int(r["n_rows"]),
                                 delta_roc_auc=r["value"], ci_low=r["ci_low"], ci_high=r["ci_high"]))
            order += 1
    return pd.DataFrame(rows)


def data_fig5b():
    """Calibration of R1: mean predicted probability, observed correct rate and rows of the 10 equal-width bins, plus ECE (taken from error_calibration*.csv)."""
    cal, ece = rd(R2 + "error_calibration.csv"), rd(R2 + "error_calibration_ece.csv")
    rows = []
    for mt in ["LR", "RF"]:
        e = ece[(ece["model_type"] == mt) & (ece["model"] == "R1")]["ece"].iloc[0]
        c = cal[(cal["model_type"] == mt) & (cal["model"] == "R1")].sort_values("bin")
        assert len(c) == 10 and (c["n_rows"] > 0).all()
        for _, r in c.iterrows():
            rows.append(dict(model_type=mt, model="R1", bin=int(r["bin"]), bin_low=r["bin_low"], bin_high=r["bin_high"], n_rows=int(r["n_rows"]),
                             mean_pred=r["mean_pred"], obs_correct_rate=r["obs_correct_rate"], ece=e))
    return pd.DataFrame(rows)


def data_fig4():
    e = rd(R5 + "e_cross_school.csv")
    rows = []
    for _, r in e.iterrows():
        panel = "a_R0d_minus_R0" if r["comparison"] == "R0d - R0" else "b_R1_minus_R0d"
        for k in range(5):
            rows.append(dict(panel=panel, model_type=r["model_type"], split=r["split"], fold=k, delta_auc=r[f"fold{k}"],
                             mean_delta_auc=r["delta_mean"], is_largest_group_fold=bool(r["split"] == "school_group" and k == 0)))
    return pd.DataFrame(rows)


# ====================================================================== plotting
def panel_label(ax, text):
    ax.text(-0.02, 1.08, text, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right", gid="outside")


def fig2(levels, inc):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), sharey="row")
    feats = ["R0", "R0d", "R1"]
    for j, mt in enumerate(["LR", "RF"]):
        ax = axes[0, j]
        d = levels[levels["model_type"] == mt]
        for k in range(5):                                                   # one thin gray line per fold
            ax.plot(range(3), [d[(d["features"] == f) & (d["fold"] == k)]["roc_auc"].iloc[0] for f in feats],
                    color=GRAY, lw=0.9, alpha=0.8, zorder=1)
        means = [d[d["features"] == f]["mean_roc_auc"].iloc[0] for f in feats]
        ax.plot(range(3), means, color="black", lw=2.8, zorder=2)             # mean: thick line + marker
        for x, f, m in zip(range(3), feats, means):
            ax.plot(x, m, marker=MARKERS[mt], ms=10, color=COLORS[f], mec="black", mew=1.2, zorder=3)
            # the label of R0 goes at the upper left (the thick line goes to the upper right, a label directly above would be blocked by the line); the others go directly above
            ax.annotate(fmt(m), (x, m), textcoords="offset points", xytext=(-9, 7) if f == "R0" else ((0, 22) if f == "R0d" else (0, 12)),
                        ha="right" if f == "R0" else "center", fontsize=9, fontweight="bold", bbox=BOX, zorder=4)
        ax.set_xticks(range(3), feats)
        ax.set_xlim(-0.4, 2.4)
        ax.set_title(mt, fontsize=12)
        ax.text(0.0, -0.17, "y-axis truncated", transform=ax.transAxes, fontsize=7.5, style="italic", color="#444444",
                ha="left", va="top", gid="outside")
        if j == 0:
            ax.set_ylabel("ROC-AUC (setting A, 5-fold)")
        ax = axes[1, j]
        d = inc[inc["model_type"] == mt]
        for x, (step, col) in enumerate([("R0->R0d", COLORS["R0d"]), ("R0d->R1", COLORS["R1"])]):
            s = d[d["step"] == step].sort_values("fold")
            ax.scatter(x + np.linspace(-0.14, 0.14, 5), s["delta_auc"], marker=MARKERS[mt], s=48, color=col, edgecolor="black", linewidth=0.8, zorder=3)
            m = s["mean_delta_auc"].iloc[0]
            ax.hlines(m, x - 0.27, x + 0.27, color="black", lw=2.4, zorder=2)
            ax.annotate(fmt(m, True), (x + 0.27, m), textcoords="offset points", xytext=(5, 0), va="center", fontsize=9, fontweight="bold", bbox=BOX)
        ax.axhline(0, color="black", lw=1, ls="--", zorder=1)
        ax.set_xticks([0, 1], ["R0 → R0d", "R0d → R1"])
        ax.set_xlim(-0.6, 1.75)
        if j == 0:
            ax.set_ylabel("Paired ΔAUC per fold (same y-axis for both steps)")
    panel_label(axes[0, 0], "(a)")
    panel_label(axes[1, 0], "(b)")
    handles = [Line2D([], [], color=GRAY, lw=1), Line2D([], [], color="black", lw=2.8),
               Line2D([], [], marker="o", color="none", mfc=COLORS["R0"], mec="black", ms=8, label="R0"),
               Line2D([], [], marker="o", color="none", mfc=COLORS["R0d"], mec="black", ms=8),
               Line2D([], [], marker="o", color="none", mfc=COLORS["R1"], mec="black", ms=8),
               Line2D([], [], marker="o", color="none", mfc="white", mec="black", ms=8),
               Line2D([], [], marker="s", color="none", mfc="white", mec="black", ms=8)]
    labels = ["Single fold", "Mean of 5 folds", "R0", "R0d", "R1", "LR (circle)", "RF (square)"]
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Information ladder: AUC per feature set and the gain of each step", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


def strip(ax, x, values, mean, color, marker, hollow=False, fold0_marker=None, width=0.27, jitter=0.12, nd=3, label_dy=0):
    """The fold points of one group + the mean horizontal line. fold0_marker: replace fold 0 with another marker (used for the largest group of the school-group split)."""
    xs = x + np.linspace(-jitter, jitter, len(values))
    for k, (xx, v) in enumerate(zip(xs, values)):
        mk = fold0_marker if (fold0_marker and k == 0) else marker
        ax.scatter(xx, v, marker=mk, s=52, facecolor="white" if hollow else color, edgecolor=color if hollow else "black",
                   linewidth=1.6 if hollow else 0.8, zorder=3)
    ax.hlines(mean, x - width, x + width, color="black", lw=2.4, zorder=2)
    # labels go to the right of the point cloud; near the zero line they are staggered up and down (label_dy) to avoid covering the zero line
    ax.annotate(fmt(mean, True, nd), (x + width, mean), textcoords="offset points", xytext=(6, label_dy), va="center", fontsize=8.5,
                fontweight="bold", bbox=BOX, zorder=4, gid="mean-label")


def fig3(d, refs):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8), sharey=True)
    lim = 1.4 * max(d["delta_auc"].abs().max(), refs["value"].abs().max())              # the two subplots share the y range (presentation only)
    xmax = (len(GROUPS) - 1) * GAP3 + 1.4                                              # leave room on the right for the label of the last group
    for ax, panel, ref, title in [(axes[0], "a_add_to_R0d", "R0d", "Add the group to R0d"), (axes[1], "b_remove_from_R1", "R1", "Remove the group from R1")]:
        for i, g in enumerate(GROUPS):
            s = d[(d["panel"] == panel) & (d["group"] == g)].sort_values("fold")
            mean = s["mean_delta_auc"].iloc[0]
            dy = (10 if mean >= 0 else -10) if abs(mean) < 0.0008 else 0                 # labels near the zero line are staggered up and down
            strip(ax, i * GAP3, s["delta_auc"].to_numpy(), mean, COLORS[ref], MARKERS["LR"], nd=4, label_dy=dy)
        ax.axhline(0, color="black", lw=1, ls="--", zorder=1)
        r = refs[refs["panel"] == panel].iloc[0]                                          # all behavior features added together / removed together
        ax.axhline(r["value"], color="#444444", lw=1.3, ls=(0, (6, 2, 1, 2)), zorder=1)
        up = r["value"] > 0
        ax.annotate(r["label"], (xmax - 0.05, r["value"]), textcoords="offset points", xytext=(0, 5 if up else -5), ha="right",
                    va="bottom" if up else "top", fontsize=8, color="#333333", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"),
                    gid="refline-label")
        ax.set_xticks([i * GAP3 for i in range(len(GROUPS))], GROUPS)
        ax.set_xlim(-0.6, xmax)
        ax.set_ylim(-lim, lim)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Behavior feature group")
    axes[0].set_ylabel("ΔAUC vs. reference (LR only, setting A)")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    handles = [Line2D([], [], marker="o", color="none", mfc=COLORS["R0d"], mec="black", ms=8),
               Line2D([], [], marker="o", color="none", mfc=COLORS["R1"], mec="black", ms=8),
               Line2D([], [], color="black", lw=2.4), Line2D([], [], color="#444444", lw=1.3, ls=(0, (6, 2, 1, 2)))]
    fig.legend(handles, ["Single fold; reference = R0d", "Single fold; reference = R1", "Mean of 5 folds", "All groups together (±(R1 − R0d))"],
               loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Marginal contribution of behavior feature groups (LR only)", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    return fig


def fig4(d):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
    # each subplot has four positions: LR (student split, school-group split), RF (student split, school-group split); the spacing leaves room for the mean labels
    slots = {("LR", "student_split"): 0.0, ("LR", "school_group"): 1.95, ("RF", "student_split"): 4.4, ("RF", "school_group"): 6.35}
    specs = [(axes[0], "a_R0d_minus_R0", "R0d", "R0d − R0", "ΔAUC (R0d − R0)", 3), (axes[1], "b_R1_minus_R0d", "R1", "R1 − R0d", "ΔAUC (R1 − R0d)", 4)]
    for ax, panel, col, title, ylabel, nd in specs:
        for (mt, split), x in slots.items():
            s = d[(d["panel"] == panel) & (d["model_type"] == mt) & (d["split"] == split)].sort_values("fold")
            if s.empty:                                                   # this group was not run (the school-group R0d-R0 of RF)
                ax.text(x, 0.5, "RF R0 not run\non school split", ha="center", va="center", fontsize=8.5, style="italic",
                        color="#555555", transform=ax.get_xaxis_transform())
                continue
            school = split == "school_group"
            strip(ax, x, s["delta_auc"].to_numpy(), s["mean_delta_auc"].iloc[0], COLORS[col], MARKERS[mt], hollow=school,
                  fold0_marker="D" if school else None, nd=nd)
        ax.axhline(0, color="black", lw=1, ls="--", zorder=1)
        ax.set_xticks(list(slots.values()), ["Student\nsplit", "School\ngroup"] * 2, fontsize=9)
        ax.set_xlim(-0.7, 8.0)
        for mt, xm in [("LR", 0.975), ("RF", 5.375)]:
            ax.text(xm, -0.21, mt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=11, fontweight="bold", gid="outside")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, -0.002), hi)
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    handles = [Line2D([], [], marker="o", color="none", mfc=COLORS["R0d"], mec="black", ms=8),
               Line2D([], [], marker="o", color="none", mfc=COLORS["R1"], mec="black", ms=8),
               Line2D([], [], marker="o", color="none", mfc="#bbbbbb", mec="black", ms=8),
               Line2D([], [], marker="o", color="none", mfc="white", mec="#444444", mew=1.6, ms=8),
               Line2D([], [], marker="D", color="none", mfc="white", mec="#444444", mew=1.6, ms=7),
               Line2D([], [], color="black", lw=2.4)]
    labels = ["Panel (a): R0d − R0", "Panel (b): R1 − R0d", "Student split (filled marker)", "School-group split (hollow marker)",
              "School-group fold 0 = largest group (diamond)", "Mean of 5 folds"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.115, "Note: panels (a) and (b) use different y-axis scales.   LR = circle, RF = square.", ha="center", va="center",
             fontsize=8, style="italic", color="#444444")
    fig.suptitle("Student split vs. school-group split", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0.17, 1, 0.96))
    return fig


def fig5(a, b):
    """(a) forest plot of the segment delta-AUC; (b) calibration curves of R1. Color = feature set (R1 green), shape = model (LR circle, RF square), consistent with figures 2-4."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.6, 6.0), gridspec_kw={"width_ratios": [1.3, 1.0]})
    # ---------------- (a) forest plot: title rows (group names) + segment rows; a gap between groups
    ypos, ylabels, bold_rows, y = {}, [], [], 0.0
    for gi, (stype, gname, items) in enumerate(SEG5):
        if gi:
            y += 0.7                                                              # gap between groups
        ylabels.append((y, gname))
        bold_rows.append(y)
        y += 1.0
        for name, shown in items:
            n = int(a[(a["segment_type"] == stype) & (a["segment"] == name) & (a["model_type"] == "LR")]["n_rows"].iloc[0])
            ypos[(stype, name)] = y
            ylabels.append((y, f"{shown}   (n = {n:,})"))
            y += 1.0
    off = {"LR": -0.17, "RF": 0.17}                                               # LR and RF are offset slightly vertically
    for _, r in a.iterrows():
        yy = ypos[(r["segment_type"], r["segment"])] + off[r["model_type"]]
        ax.plot([r["ci_low"], r["ci_high"]], [yy, yy], color=COLORS["R1"], lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot(r["delta_roc_auc"], yy, marker=MARKERS[r["model_type"]], ms=7, color=COLORS["R1"], mec="black", mew=0.8, zorder=3)
    ax.axvline(0, color="black", lw=1, ls="--", zorder=1)
    ax.set_yticks([p for p, _ in ylabels], [t for _, t in ylabels], fontsize=9)
    for tl, tick, (p, _) in zip(ax.get_yticklabels(), ax.yaxis.get_major_ticks(), ylabels):
        if p in bold_rows:
            tl.set_fontweight("bold")
            tick.tick1line.set_visible(False)                                     # the group-name rows get no tick marks
    ax.invert_yaxis()
    ax.set_ylim(y - 0.4, -0.7)
    lo, hi = a["ci_low"].min(), a["ci_high"].max()
    pad = 0.06 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ΔAUC (R1 − R0d), setting A pooled OOF")
    ax.set_title("Where R1 improves on R0d (by segment)", fontsize=11)
    ax.legend([Line2D([], [], marker="o", color=COLORS["R1"], mec="black", ms=7, lw=1.8), Line2D([], [], marker="s", color=COLORS["R1"], mec="black", ms=7, lw=1.8)],
              ["LR (circle)", "RF (square)"], loc="lower right", frameon=False, fontsize=8.5)
    panel_label(ax, "(a)")
    # ---------------- (b) calibration: the area of a point is proportional to the number of rows in the bin; x and y both in [0, 1], 1:1
    bx.plot([0, 1], [0, 1], color="black", lw=1, ls="--", zorder=1)
    # RF is drawn first with semi-transparent markers (alpha 0.6); LR is drawn on top (larger zorder), so both are visible
    for mt, ls, alpha, z in [("RF", (0, (4, 2)), 0.6, 2), ("LR", "-", 1.0, 4)]:
        c = b[b["model_type"] == mt].sort_values("bin")
        bx.plot(c["mean_pred"], c["obs_correct_rate"], color=COLORS["R1"], lw=1.4, ls=ls, zorder=z)
        bx.scatter(c["mean_pred"], c["obs_correct_rate"], s=22 + 0.03 * c["n_rows"], marker=MARKERS[mt], color=COLORS["R1"],
                   edgecolor="black", linewidth=0.8, alpha=alpha, zorder=z + 0.5)
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.set_aspect("equal", adjustable="box")
    bx.set_xlabel("Mean predicted P(correct) per bin")
    bx.set_ylabel("Observed proportion correct")
    bx.set_title("Calibration of R1 (10 equal-width bins)", fontsize=11)
    ece = {mt: b[b["model_type"] == mt]["ece"].iloc[0] for mt in ["LR", "RF"]}
    h1 = [Line2D([], [], marker="o", color=COLORS["R1"], mec="black", ms=7, lw=1.4),
          Line2D([], [], marker="s", color=COLORS["R1"], markerfacecolor=to_rgba(COLORS["R1"], 0.6), markeredgecolor=(0, 0, 0, 0.6),
                 ms=7, lw=1.4, ls=(0, (4, 2)))]
    leg1 = bx.legend(h1, [f"LR (ECE = {ece['LR']:.4f})", f"RF (ECE = {ece['RF']:.4f})"], loc="upper left", frameon=False, fontsize=8.5)
    bx.add_artist(leg1)
    h2 = [bx.scatter([], [], s=22 + 0.03 * n, marker="o", color="#bbbbbb", edgecolor="black", linewidth=0.8) for n in (200, 1000, 5000)]
    bx.legend(h2, ["n = 200", "n = 1,000", "n = 5,000"], title="Bin size (marker area)", loc="lower right", frameon=False,
              fontsize=8, title_fontsize=8, labelspacing=1.1)
    panel_label(bx, "(b)")
    fig.suptitle("Error analysis: segment-wise gain of R1 over R0d, and calibration of R1", fontsize=12, y=0.995)
    fig.text(0.02, 0.012, "(a) 95% CI: paired student-level cluster bootstrap (2000 resamples, percentile interval); uncorrected for multiple "
             "comparisons.  Dashed line = no difference.  (b) Dashed diagonal = perfect calibration.", fontsize=8, style="italic", color="#444444", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    return fig


def _bbox(t, r):
    from matplotlib.transforms import Bbox
    bb = t.get_window_extent(r)
    p = t.get_bbox_patch()
    return Bbox.union([bb, p.get_window_extent(r)]) if p is not None else bb


def check_layout(fig):
    """Layout check of the labels: no overlap, not outside the figure frame / axes, not on data points or horizontal lines (zero line, reference lines, mean lines). Returns a list of problems."""
    from matplotlib.collections import LineCollection, PathCollection
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    probs, items = [], []
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_text():
                items.append((ax, t, _bbox(t, r)))
    fb = fig.bbox
    for ax, t, bb in items:
        name = t.get_text().replace("\n", " ")
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
            probs.append(f"outside the figure frame: {name}")
        if t.get_gid() != "outside":
            ab = ax.get_window_extent(r)
            if bb.x0 < ab.x0 - 1 or bb.x1 > ab.x1 + 1 or bb.y0 < ab.y0 - 1 or bb.y1 > ab.y1 + 1:
                probs.append(f"outside the axes: {name}")
    boxes = [(t.get_text().replace("\n", " "), bb) for _, t, bb in items]
    for ax in fig.axes:                                                       # tick labels count as well (only those actually drawn: the tick position is inside the displayed range)
        for axis, lim in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            lo, hi = min(lim), max(lim)
            for loc, tl in zip(axis.get_majorticklocs(), axis.get_ticklabels()):
                if tl.get_text() and lo - 1e-9 <= loc <= hi + 1e-9:
                    boxes.append(("tick:" + tl.get_text(), tl.get_window_extent(r)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                probs.append(f"labels overlap each other: {boxes[i][0]} <-> {boxes[j][0]}")
    for ax, t, bb in items:
        name = t.get_text().replace("\n", " ")
        pts = []
        for c in ax.collections:
            if isinstance(c, PathCollection):
                pts += list(ax.transData.transform(c.get_offsets()))
        for ln in ax.lines:
            if ln.get_marker() not in ("None", None, "") and len(ln.get_xdata()):
                pts += list(ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()])))
        for px, py in pts:
            if bb.x0 - 4 <= px <= bb.x1 + 4 and bb.y0 - 4 <= py <= bb.y1 + 4:
                probs.append(f"label covers a data point: {name}")
                break
        segs = []
        for c in ax.collections:
            if isinstance(c, LineCollection):
                segs += [ax.transData.transform(sg) for sg in c.get_segments()]
        for ln in ax.lines:
            y = np.asarray(ln.get_ydata(), float)
            if len(y) >= 2 and np.all(y == y[0]) and ln.get_marker() in ("None", None, ""):
                segs.append(ln.get_transform().transform(np.column_stack([ln.get_xdata(), y])))
        for sg in segs:
            if sg[:, 1].min() >= bb.y0 and sg[:, 1].max() <= bb.y1 and sg[:, 0].min() < bb.x1 and sg[:, 0].max() > bb.x0:
                probs.append(f"label covers a horizontal line: {name}")
                break
    return probs


def save(fig, name):
    fig.savefig(FIG + name + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG + name + ".svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    os.makedirs(DATA, exist_ok=True)
    levels, inc = data_fig2()
    d3, d4, refs3 = data_fig3(), data_fig4(), data_fig3_refs()
    levels.to_csv(DATA + "fig2_ladder_levels.csv", index=False)
    inc.to_csv(DATA + "fig2_ladder_increments.csv", index=False)
    d3.to_csv(DATA + "fig3_behavior_groups.csv", index=False)
    d4.to_csv(DATA + "fig4_cross_school.csv", index=False)
    refs3.to_csv(DATA + "fig3_reference_lines.csv", index=False)
    d5a, d5b = data_fig5a(), data_fig5b()
    d5a.to_csv(DATA + "fig5_a_segment_delta_auc.csv", index=False)
    d5b.to_csv(DATA + "fig5_b_calibration.csv", index=False)
    zero = d5a[(d5a["ci_low"] <= 0) & (d5a["ci_high"] >= 0)]
    print("[fig5] segments whose CI contains 0:" + "; ".join(f"{r.model_type} {r.segment_type}/{r.segment}" for r in zero.itertuples()))
    for name, fig in [("fig2_ladder", fig2(levels, inc)), ("fig3_behavior_groups", fig3(d3, refs3)), ("fig4_cross_school", fig4(d4)),
                      ("fig5_error_analysis", fig5(d5a, d5b))]:
        probs = check_layout(fig)
        print(f"[layout] {name}:" + ("no labels overlap, go outside the frame, or cover points / lines" if not probs else "; ".join(probs)))
        assert not probs, probs
        save(fig, name)
    print("saved", sorted(os.listdir(FIG)), sorted(os.listdir(DATA)))


if __name__ == "__main__":
    main()
