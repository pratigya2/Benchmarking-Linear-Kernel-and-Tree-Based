"""Presentation figures for the final slides.

Reads a finished run (<out-dir>/_state.joblib and the CSV outputs) and writes
slide-ready PNGs to <out-dir>/slide_figures/. Each figure is drawn at the size
it occupies on a 13.33 x 7.5 in slide, so the fonts are true point sizes on
the slide (body ~13 pt). Same colours and names as the report figures
(src/style.py). No model is refitted.

Usage:
    python tools/slide_figures.py [--out-dir DIR]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix

from src import config, style
from src.style import (INK, INK_2, GRID, MUTED, ACCENT, FAMILY_COLORS,
                       CLASS_COLORS, SEQ_BLUE, DIV_BLUE_RED, label)
from src.config import TARGET
from src.data import load_raw, clean
from src.error_analysis import OSF_STRAIN_LIMITS, PWF_POWER_BAND

FS = 13          # base font size on the slide (pt)
OUT = None


def setup():
    style.apply(scale=FS / 10)
    plt.rcParams.update({"axes.titlesize": FS + 1, "legend.fontsize": FS - 2,
                         "xtick.labelsize": FS - 1, "ytick.labelsize": FS - 1,
                         "axes.labelsize": FS - 1})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=250, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("  ", name)


def family_handles(fams=None):
    return [Patch(facecolor=FAMILY_COLORS[f], label=f)
            for f in (fams or FAMILY_COLORS)]


# ── 1. Class balance ──────────────────────────────────────────────────

def class_balance(df, df_raw):
    y = df[TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 2.9),
                             gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.25})
    ax = axes[0]
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    ax.barh([1], [n0], color=CLASS_COLORS[0], height=0.55)
    ax.barh([0], [n1], color=CLASS_COLORS[1], height=0.55)
    ax.text(n0 + 120, 1, f"{n0:,}  ({n0 / len(y):.1%})", va="center", color=INK,
            fontweight="bold")
    ax.text(n1 + 120, 0, f"{n1:,}  ({n1 / len(y):.1%})", va="center", color=INK,
            fontweight="bold")
    ax.set_yticks([1, 0], ["Normal", "Failure"])
    ax.set_xlim(0, 12500)
    ax.set_xticks([0, 2500, 5000, 7500, 10000])
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Number of records")
    ax.grid(axis="y", visible=False)
    ax.set_title("Only 339 of 10,000 records are failures")

    ax = axes[1]
    tf = df_raw.groupby("Type")[TARGET].agg(["sum", "count"]).reindex(["L", "M", "H"])
    tf["rate"] = tf["sum"] / tf["count"]
    names = ["L (low)", "M (medium)", "H (high)"]
    bars = ax.bar(names, tf["rate"], color=CLASS_COLORS[1], width=0.55)
    for b, (_, r) in zip(bars, tf.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, r["rate"] + 0.0015,
                f"{r['rate']:.1%}", ha="center", va="bottom", color=INK,
                fontweight="bold")
    ax.axhline(y.mean(), color=INK_2, ls="--", lw=1)
    ax.text(2.42, y.mean() + 0.0012, f"overall {y.mean():.1%}", ha="right",
            va="bottom", color=INK_2, fontsize=FS - 2)
    ax.set_ylim(0, 0.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_xlabel("Product quality type")
    ax.grid(axis="x", visible=False)
    ax.set_title("Failure rate by product type")
    save(fig, "s01_class_balance.png")


# ── 2. Failures on the physical rule planes ───────────────────────────

def failure_physics(df):
    y = df[TARGET].to_numpy()
    speed = df["Rotational speed [rpm]"].to_numpy()
    torque = df["Torque [Nm]"].to_numpy()
    wear = df["Tool wear [min]"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.5), gridspec_kw={"wspace": 0.22})
    for ax, x, xl in [(axes[0], speed, "Rotational speed [rpm]"),
                      (axes[1], wear, "Tool wear [min]")]:
        ax.scatter(x[y == 0], torque[y == 0], s=3, color="#C9D1DE", lw=0,
                   rasterized=True, label="Normal")
        ax.scatter(x[y == 1], torque[y == 1], s=14, color=CLASS_COLORS[1], lw=0,
                   alpha=0.9, label="Failure")
        ax.set_xlabel(xl)
        ax.set_ylabel("Torque [Nm]")
        ax.set_ylim(0, torque.max() * 1.05)
    sg = np.linspace(speed.min(), speed.max(), 300)
    for p in PWF_POWER_BAND:
        axes[0].plot(sg, p / (sg * 2 * np.pi / 60), color=INK, lw=1.2, ls="--")
    axes[0].text(2250, 12, "power < 3.5 kW", color=INK, fontsize=FS - 2.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    axes[0].text(1900, 62, "power > 9 kW", color=INK, fontsize=FS - 2.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    axes[0].set_title("Power failures sit outside the power band")
    wg = np.linspace(40, wear.max(), 300)
    axes[1].plot(wg, OSF_STRAIN_LIMITS["L"] / wg, color=INK, lw=1.2, ls="--")
    axes[1].text(8, 77, "OSF limit: wear × torque = 11,000 (type L)", color=INK,
                 fontsize=FS - 2.5, va="top",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    axes[1].axvspan(200, 240, color=GRID, alpha=0.9, lw=0, zorder=0)
    axes[1].text(220, 2, "TWF\n200–240", ha="center", color=INK_2, fontsize=FS - 3)
    axes[1].set_title("Overstrain and tool-wear failures")
    axes[0].legend(loc="upper right", markerscale=2.2, handletextpad=0.2)
    save(fig, "s02_failure_physics.png")


# ── 3. ROC-AUC vs PR-AUC dumbbell ─────────────────────────────────────

def roc_vs_pr(metrics, y_test):
    m = metrics.sort_values("PR-AUC")
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    yy = np.arange(len(m))
    for i, (name, r) in enumerate(m.iterrows()):
        ax.plot([r["PR-AUC"], r["ROC-AUC"]], [i, i], color=GRID, lw=3,
                solid_capstyle="round", zorder=1)
        ax.scatter(r["PR-AUC"], i, s=70, color=style.color(name), zorder=3,
                   edgecolors="white", linewidths=1)
        ax.scatter(r["ROC-AUC"], i, s=60, facecolors="white", edgecolors=INK,
                   linewidths=1.6, zorder=3)
    ax.set_yticks(yy, [label(n) for n in m.index])
    ax.axvline(y_test.mean(), color=INK_2, lw=1, ls="--")
    ax.text(y_test.mean() + 0.012, len(m) - 0.4, "random PR-AUC\n= 0.034",
            fontsize=FS - 3, color=INK_2, va="top")
    lo, hi = m["ROC-AUC"].min(), m["ROC-AUC"].max()
    ax.axvspan(lo, hi, color="#EEF0F4", lw=0, zorder=0)
    ax.set_xlim(0, 1.02)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test-set score")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.6, ms=8,
               label=f"ROC-AUC: {lo:.2f}–{hi:.2f}"),
        Line2D([], [], marker="o", ls="", color=INK_2, ms=8,
               label=f"PR-AUC: {m['PR-AUC'].min():.2f}–{m['PR-AUC'].max():.2f}"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2,
        handletextpad=0.2, columnspacing=1.0)
    save(fig, "s03_roc_vs_pr.png")


# ── 4. Ranking with bootstrap CIs and Holm significance ──────────────

def ranking(sig):
    s = sig.sort_values("pr_auc")
    best = sig.sort_values("pr_auc").iloc[-1]["model"]
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for i, (_, r) in enumerate(s.iterrows()):
        c = style.color(r["model"])
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, lw=3, alpha=0.35,
                solid_capstyle="round")
        ax.scatter(r["pr_auc"], i, s=80, color=c, zorder=3, edgecolors="white",
                   linewidths=1)
        ax.text(r["ci_high"] + 0.02, i, f"{r['pr_auc']:.3f}", va="center",
                color=INK, fontweight="bold" if r["model"] == best else None)
        if r["model"] == best:
            tag = "best"
        elif r["p_holm"] >= 0.05:
            tag = f"tied (p = {r['p_holm']:.2f})"
        else:
            tag = f"lower (p = {r['p_holm']:.3f})" if r["p_holm"] >= 0.001 \
                else "lower (p < 0.001)"
        ax.text(1.17, i, tag, va="center", ha="left", fontsize=FS - 2.5,
                color=INK if (r["model"] == best or r["p_holm"] >= 0.05) else INK_2,
                fontweight="bold" if r["p_holm"] >= 0.05 or r["model"] == best
                else None, clip_on=False)
    ax.set_yticks(range(len(s)), [label(m) for m in s["model"]])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test PR-AUC with bootstrap 95% CI (2,000 resamples)")
    ax.text(1.17, len(s) - 0.2, "vs XGBoost (Holm)", fontsize=FS - 2.5,
            color=INK_2, clip_on=False, va="bottom")
    ax.legend(handles=family_handles(), loc="upper center", fontsize=FS - 3,
              handlelength=1, handleheight=1, ncol=4, columnspacing=0.8,
              bbox_to_anchor=(0.6, -0.17))
    save(fig, "s04_ranking_ci.png")


# ── 5. Confusion matrices of the two boosted models ───────────────────

def confusion_top(metrics, probas, thresholds, y_test,
                  models=("XGBoost", "GradientBoosting")):
    fig, axes = plt.subplots(1, len(models), figsize=(8.2, 3.7),
                             gridspec_kw={"wspace": 0.35})
    y = np.asarray(y_test)
    cells = [["Correct\nno-alarm", "False\nalarm"], ["Missed\nfailure", "Caught\nfailure"]]
    for ax, name in zip(axes, models):
        tau = thresholds[name]
        cm = confusion_matrix(y, (probas[name] >= tau).astype(int), labels=[0, 1])
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap=SEQ_BLUE, vmin=0, vmax=1.15)
        for i in range(2):
            for j in range(2):
                tc = style.text_on(SEQ_BLUE(rate[i, j] / 1.15))
                ax.text(j, i - 0.13, f"{cm[i, j]:,}", ha="center", va="center",
                        fontsize=FS + 7, fontweight="bold", color=tc)
                ax.text(j, i + 0.25, cells[i][j], ha="center", va="center",
                        fontsize=FS - 3.5, color=tc, linespacing=1.0)
        ax.set_xticks([0, 1], ["Normal", "Failure"])
        ax.set_yticks([0, 1], ["Normal", "Failure"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.axhline(0.5, color="white", lw=3)
        ax.axvline(0.5, color="white", lw=3)
        rec = cm[1, 1] / cm[1].sum()
        prec = cm[1, 1] / cm[:, 1].sum()
        ax.set_title(f"{label(name)}\nrecall {rec:.0%} · precision {prec:.0%}",
                     loc="center", fontsize=FS)
    save(fig, "s05_confusion_boosted.png")


# ── 6. Ablation: change vs scaling only ───────────────────────────────

def ablation(mean, std, order):
    mean = mean.T.loc[order]  # models x configs
    base = mean["baseline"]
    cols = ["interactions", "PCA_only", "interactions+PCA"]
    names = ["+ Interactions", "+ PCA", "+ Both"]
    delta = mean[cols].sub(base, axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    lim = 0.25
    im = ax.imshow(delta.to_numpy(), cmap=DIV_BLUE_RED.reversed(), vmin=-lim,
                   vmax=lim, aspect="auto")
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            v = delta.iloc[i, j]
            rgba = DIV_BLUE_RED.reversed()((np.clip(v, -lim, lim) + lim) / (2 * lim))
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=FS - 2,
                    color=style.text_on(rgba))
    ax.set_xticks(range(3), names)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(delta)), [f"{label(m)}  ({base[m]:.2f})"
                                      for m in delta.index])
    for k in range(1, 3):
        ax.axvline(k - 0.5, color="white", lw=3)
    for k in range(1, len(delta)):
        ax.axhline(k - 0.5, color="white", lw=2)
    for lab, m in zip(ax.get_yticklabels(), delta.index):
        lab.set_color(INK)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Δ CV PR-AUC vs scaling only")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=FS - 3)
    ax.text(-0.02, 1.0, "Model  (scaling only)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=FS - 2.5, color=INK_2)
    save(fig, "s06_ablation_delta.png")


# ── 7. SMOTE vs class weighting ───────────────────────────────────────

def smote(sm):
    sm = sm.iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for i, (_, r) in enumerate(sm.iterrows()):
        for v, sd, off, col, mk in [
                (r["class_weight_CV"], r["class_weight_CV_std"], 0.13, INK, "o"),
                (r["SMOTE_CV"], r["SMOTE_CV_std"], -0.13, ACCENT, "D")]:
            ax.plot([v - sd, v + sd], [i + off] * 2, color=col, lw=2, alpha=0.3,
                    solid_capstyle="round")
            ax.scatter(v, i + off, color=col, marker=mk, s=55, zorder=3,
                       edgecolors="white", linewidths=1)
    ax.set_yticks(range(len(sm)), [label(m) for m in sm["model"]])
    ax.set_xlim(0.38, 0.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("CV PR-AUC (mean ± std over 5 folds)")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=INK, ms=8, label="Class weighting"),
        Line2D([], [], marker="D", ls="", color=ACCENT, ms=7, label="SMOTE")],
        loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.2)
    save(fig, "s07_smote.png")


# ── 8. L1 path ────────────────────────────────────────────────────────

def l1_path(coef, summ):
    Cs = coef.index.to_numpy()
    sel = summ.loc[summ["cv_selected"], "C"].iloc[0]
    top = coef.iloc[-1].abs().sort_values(ascending=False).index[:5]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5),
                             gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.25})
    pal = ["#0E3D7E", "#338CED", "#00A383", "#D4A20A", "#D9621F"]
    for col in coef.columns:
        if col not in top:
            axes[0].plot(Cs, coef[col], color=MUTED, lw=0.9)
    for c, col in zip(pal, top):
        axes[0].plot(Cs, coef[col], color=c, lw=2.2, label=col.replace(" [", " ["))
    axes[0].set_ylabel("Coefficient (log-odds / SD)")
    axes[0].axhline(0, color=INK_2, lw=0.7)
    axes[0].legend(fontsize=FS - 4, loc="upper center", ncol=2,
                   bbox_to_anchor=(0.5, -0.24), handlelength=1.2,
                   labelspacing=0.25, columnspacing=1.0)
    axes[0].set_title("Coefficients along the L1 path")
    axes[1].plot(summ["C"], summ["n_nonzero"], "o-", color="#1B64BE", ms=5)
    nfeat = int(summ["n_features"].iloc[0])
    axes[1].axhline(nfeat, color=INK_2, ls=":", lw=1)
    axes[1].set_ylim(0, nfeat + 3)
    axes[1].set_ylabel("Non-zero coefficients")
    axes[1].set_title(f"Sparsity (of {nfeat} features)")
    nsel = int(summ.loc[summ["cv_selected"], "n_nonzero"].iloc[0])
    axes[1].annotate(f"{nsel} of {nfeat} at C = {sel:g}", xy=(sel, nsel),
                     xytext=(sel * 2.5, 6), color=ACCENT,
                     fontsize=FS - 2, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2))
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(sel, color=ACCENT, ls="--", lw=1.3)
        ax.set_xlabel("C (inverse regularisation, log scale)")
    save(fig, "s08_l1_path.png")


# ── 9. Recall by failure mode ─────────────────────────────────────────

def recall_by_mode(err):
    modes = [m for m in ["TWF", "HDF", "PWF", "OSF", "no_flag"]
             if int(err[f"n_{m}"].iloc[0]) > 0]
    df = err.set_index("model")
    rec = df[[f"recall_{m}" for m in modes]].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    ax.imshow(rec, cmap=SEQ_BLUE, vmin=0, vmax=1.05, aspect="auto")
    for i, name in enumerate(df.index):
        for j, m in enumerate(modes):
            n = int(df.loc[name, f"n_{m}"])
            hit = n - int(df.loc[name, f"fn_{m}"])
            tc = style.text_on(SEQ_BLUE(rec[i, j] / 1.05))
            ax.text(j, i, f"{hit}/{n}", ha="center", va="center",
                    fontsize=FS - 2, color=tc)
    ax.set_xticks(range(len(modes)),
                  [f"{m.replace('no_flag', 'No flag')}" for m in modes])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(df)), [label(m) for m in df.index])
    for k in range(1, len(modes)):
        ax.axvline(k - 0.5, color="white", lw=3)
    for k in range(1, len(df)):
        ax.axhline(k - 0.5, color="white", lw=2)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, len(df), fill=False,
                               edgecolor=ACCENT, lw=2.5, clip_on=False))
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=SEQ_BLUE, norm=plt.Normalize(0, 1.05))
    cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Recall (failures caught / failures)")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=FS - 3)
    save(fig, "s09_recall_by_mode.png")


# ── 10. Importance by family ──────────────────────────────────────────

def importance_family(perm):
    variables = (perm.groupby("variable")["importance_normalised"].mean()
                 .sort_values(ascending=False).index.tolist())
    fams = [f for f in FAMILY_COLORS if f in set(perm["family"])]
    width = 0.8 / len(fams)
    x = np.arange(len(variables))
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for k, fam in enumerate(fams):
        sub = perm[perm["family"] == fam]
        means = sub.groupby("variable")["importance_normalised"].mean().reindex(variables)
        off = (k - (len(fams) - 1) / 2) * width
        ax.bar(x + off, means, width * 0.9, color=FAMILY_COLORS[fam], label=fam)
        for _, g in sub.groupby("model"):
            v = g.set_index("variable")["importance_normalised"].reindex(variables)
            ax.scatter(x + off, v, color=INK, s=10, zorder=3, edgecolors="white",
                       linewidths=0.4)
    short = {"Air temperature [K]": "Air temp.", "Process temperature [K]": "Process temp.",
             "Rotational speed [rpm]": "Speed", "Torque [Nm]": "Torque",
             "Tool wear [min]": "Tool wear", "Type": "Type"}
    ax.set_xticks(x, [short.get(v, v) for v in variables])
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_ylabel("Share of PR-AUC drop")
    ax.scatter([], [], color=INK, s=10, label="Individual model")
    ax.legend(loc="upper right", fontsize=FS - 3, ncol=1, handlelength=1)
    save(fig, "s10_importance_family.png")


# ── 11. Threshold trade-off of the best model ─────────────────────────

def threshold(probas, thresholds, y_test, name="XGBoost"):
    p = probas[name]
    y = np.asarray(y_test)
    ts = np.linspace(0.01, 0.99, 197)
    P, R, F = [], [], []
    for t in ts:
        yp = p >= t
        tp = (yp & (y == 1)).sum()
        prec = tp / max(yp.sum(), 1)
        rec = tp / (y == 1).sum()
        P.append(prec), R.append(rec), F.append(2 * prec * rec / max(prec + rec, 1e-12))
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(ts, P, color="#2A6FC9", lw=2, label="Precision")
    ax.plot(ts, R, color="#00A383", lw=2, label="Recall")
    ax.plot(ts, F, color=INK, lw=2.8, label="F1")
    tau = thresholds[name]
    ax.axvline(tau, color=ACCENT, ls="--", lw=1.5)
    ax.axvline(0.5, color=INK_2, ls=":", lw=1)
    ax.text(tau, 1.04, f"chosen on CV\n{tau:.2f}", color=ACCENT, ha="center",
            va="bottom", fontsize=FS - 3, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(f"Decision threshold ({label(name)} probability)")
    ax.set_ylabel("Test-set score")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)
    save(fig, "s11_threshold.png")


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    args = ap.parse_args(argv)
    config.set_out_dir(args.out_dir)
    out = config.OUT_DIR
    OUT = out / "slide_figures"
    setup()

    state = joblib.load(out / "_state.joblib")
    df_raw = load_raw()
    df = clean(df_raw)
    y_test = df.loc[state["test_index"], TARGET]
    metrics, probas, thr = state["metrics_df"], state["probas"], state["thresholds"]

    class_balance(df, df_raw)
    failure_physics(df)
    roc_vs_pr(metrics, y_test)
    ranking(pd.read_csv(out / "significance.csv"))
    confusion_top(metrics, probas, thr, y_test)
    if (out / "ablation_results.csv").exists():
        ablation(pd.read_csv(out / "ablation_results.csv", index_col=0),
                 pd.read_csv(out / "ablation_results_std.csv", index_col=0),
                 list(metrics.index))
    if (out / "smote_comparison.csv").exists():
        smote(pd.read_csv(out / "smote_comparison.csv"))
    tab = out / "tables"
    l1_path(pd.read_csv(tab / "l1_path_coefficients.csv", index_col=0),
            pd.read_csv(tab / "l1_path.csv"))
    recall_by_mode(pd.read_csv(tab / "error_by_failure_mode.csv"))
    importance_family(pd.read_csv(tab / "permutation_raw.csv"))
    threshold(probas, thr, y_test)


if __name__ == "__main__":
    main()
