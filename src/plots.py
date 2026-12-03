import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix
from sklearn.calibration import calibration_curve

from . import config
from . import style
from .config import TARGET, NUM_FEATURES, PHYSICS_PAIRS
from .style import (INK, INK_2, GRID, AXIS, MUTED, ACCENT, FAMILY_COLORS,
                    CLASS_COLORS, CLASS_LABELS, SEQ_BLUE, DIV_BLUE_RED, label)

style.apply()

DPI = 300
SAVE_KW = dict(dpi=DPI, bbox_inches="tight", pad_inches=0.15)


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name, **SAVE_KW)
    plt.close(fig)


def _family_legend(ax, families=None, **kw):
    fams = families or list(FAMILY_COLORS)
    handles = [Patch(facecolor=FAMILY_COLORS[f], label=f) for f in fams]
    return ax.legend(handles=handles, title="Model family", **kw)


def _short(feat):
    return feat.split(" [")[0]


def _bar_labels(ax, bars, fmt="{:.3f}", pad=0.006, inside=False, fontsize=None):
    for b in bars:
        w = b.get_width()
        ax.text(w + pad, b.get_y() + b.get_height() / 2, fmt.format(w),
                va="center", ha="left", color=INK, fontsize=fontsize)


def plot_class_distribution(df_clean, df_raw):
    y = df_clean[TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2),
                             gridspec_kw={"wspace": 0.3})

    counts = y.value_counts().sort_index()
    bars = axes[0].bar([CLASS_LABELS[0], CLASS_LABELS[1]], counts.values,
                       color=[CLASS_COLORS[0], CLASS_COLORS[1]], width=0.6)
    for b, v in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + counts.max() * 0.02,
                     f"{v:,}  ({v / counts.sum():.1%})", ha="center",
                     va="bottom", fontweight="bold", color=INK)
    axes[0].set_ylim(0, counts.max() * 1.15)
    axes[0].set_ylabel("Number of records")
    axes[0].set_title("Target class distribution")
    axes[0].grid(axis="x", visible=False)

    tf = df_raw.groupby("Type")[TARGET].agg(["sum", "count"]).reindex(["L", "M", "H"])
    tf["rate"] = tf["sum"] / tf["count"]
    names = {"L": "L (low)", "M": "M (medium)", "H": "H (high)"}
    bars = axes[1].bar([names[t] for t in tf.index], tf["rate"],
                       color=CLASS_COLORS[1], width=0.6)
    for b, (_, row) in zip(bars, tf.iterrows()):
        axes[1].text(b.get_x() + b.get_width() / 2,
                     row["rate"] + tf["rate"].max() * 0.03,
                     f'{row["rate"]:.1%}\n{int(row["sum"])} of {int(row["count"]):,}',
                     ha="center", va="bottom", color=INK)
    axes[1].set_ylim(0, tf["rate"].max() * 1.35)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    axes[1].set_ylabel("Failure rate")
    axes[1].set_xlabel("Product quality type")
    axes[1].set_title("Failure rate by product type")
    axes[1].grid(axis="x", visible=False)
    _save(fig, "01_class_distribution.png")


def plot_feature_distributions(df_clean):
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, feat in enumerate(NUM_FEATURES):
        for lab in (0, 1):
            subset = df_clean[df_clean[TARGET] == lab][feat]
            axes[i].hist(subset, bins=40, alpha=0.55 if lab == 0 else 0.7,
                         color=CLASS_COLORS[lab], label=CLASS_LABELS[lab],
                         density=True)
        axes[i].set_title(_short(feat))
        axes[i].set_xlabel(feat)
        axes[i].set_yticks([])
        axes[i].grid(False)
    axes[0].set_ylabel("Density (per class)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Feature distributions by class", x=0.01, ha="left", y=1.03)
    plt.tight_layout()
    _save(fig, "02_feature_distributions.png")


def plot_correlation_heatmap(df_clean):
    fig, ax = plt.subplots(figsize=(8, 6.4))
    corr = df_clean[NUM_FEATURES + [TARGET]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    short = [_short(c) for c in corr.columns]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIV_BLUE_RED, center=0,
                vmin=-1, vmax=1, mask=mask, ax=ax, square=True,
                linewidths=2, linecolor="white",
                xticklabels=short, yticklabels=short,
                cbar_kws={"label": "Pearson r", "shrink": 0.8})
    ax.set_title("Pearson correlation matrix")
    ax.grid(False)
    plt.tight_layout()
    _save(fig, "03_correlation_heatmap.png")


def plot_pairwise_scatter(df_clean):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for i, (x, y_col) in enumerate(PHYSICS_PAIRS):
        for lab, zo in [(0, 1), (1, 2)]:
            m = df_clean[TARGET] == lab
            axes[i].scatter(
                df_clean.loc[m, x], df_clean.loc[m, y_col],
                alpha=0.25 if lab == 0 else 0.85, s=4 if lab == 0 else 16,
                color=CLASS_COLORS[lab], zorder=zo, linewidths=0,
                label=CLASS_LABELS[lab])
        axes[i].set_xlabel(x)
        axes[i].set_ylabel(y_col)
        axes[i].set_title(f"{_short(y_col)} vs {_short(x).lower()}")
    axes[0].legend(markerscale=2.5, loc="upper right")
    fig.suptitle("Failures concentrate on the physical rule boundaries",
                 x=0.01, ha="left", y=1.03)
    plt.tight_layout()
    _save(fig, "04_pairwise_scatter.png")


def plot_pca_variance(pca_model, cumvar, n95):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    k = np.arange(1, len(cumvar) + 1)
    ax.bar(k, pca_model.explained_variance_ratio_, color="#84B9F3",
           label="Individual component")
    ax.step(k, cumvar, where="mid", color="#1B64BE", linewidth=2,
            label="Cumulative")
    ax.axhline(0.95, ls="--", color=INK_2, lw=1, label="95% of variance")
    ax.axvline(n95, ls=":", color=ACCENT, lw=1.5,
               label=f"{n95} components reach 95%")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax.set_title("PCA variance analysis (27 features after interactions)")
    ax.legend(loc="center right")
    plt.tight_layout()
    _save(fig, "05_pca_variance.png")


def plot_ablation_heatmap(pivot_df, std_df=None):
    """Models (rows) x preprocessing configs (columns), mean +/- std CV PR-AUC."""
    mean = pivot_df.T
    if std_df is not None:
        std = std_df.T.loc[mean.index, mean.columns]
        labels = mean.map(lambda v: f"{v:.3f}") + "\n±" + std.map(lambda v: f"{v:.3f}")
    else:
        labels = mean.map(lambda v: f"{v:.3f}")
    nice_cols = {"baseline": "Scaling only", "interactions": "+ Interactions",
                 "PCA_only": "+ PCA", "interactions+PCA": "+ Interactions\n+ PCA"}
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(mean) + 1.8))
    sns.heatmap(mean, annot=labels.to_numpy(), fmt="", cmap=SEQ_BLUE, ax=ax,
                vmin=0, vmax=1, linewidths=2, linecolor="white",
                cbar_kws={"label": "Mean CV PR-AUC"}, annot_kws={"fontsize": 8.5},
                yticklabels=[label(m) for m in mean.index],
                xticklabels=[nice_cols.get(c, c) for c in mean.columns])
    ax.set_title("Ablation: CV PR-AUC by preprocessing (mean ± std over 5 folds)")
    ax.set_xlabel("Preprocessing configuration")
    ax.set_ylabel("")
    ax.grid(False)
    plt.tight_layout()
    _save(fig, "06_ablation_heatmap.png")


def _curve_style(rank, name):
    """Top three models: thick family colour; the rest: thin and muted."""
    if rank < 3:
        return dict(color=style.color(name), lw=2.4, alpha=1.0, zorder=3,
                    ls=["-", "--", ":"][rank])
    return dict(color=style.color(name), lw=1.0, alpha=0.45, zorder=2)


def plot_pr_curves(metrics_df, probas, y_test):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for rank, name in enumerate(metrics_df.index):
        if name not in probas:
            continue
        prec, rec, _ = precision_recall_curve(y_test, probas[name])
        ap = metrics_df.loc[name, "PR-AUC"]
        ax.plot(rec, prec, label=f"{label(name)}  (AP {ap:.3f})",
                drawstyle="steps-post", **_curve_style(rank, name))
    ax.axhline(y_test.mean(), ls="--", color=INK_2, lw=1,
               label=f"Random baseline ({y_test.mean():.3f})")
    ax.set_xlabel("Recall (share of failures detected)")
    ax.set_ylabel("Precision (share of alarms that are failures)")
    ax.set_title("Precision-recall curves on the test set")
    ax.legend(fontsize=8, loc="lower left", ncol=1)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()
    _save(fig, "07_pr_curves.png")


def plot_roc_curves(metrics_df, probas, y_test):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    order = metrics_df.sort_values("ROC-AUC", ascending=False).index
    for rank, name in enumerate(order):
        if name not in probas:
            continue
        fpr, tpr, _ = roc_curve(y_test, probas[name])
        auc_val = metrics_df.loc[name, "ROC-AUC"]
        ax.plot(fpr, tpr, label=f"{label(name)}  (AUC {auc_val:.3f})",
                **_curve_style(rank, name))
    ax.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    _save(fig, "08_roc_curves.png")


def _confusion_cell_plot(ax, cm, title):
    rate = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(rate, cmap=SEQ_BLUE, vmin=0, vmax=1)
    names = [["True negative", "False alarm"], ["Missed failure", "Detected"]]
    for i in range(2):
        for j in range(2):
            rgba = SEQ_BLUE(rate[i, j])
            ax.text(j, i - 0.12, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=15, fontweight="bold", color=style.text_on(rgba))
            ax.text(j, i + 0.2, f"{names[i][j]}\n{rate[i, j]:.1%} of row",
                    ha="center", va="center", fontsize=8,
                    color=style.text_on(rgba))
    ax.set_xticks([0, 1], ["Normal", "Failure"])
    ax.set_yticks([0, 1], ["Normal", "Failure"], rotation=90, va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10)


def plot_confusion_matrices(metrics_df, probas, thresholds, y_test, top_n=4):
    names = [n for n in metrics_df.index[:top_n]]
    fig, axes = plt.subplots(1, top_n, figsize=(4.4 * top_n, 4.2))
    for i, name in enumerate(names):
        p = probas.get(name, np.zeros(len(y_test)))
        tau = thresholds.get(name, 0.5)
        cm = confusion_matrix(y_test, (p >= tau).astype(int), labels=[0, 1])
        _confusion_cell_plot(axes[i], cm, label(name))
    fig.suptitle("Confusion matrices of the top models (test set, CV-selected "
                 "threshold)", x=0.01, ha="left", y=1.03)
    plt.tight_layout()
    _save(fig, "09_confusion_matrices.png")


def plot_threshold_tradeoff(best_name, probas, thresholds, y_test,
                            score_only=()):
    if best_name not in probas:
        return
    if best_name in score_only:
        print(f"Threshold trade-off plot skipped: {best_name} outputs "
              f"decision_function scores, not probabilities in [0, 1].")
        return
    proba = probas[best_name]
    threshs = np.linspace(0.01, 0.99, 200)
    f1s, precs, recs = [], [], []
    for t in threshs:
        yp = (proba >= t).astype(int)
        tp = ((yp == 1) & (y_test == 1)).sum()
        fp = ((yp == 1) & (y_test == 0)).sum()
        fn = ((yp == 0) & (y_test == 1)).sum()
        p = tp / (tp + fp + 1e-12)
        r = tp / (tp + fn + 1e-12)
        f1s.append(2 * p * r / (p + r + 1e-12))
        precs.append(p)
        recs.append(r)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(threshs, precs, label="Precision", color="#2A6FC9", lw=1.8)
    ax.plot(threshs, recs, label="Recall", color="#00A383", lw=1.8)
    ax.plot(threshs, f1s, label="F1", color=INK, lw=2.6)
    bt = thresholds[best_name]
    ax.axvline(bt, ls="--", color=ACCENT, lw=1.5,
               label=f"Threshold chosen on CV ({bt:.3f})")
    ax.set_xlabel("Decision threshold on predicted probability")
    ax.set_ylabel("Score on the test set")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Threshold trade-off: {label(best_name)}")
    ax.legend(loc="lower left")
    plt.tight_layout()
    _save(fig, "10_threshold_tradeoff.png")


def plot_calibration(probas, y_test,
                     models=("LogReg_L2", "RandomForest",
                             "GradientBoosting", "XGBoost"),
                     score_only=()):
    """Reliability diagram. Models in ``score_only`` output decision_function
    scores (not probabilities) and are excluded."""
    excluded = [m for m in score_only if m in probas]
    if excluded:
        print(f"Calibration plot excludes {', '.join(excluded)}: "
              f"decision_function scores are not probabilities.")
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1, label="Perfectly calibrated")
    for k, name in enumerate(m for m in models
                             if m in probas and m not in score_only):
        frac, mean_pred = calibration_curve(
            y_test, probas[name], n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac, marker=markers[k % 4], ms=6, lw=1.8,
                color=style.color(name) if k != 2 else "#8E3A10",
                label=label(name))
    ax.set_xlabel("Mean predicted probability (bin)")
    ax.set_ylabel("Observed failure rate (bin)")
    ax.set_title("Calibration (reliability diagram), test set")
    ax.legend(loc="upper left")
    plt.tight_layout()
    _save(fig, "11_calibration.png")


def _signed_barh(ax, values, names, xlabel):
    colors = [style.DIV_BLUE_RED(0.9) if c > 0 else style.DIV_BLUE_RED(0.1)
              for c in values]
    ax.barh(range(len(values)), values, color=colors, height=0.7)
    ax.set_yticks(range(len(values)), names)
    ax.invert_yaxis()
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.legend(handles=[Patch(color=style.DIV_BLUE_RED(0.9), label="Raises failure risk"),
                       Patch(color=style.DIV_BLUE_RED(0.1), label="Lowers failure risk")],
              loc="lower right")


def plot_logreg_coefficients(coef_df, top_n=15):
    top = coef_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    _signed_barh(ax, top["coef"].values, top["feature"].values,
                 "Coefficient (log-odds per 1 SD of a standardised feature)")
    ax.set_title(f"Logistic regression (L2): top {top_n} coefficients")
    plt.tight_layout()
    _save(fig, "12_logreg_coefficients.png")


def plot_permutation_importance(perm_df, best_name, top_n=15):
    top = perm_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top)), top["importance_mean"].values,
            xerr=top["importance_std"].values, height=0.7,
            color=style.color(best_name),
            error_kw=dict(ecolor=INK_2, lw=1, capsize=3))
    ax.set_yticks(range(len(top)), top["feature"].values)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean decrease in test PR-AUC when the feature is shuffled")
    ax.set_title(f"Permutation importance: {label(best_name)} (test set)")
    plt.tight_layout()
    _save(fig, "13_permutation_importance.png")


def plot_shap(shap_values, X_df, best_name):
    import shap

    fig, _ = plt.subplots(figsize=(10, 7.5))
    shap.summary_plot(shap_values, X_df, max_display=15,
                      show=False, plot_size=None, cmap=DIV_BLUE_RED)
    plt.title(f"SHAP summary: {label(best_name)}")
    plt.tight_layout()
    _save(fig, "14_shap_summary.png")

    fig, _ = plt.subplots(figsize=(10, 5.5))
    shap.summary_plot(shap_values, X_df, max_display=15,
                      plot_type="bar", show=False, plot_size=None,
                      color=style.color(best_name))
    plt.title(f"SHAP mean |value|: {label(best_name)}")
    plt.tight_layout()
    _save(fig, "15_shap_bar.png")


def _ranking_axis(ax, sdf, metric, baseline=None, fontsize=None):
    bars = ax.barh([label(n) for n in sdf.index], sdf[metric],
                   color=[style.color(n) for n in sdf.index], height=0.7)
    _bar_labels(ax, bars, fontsize=fontsize)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.08)
    if baseline is not None:
        ax.axvline(baseline, ls="--", color=INK_2, lw=1)


def plot_model_ranking(metrics_df, y_test):
    plot_df = metrics_df.dropna(subset=["PR-AUC"]).sort_values("PR-AUC")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    _ranking_axis(ax, plot_df, "PR-AUC", baseline=y_test.mean())
    ax.text(y_test.mean() + 0.01, -0.9, f"random baseline {y_test.mean():.3f}",
            color=INK_2, fontsize=8, va="bottom")
    ax.set_xlabel("Test PR-AUC (average precision)")
    ax.set_title("Model ranking by test PR-AUC")
    _family_legend(ax, loc="lower right")
    plt.tight_layout()
    _save(fig, "16_model_ranking.png")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for i, metric in enumerate(["PR-AUC", "ROC-AUC", "Macro-F1"]):
        sdf = metrics_df.dropna(subset=[metric]).sort_values(metric)
        _ranking_axis(axes[i], sdf, metric, fontsize=8)
        axes[i].set_xlabel(metric)
        axes[i].set_title(metric)
    _family_legend(axes[0], loc="lower right", fontsize=8)
    fig.suptitle("Test set: the same models ranked by three metrics",
                 x=0.01, ha="left", y=1.03)
    plt.tight_layout()
    _save(fig, "17_multi_metric_comparison.png")


# ── Phase 3 analyses ──────────────────────────────────────────────────

def plot_failure_modes(noise_df):
    """Failure-mode flag counts split by label, plus label-consistency counts."""
    modes = noise_df[noise_df["group"] == "mode"].set_index("item")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8),
                             gridspec_kw={"width_ratios": [1.4, 1]})

    x = np.arange(len(modes))
    pos, neg = modes["machine_failure_1"], modes["machine_failure_0"]
    axes[0].bar(x, pos, color=CLASS_COLORS[1], width=0.6,
                label="Machine failure = 1")
    axes[0].bar(x, neg, bottom=pos, color=CLASS_COLORS[0], width=0.6,
                label="Machine failure = 0 (label noise)")
    for i, (p, n) in enumerate(zip(pos, neg)):
        axes[0].text(i, p + n + 1.5, f"{p + n}" + (f"\n({n} with label 0)" if n else ""),
                     ha="center", va="bottom", fontsize=8.5, color=INK)
    axes[0].set_xticks(x, modes.index)
    axes[0].grid(axis="x", visible=False)
    axes[0].set_xlabel("Failure mode flag")
    axes[0].set_ylabel("Number of rows")
    axes[0].set_ylim(0, (pos + neg).max() * 1.3)
    n_total = int(noise_df.attrs.get("n_rows", 0))
    axes[0].set_title(f"Failure-mode flags (all {n_total:,} rows)")
    axes[0].legend(loc="upper left")

    cons = noise_df[noise_df["group"] == "consistency"].set_index("item")
    labels = {
        "failure_without_mode_flag": "Failure,\nno mode flag",
        "mode_flag_without_failure": "Mode flag,\nno failure",
        "multiple_mode_flags": "Two or more\nmode flags",
    }
    vals = cons["n_rows"].reindex(list(labels))
    bars = axes[1].bar([labels[k] for k in labels], vals, width=0.6,
                       color=[INK_2, CLASS_COLORS[0], "#84B9F3"])
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.4, str(int(v)),
                     ha="center", va="bottom", fontweight="bold", color=INK)
    axes[1].grid(axis="x", visible=False)
    axes[1].set_ylabel("Number of rows")
    axes[1].set_ylim(0, vals.max() * 1.25)
    axes[1].set_title("Consistency between target and flags")

    rnf = int(modes.loc["RNF", "n_rows"])
    fig.text(0.01, -0.03,
             f"Note: the UCI documentation lists RNF as occurring 5 times; "
             f"this CSV contains {rnf} RNF flags.", fontsize=8, style="italic",
             color=INK_2)
    plt.tight_layout()
    _save(fig, "01b_failure_modes.png")


def plot_logreg_coef_comparison(coef_df):
    """Grouped horizontal bars: L2 / L1 / ElasticNet coefficients."""
    models = list(coef_df.columns)
    shades = {"LogReg_L2": "#0E3D7E", "LogReg_L1": "#338CED",
              "LogReg_ElasticNet": "#9DC8F7"}
    n = len(coef_df)
    y = np.arange(n)
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * n)))
    for i, m in enumerate(models):
        n_zero = int((coef_df[m] == 0).sum())
        ax.barh(y + (i - (len(models) - 1) / 2) * h, coef_df[m], height=h,
                color=shades.get(m, MUTED),
                label=f"{label(m)} ({n_zero} of {n} coefficients exactly 0)")
    ax.set_yticks(y, coef_df.index, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_xlabel("Coefficient (log-odds per 1 SD of a standardised "
                  "feature; per unit for Type dummies)")
    ax.set_title("Logistic regression coefficients at the CV-selected C")
    ax.legend(loc="lower right")
    plt.tight_layout()
    _save(fig, "12b_logreg_coef_comparison.png")


def plot_l1_path(coef_df, summary_df, top_n=6):
    """L1 regularisation path and number of non-zero coefficients vs C."""
    Cs = coef_df.index.to_numpy()
    sel = summary_df.loc[summary_df["cv_selected"], "C"].iloc[0]
    top = coef_df.iloc[-1].abs().sort_values(ascending=False).index[:top_n]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    palette = ["#0E3D7E", "#338CED", "#00A383", "#D4A20A", "#D9621F", "#8E3A10"]
    for col in coef_df.columns:
        if col not in top:
            axes[0].plot(Cs, coef_df[col], color=MUTED, lw=0.8)
    axes[0].plot([], [], color=MUTED, lw=0.8, label="Other features")
    for c, col in zip(palette, top):
        axes[0].plot(Cs, coef_df[col], color=c, lw=2, label=col)
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(sel, color=ACCENT, ls="--", lw=1.3)
        ax.set_xlabel("Inverse regularisation strength C (log scale)")
    axes[0].plot([], [], color=ACCENT, ls="--", label=f"CV-selected C = {sel:g}")
    axes[0].axhline(0, color=INK_2, lw=0.6)
    axes[0].set_ylabel("Coefficient (log-odds per 1 SD)")
    axes[0].set_title("L1 logistic regression path")
    axes[0].legend(fontsize=7.5, loc="upper left")

    axes[1].plot(summary_df["C"], summary_df["n_nonzero"], "o-",
                 color="#1B64BE", ms=5, label="Non-zero coefficients")
    axes[1].axhline(summary_df["n_features"].iloc[0], color=INK_2, ls=":",
                    label=f"All features ({summary_df['n_features'].iloc[0]})")
    axes[1].set_ylabel("Number of non-zero coefficients")
    axes[1].set_title("Sparsity along the L1 path")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    _save(fig, "12c_l1_path.png")


def plot_confusion_all(metrics_df, probas, thresholds, y_test, score_only=()):
    """Confusion matrices of all models at their CV-selected thresholds.

    Cell colour is the row-normalised rate (fraction of the true class);
    the annotation gives the count and that rate.
    """
    names = list(metrics_df.index)
    ncols = 4
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.1 * nrows),
                             layout="constrained")
    axes = axes.ravel()
    y = np.asarray(y_test)
    for ax, name in zip(axes, names):
        tau = thresholds[name]
        cm = confusion_matrix(y, (probas[name] >= tau).astype(int), labels=[0, 1])
        scale = "score" if name in score_only else "prob."
        _confusion_cell_plot(ax, cm, f"{label(name)}  (threshold {tau:.3f} {scale})")
    for ax in axes[len(names):]:
        ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=SEQ_BLUE, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes.tolist(), shrink=0.5, pad=0.02)
    cbar.set_label("Fraction of the actual class (row-normalised)")
    cbar.outline.set_visible(False)
    fig.suptitle("Confusion matrices of all models on the test set at the "
                 "CV-selected threshold (ordered by test PR-AUC)")
    _save(fig, "09b_confusion_all.png")


def plot_recall_by_failure_mode(err_df, modes):
    """Heatmap of recall per failure mode (models x modes)."""
    df = err_df.set_index("model")
    rec = df[[f"recall_{m}" for m in modes]].astype(float)
    rec.columns = modes
    annot = rec.copy().astype(object)
    for m in modes:
        for name in rec.index:
            n = int(df.loc[name, f"n_{m}"])
            hit = n - int(df.loc[name, f"fn_{m}"])
            r = rec.loc[name, m]
            annot.loc[name, m] = "" if n == 0 else f"{r:.2f}\n({hit}/{n})"
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(rec, annot=annot.values, fmt="", cmap=SEQ_BLUE, vmin=0, vmax=1,
                linewidths=2, linecolor="white", ax=ax, annot_kws={"fontsize": 8.5},
                yticklabels=[label(m) for m in rec.index],
                cbar_kws={"label": "Recall (share of that mode's failures detected)"})
    for j, m in enumerate(modes):
        for i, name in enumerate(rec.index):
            if np.isnan(rec.loc[name, m]):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#F2F2F0", lw=0))
                ax.text(j + 0.5, i + 0.5, "n/a", ha="center", va="center",
                        fontsize=8, color=INK_2)
    n_cols = [f"{m.replace('no_flag', 'No flag')}\n(n = {int(df[f'n_{m}'].iloc[0])})"
              for m in modes]
    ax.set_xticklabels(n_cols, rotation=0)
    ax.set_xlabel("Failure mode of the test failures "
                  "(multi-mode rows count in each mode)")
    ax.set_ylabel("")
    ax.grid(False)
    ax.set_title("Recall by failure mode (test set, CV-selected threshold)")
    plt.tight_layout()
    _save(fig, "18_recall_by_failure_mode.png")


def plot_errors_on_physics(raw, preds_by_model, osf_limits, pwf_band):
    """Test set on the OSF and PWF rule planes, one row per model.

    raw: raw test rows (features + target). preds_by_model: {name: 0/1}.
    """
    y = raw[TARGET].to_numpy()
    wear = raw["Tool wear [min]"].to_numpy()
    torque = raw["Torque [Nm]"].to_numpy()
    speed = raw["Rotational speed [rpm]"].to_numpy()
    names = list(preds_by_model)
    fig, axes = plt.subplots(len(names), 2, figsize=(14, 6.6 * len(names)),
                             squeeze=False)
    styles = [
        ("TN", dict(c="#D5D9E0", s=6, marker=".", label="Normal, predicted normal")),
        ("FP", dict(c="#D4A20A", s=30, marker="^", label="False alarm")),
        ("TP", dict(c="#2A6FC9", s=26, marker="o", label="Failure detected")),
        ("FN", dict(c="#C0392B", s=75, marker="X", edgecolors="white",
                    linewidths=0.6, label="Missed failure")),
    ]
    wear_grid = np.linspace(max(wear.min(), 1), wear.max(), 300)
    speed_grid = np.linspace(speed.min(), speed.max(), 300)
    omega = speed_grid * 2 * np.pi / 60
    for row, name in enumerate(names):
        pred = preds_by_model[name]
        groups = {"TN": (y == 0) & (pred == 0), "FP": (y == 0) & (pred == 1),
                  "TP": (y == 1) & (pred == 1), "FN": (y == 1) & (pred == 0)}
        ax_osf, ax_pwf = axes[row]
        for key, kw in styles:
            g = groups[key]
            lab = f"{kw['label']} ({int(g.sum())})"
            ax_osf.scatter(wear[g], torque[g], **{**kw, "label": lab})
            ax_pwf.scatter(speed[g], torque[g], **{**kw, "label": lab})
        for (ptype, limit), ls in zip(osf_limits.items(), ["-", "--", ":"]):
            ax_osf.plot(wear_grid, limit / wear_grid, color=INK, ls=ls, lw=1,
                        label=f"OSF limit, type {ptype}: wear x torque = "
                              f"{limit:,} min·Nm")
        ax_osf.set_xlim(0, wear.max() * 1.03)
        ax_osf.set_ylim(0, torque.max() * 1.05)
        ax_osf.set_xlabel("Tool wear [min]")
        ax_osf.set_ylabel("Torque [Nm]")
        ax_osf.set_title(f"{label(name)}: overstrain plane (OSF rule)")
        ax_osf.legend(fontsize=7.5, loc="upper center", ncol=2,
                      bbox_to_anchor=(0.5, -0.12))

        for p, ls in zip(pwf_band, ["--", "-"]):
            ax_pwf.plot(speed_grid, p / omega, color=INK, ls=ls, lw=1,
                        label=f"PWF band edge: power = {p:,} W")
        ax_pwf.set_ylim(0, torque.max() * 1.05)
        ax_pwf.set_xlabel("Rotational speed [rpm]")
        ax_pwf.set_ylabel("Torque [Nm]")
        ax_pwf.set_title(f"{label(name)}: power plane (PWF rule)")
        ax_pwf.legend(fontsize=7.5, loc="upper center", ncol=2,
                      bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Where the models miss failures: test set on the "
                 "failure-rule planes", x=0.01, ha="left")
    plt.tight_layout()
    _save(fig, "19_errors_on_physics.png")


def plot_importance_by_family(perm_df):
    """Normalised raw-variable permutation importance, grouped by family."""
    variables = (perm_df.groupby("variable")["importance_normalised"].mean()
                 .sort_values(ascending=False).index.tolist())
    families = [f for f in FAMILY_COLORS if f in set(perm_df["family"])]
    width = 0.8 / len(families)
    x = np.arange(len(variables))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for k, fam in enumerate(families):
        sub = perm_df[perm_df["family"] == fam]
        means = sub.groupby("variable")["importance_normalised"].mean().reindex(variables)
        n_models = sub["model"].nunique()
        off = (k - (len(families) - 1) / 2) * width
        ax.bar(x + off, means, width * 0.92, color=FAMILY_COLORS[fam],
               label=f"{fam} (mean of {n_models} model"
                     f"{'s' if n_models > 1 else ''})")
        for _, g in sub.groupby("model"):
            vals = g.set_index("variable")["importance_normalised"].reindex(variables)
            ax.scatter(x + off, vals, color=INK, s=12, zorder=3,
                       edgecolors="white", linewidths=0.5)
    ax.scatter([], [], color=INK, s=12, label="Individual model")
    ax.set_xticks(x, [_short(v) for v in variables])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Original input variable (Type permuted as one variable)")
    ax.set_ylabel("Share of the model's total\nPR-AUC drop")
    ax.set_title("Permutation importance of the raw variables on the test set, "
                 "by model family")
    ax.legend(loc="upper right")
    plt.tight_layout()
    _save(fig, "20_importance_by_family.png")


def plot_importance_agreement(rho, families):
    """Spearman correlation matrix between models' importance rankings."""
    fig, ax = plt.subplots(figsize=(11, 9.5), layout="constrained")
    sns.heatmap(rho, annot=True, fmt=".2f", cmap=DIV_BLUE_RED, vmin=-1, vmax=1,
                square=True, linewidths=2, linecolor="white", ax=ax,
                annot_kws={"fontsize": 8.5},
                xticklabels=[label(m) for m in rho.columns],
                yticklabels=[label(m) for m in rho.index],
                cbar_kws={"label": "Spearman rank correlation", "shrink": 0.8})
    for lab, m in zip(ax.get_xticklabels(), rho.columns):
        lab.set_color(FAMILY_COLORS.get(families.get(m), INK))
    for lab, m in zip(ax.get_yticklabels(), rho.index):
        lab.set_color(FAMILY_COLORS.get(families.get(m), INK))
    fams = [families[m] for m in rho.index]
    for i in range(1, len(fams)):
        if fams[i] != fams[i - 1]:
            ax.axhline(i, color=INK, lw=1.5)
            ax.axvline(i, color=INK, lw=1.5)
    ax.grid(False)
    ax.legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLORS.items()],
              title="Model family (label colour)", fontsize=8, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.suptitle("Agreement of raw-variable importance rankings between "
                 "models (Spearman over the 6 inputs)")
    _save(fig, "21_importance_agreement.png")


def plot_impurity_importance(imp_df, top_n=15):
    """Built-in importances of the tree models, top features per model."""
    models = list(dict.fromkeys(imp_df["model"]))
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, name in zip(axes.ravel(), models):
        sub = imp_df[imp_df["model"] == name].nlargest(top_n, "importance")
        kind = sub["type"].iloc[0]
        ax.barh(range(len(sub)), sub["importance"], color=style.color(name),
                height=0.7)
        ax.set_yticks(range(len(sub)), sub["feature"], fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Normalised {kind} importance (sums to 1)")
        ax.set_title(f"{label(name)}: top {top_n} features")
    fig.suptitle("Built-in (impurity / gain) importance of the tree models, "
                 "computed on the training fit", x=0.01, ha="left")
    plt.tight_layout()
    _save(fig, "13b_gini_importance.png")
