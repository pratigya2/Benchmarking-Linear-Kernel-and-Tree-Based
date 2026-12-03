"""Regenerate every figure in <out-dir>/figures from a finished run.

Uses the saved state (<out-dir>/_state.joblib) and the CSVs written by
main.py, so no model is retuned. Useful after changing src/plots.py or
src/style.py. The post-hoc analyses are rerun as in analyze.py.

Usage:
    python tools/replot.py               # uses outputs/
    python tools/replot.py --out-dir DIR
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

import joblib
import pandas as pd

from src import config, plots
from src.config import TARGET
from src.data import load_raw, clean
from src.analysis import (pca_variance_analysis, logreg_coefficients,
                          permutation_analysis, shap_analysis)
from src.post_analyses import run_all, score_only_models


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", default=str(config.OUT_DIR))
    parser.add_argument("--skip-post", action="store_true",
                        help="skip the post-hoc analyses (figures 01b, 09b, 12b-21)")
    args = parser.parse_args(argv)
    config.set_out_dir(args.out_dir)
    out = config.OUT_DIR

    state = joblib.load(out / "_state.joblib")
    df_raw = load_raw()
    df = clean(df_raw)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    tr, te = state["train_index"], state["test_index"]
    X_train, X_test, y_train, y_test = X.loc[tr], X.loc[te], y.loc[tr], y.loc[te]

    metrics_df, probas = state["metrics_df"], state["probas"]
    thresholds, estimators = state["thresholds"], state["estimators"]
    best = metrics_df.index[0]
    score_only = score_only_models(state)

    print("EDA ...")
    plots.plot_class_distribution(df, df_raw)
    plots.plot_feature_distributions(df)
    plots.plot_correlation_heatmap(df)
    plots.plot_pairwise_scatter(df)
    pca_model, cumvar, n95, _ = pca_variance_analysis(X_train)
    plots.plot_pca_variance(pca_model, cumvar, n95)

    abl = out / "ablation_results.csv"
    if abl.exists():
        print("Ablation ...")
        plots.plot_ablation_heatmap(
            pd.read_csv(abl, index_col=0),
            pd.read_csv(out / "ablation_results_std.csv", index_col=0))

    print("Evaluation ...")
    plots.plot_pr_curves(metrics_df, probas, y_test)
    plots.plot_roc_curves(metrics_df, probas, y_test)
    plots.plot_confusion_matrices(metrics_df, probas, thresholds, y_test)
    plots.plot_threshold_tradeoff(best, probas, thresholds, y_test,
                                  score_only=score_only)
    plots.plot_calibration(probas, y_test, score_only=score_only)
    plots.plot_logreg_coefficients(logreg_coefficients(estimators["LogReg_L2"]))
    plots.plot_permutation_importance(
        permutation_analysis(estimators[best], X_test, y_test), best)
    if not state.get("fast_mode"):
        shap_values, X_shap = shap_analysis(estimators[best], X_test)
        if shap_values is not None:
            plots.plot_shap(shap_values, X_shap, best)
    plots.plot_model_ranking(metrics_df, y_test)

    if not args.skip_post:
        print("Post-hoc analyses ...")
        run_all(state, X_train, X_test, y_train, y_test,
                fast=bool(state.get("fast_mode")))
    print(f"Figures: {len(list(config.FIG_DIR.glob('*.png')))} PNGs in {config.FIG_DIR}")


if __name__ == "__main__":
    main()
