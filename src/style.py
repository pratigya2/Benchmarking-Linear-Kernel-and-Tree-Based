"""Shared visual style for every figure (report figures and slide figures).

One place defines the colours, display names and matplotlib defaults, so all
figures read as one system:

- Model families get a fixed categorical colour (checked for colour-vision
  deficiency: every pair keeps an OKLab distance >= 9 under protanopia,
  deuteranopia and tritanopia simulation).
- Text always uses the ink colours, never a series colour.
- Sequential heatmaps use a single blue ramp; signed quantities use a
  blue <-> red diverging ramp with a grey midpoint.
"""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# ── Ink and surfaces ──────────────────────────────────────────────────
INK = "#14213D"          # primary text (deck navy)
INK_2 = "#4A5568"        # secondary text: ticks, axis titles, legends
GRID = "#E4E3DF"         # hairline grid
AXIS = "#B6B5B2"         # baseline / axis line
MUTED = "#C9CDD4"        # de-emphasised series
SURFACE = "#FFFFFF"
ACCENT = "#B4501C"       # deck accent (burnt orange), for highlights only

# ── Categorical: model families (fixed order, never cycled) ───────────
FAMILY_COLORS = {
    "Linear": "#2A6FC9",                   # blue
    "Kernel / instance-based": "#00A383",  # aqua
    "Probabilistic": "#D4A20A",            # gold
    "Tree-based": "#D9621F",               # orange
}

MODEL_FAMILIES = {
    "LogReg_L2": "Linear", "LogReg_L1": "Linear",
    "LogReg_ElasticNet": "Linear", "LinearSVM": "Linear",
    "RBF_SVM": "Kernel / instance-based", "KNN": "Kernel / instance-based",
    "GaussianNB": "Probabilistic",
    "DecisionTree": "Tree-based", "RandomForest": "Tree-based",
    "GradientBoosting": "Tree-based", "XGBoost": "Tree-based",
}

MODEL_LABELS = {
    "LogReg_L2": "LogReg L2", "LogReg_L1": "LogReg L1",
    "LogReg_ElasticNet": "LogReg ElasticNet", "LinearSVM": "Linear SVM",
    "RBF_SVM": "RBF SVM", "KNN": "k-NN", "GaussianNB": "Gaussian NB",
    "DecisionTree": "Decision tree", "RandomForest": "Random forest",
    "GradientBoosting": "Gradient boosting", "XGBoost": "XGBoost",
}

# Two classes (normal vs failure), used in EDA plots
CLASS_COLORS = {0: "#8A9BB5", 1: "#D9621F"}
CLASS_LABELS = {0: "Normal", 1: "Failure"}

# ── Ramps ─────────────────────────────────────────────────────────────
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#F4F8FD", "#CCE3FD", "#84B9F3", "#338CED", "#1B64BE",
                 "#0E3D7E"])
DIV_BLUE_RED = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1B64BE", "#84B9F3", "#EFEFEF", "#F19A8F", "#C0392B"])
# Recall-style 0..1 scores where low is bad: one hue, light (bad) -> dark
SEQ_SCORE = SEQ_BLUE


def label(model):
    return MODEL_LABELS.get(model, model)


def family(model):
    return MODEL_FAMILIES.get(model, "Other")


def color(model):
    return FAMILY_COLORS.get(family(model), MUTED)


def text_on(rgba):
    """White or ink text for a cell of the given fill colour."""
    r, g, b = rgba[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.5 else INK


def apply(scale=1.0):
    """Set matplotlib defaults. ``scale`` enlarges every font (slides use ~1.5)."""
    base = 10 * scale
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Helvetica Neue", "Helvetica",
                            "Arial", "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base * 1.15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10 * scale,
        "axes.titlecolor": INK,
        "axes.labelsize": base,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": base * 0.9,
        "ytick.labelsize": base * 0.9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5 * scale,
        "ytick.major.pad": 5 * scale,
        "legend.fontsize": base * 0.85,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.titlesize": base * 1.3,
        "figure.titleweight": "bold",
        "text.color": INK,
        "lines.linewidth": 2,
        "patch.linewidth": 0,
        "image.cmap": "seq_blue",
    })
    try:
        mpl.colormaps.register(SEQ_BLUE)
    except ValueError:
        pass
