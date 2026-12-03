"""Build the final presentation (PowerPoint) from a finished run.

Every number on the slides and in the speaker notes is read from the run
outputs (test_metrics.csv, significance.csv, ablation/SMOTE CSVs and
outputs/tables/*), and the charts come from tools/slide_figures.py and
outputs/figures, so the deck always matches the run it is built from.

Usage:
    python main.py                    # full run  -> outputs/
    python tools/slide_figures.py     # slide charts -> outputs/slide_figures/
    python tools/build_deck.py [--out FILE.pptx]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

from src import config
from src.style import FAMILY_COLORS, MODEL_FAMILIES, MODEL_LABELS

# ── Design tokens ─────────────────────────────────────────────────────
NAVY, CREAM, CARD = "14213D", "F6F5F1", "FFFFFF"
BORDER, RULE = "DAD6CC", "E4E3DF"
ORANGE, ORANGE_L = "B4501C", "F2A65A"
INK, INK2, MUTED = "14213D", "4A5568", "5F6B7A"
ON_DARK, ON_DARK_2 = "F6F5F1", "BFC8D9"
H, B = "Space Grotesk", "Inter"
W, HGT = 13.333, 7.5
ML = 0.85                       # left / right margin
CW = W - 2 * ML                 # content width
SECTIONS = ["Problem", "Method", "Results", "Conclusions"]

TEAM = ["Giorgio Bianchini", "Pratigya Paudel", "Jacopo Ghinato"]
GIORGIO, PRATIGYA, JACOPO = TEAM


def rgb(h):
    return RGBColor.from_string(h)


# ── Low-level helpers ─────────────────────────────────────────────────

def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def box(slide, x, y, w, h, fill=None, line=None, radius=None, lw=0.75,
        shadow=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shape.adjustments[0] = radius
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(lw)
    else:
        shape.line.fill.background()
    if not shadow:
        sp = shape._element.spPr
        sp.append(sp.makeelement(qn("a:effectLst"), {}))
    shape.text_frame.text = ""
    return shape


def text(slide, x, y, w, h, paras, size=14, color=INK, font=B, bold=False,
         align="l", anchor="t", spacing=1.1, after=0):
    """paras: str | list of paragraphs; a paragraph is str or list of runs;
    a run is str or dict(t=..., b=, c=, s=, f=, i=)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE,
                          "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = [paras]
    for k, para in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER,
                       "r": PP_ALIGN.RIGHT}[align]
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [para] if isinstance(para, (str, dict)) else para
        for r in runs:
            r = {"t": r} if isinstance(r, str) else r
            run = p.add_run()
            run.text = r["t"]
            f = run.font
            f.name = r.get("f", font)
            f.size = Pt(r.get("s", size))
            f.bold = r.get("b", bold)
            f.italic = r.get("i", False)
            f.color.rgb = rgb(r.get("c", color))
    return tb


def bullets(slide, x, y, w, h, items, size=14, color=INK2, dot=ORANGE,
            after=8):
    tb = text(slide, x, y, w, h, [[{"t": "■  ", "c": dot, "s": size - 6},
                                   *(it if isinstance(it, list) else [it])]
                                  for it in items],
              size=size, color=color, after=after, spacing=1.12)
    return tb


def picture(slide, path, x, y, w, h, card=True, pad=0.12):
    """Image fitted (aspect kept) and centred in the box, on a white card."""
    if card:
        box(slide, x, y, w, h, fill=CARD, line=BORDER, radius=0.03)
    iw, ih = Image.open(path).size
    bw, bh = w - 2 * pad, h - 2 * pad
    scale = min(bw / iw, bh / ih)
    pw, ph = iw * scale, ih * scale
    slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2),
                             Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def notes(slide, txt):
    slide.notes_slide.notes_text_frame.text = txt


# ── Slide furniture ───────────────────────────────────────────────────

class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(HGT)
        self.blank = self.prs.slide_layouts[6]
        self.footers = []          # (slide, presenter, dark, appendix)

    def new(self, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        set_bg(s, NAVY if dark else CREAM)
        return s

    def header(self, s, kicker, title, section=None, dark=False):
        text(s, ML, 0.62, 7.5, 0.3, kicker.upper(), size=12, bold=True,
             color=ORANGE_L if dark else ORANGE)
        text(s, ML, 0.92, CW, 0.65, title, size=30, bold=True, font=H,
             color=ON_DARK if dark else INK)
        if section:
            runs = []
            for k, sec in enumerate(SECTIONS):
                on = sec == section
                runs.append({"t": sec.upper(), "b": on,
                             "c": (ORANGE_L if dark else ORANGE) if on
                             else (ON_DARK_2 if dark else "A3A9B3")})
                if k < len(SECTIONS) - 1:
                    runs.append({"t": "   ·   ", "c": ON_DARK_2 if dark else "C4C4C0"})
            text(s, W - ML - 5.5, 0.62, 5.5, 0.3, [runs], size=10, align="r")

    def footer(self, s, presenter, dark=False, appendix=False):
        self.footers.append((s, presenter, dark, appendix))

    def finish(self):
        main = [f for f in self.footers if not f[3]]
        n_main = len(main) + 1      # + title slide
        k = 1
        for s, presenter, dark, appendix in self.footers:
            col = ON_DARK_2 if dark else MUTED
            box(s, ML, 6.78, CW, 0.012, fill="2E3B59" if dark else RULE)
            text(s, ML, 6.88, 6, 0.3, presenter, size=11, color=col)
            if appendix:
                label = "Team Aliens · Backup"
            else:
                k += 1
                label = f"Team Aliens · {k} / {n_main}"
            text(s, W - ML - 4, 6.88, 4, 0.3, label, size=11, color=col,
                 align="r")


def stat(s, x, y, w, big, small, dark=False, big_size=26, small_size=13,
         accent=None, h_small=0.75):
    accent = accent or (ORANGE_L if dark else ORANGE)
    box(s, x, y + 0.05, 0.06, 0.42 + h_small * 0.75, fill=accent)
    text(s, x + 0.22, y, w - 0.22, 0.5, big, size=big_size, bold=True, font=H,
         color=ON_DARK if dark else INK)
    text(s, x + 0.22, y + 0.52, w - 0.22, h_small, small, size=small_size,
         color=ON_DARK_2 if dark else INK2, spacing=1.08)


def callout(s, x, y, w, h, title, body, size=14):
    box(s, x, y, w, h, fill=NAVY, radius=0.06)
    text(s, x + 0.25, y + 0.16, w - 0.5, h - 0.3,
         [[{"t": title, "b": True, "c": ORANGE_L, "f": H, "s": size + 1}],
          [{"t": body, "c": ON_DARK, "s": size}]], after=4, spacing=1.12)


def card(s, x, y, w, h, kicker=None, title=None, body=None, foot=None,
         accent=ORANGE):
    box(s, x, y, w, h, fill=CARD, line=BORDER, radius=0.04)
    yy = y + 0.22
    if kicker:
        text(s, x + 0.25, yy, w - 0.5, 0.3, kicker.upper(), size=11, bold=True,
             color=accent)
        yy += 0.34
    if title:
        text(s, x + 0.25, yy, w - 0.5, 1.2, title, size=17, bold=True, font=H,
             color=INK, spacing=1.05)
    if body:
        text(s, x + 0.25, yy + (1.25 if title else 0), w - 0.5, h - 1.6, body,
             size=13.5, color=INK2, spacing=1.12)
    if foot:
        text(s, x + 0.25, y + h - 0.62, w - 0.5, 0.45, foot, size=11.5,
             color=accent, bold=True, spacing=1.05)


def table(s, x, y, w, rows, col_w, row_h=0.36, size=12.5, header_fill="E9E7E1",
          align=None, bold_rows=(), color_cells=None):
    nr, nc = len(rows), len(rows[0])
    shape = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w),
                               Inches(row_h * nr))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    style_id = tblPr.find(qn("a:tableStyleId"))
    if style_id is None:
        style_id = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(style_id)
    style_id.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # no style, grid
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(header_fill if i == 0 else CARD)
            val = rows[i][j]
            tf = c.text_frame
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = {"l": PP_ALIGN.LEFT, "r": PP_ALIGN.RIGHT,
                           "c": PP_ALIGN.CENTER}[(align or ["l"] * nc)[j]]
            if color_cells and (i, j) in color_cells and color_cells[(i, j)] != ORANGE:
                mark = p.add_run()
                mark.text = "■  "
                mark.font.size = Pt(size)
                mark.font.color.rgb = rgb(color_cells[(i, j)])
            run = p.add_run()
            run.text = str(val)
            run.font.name = B
            run.font.size = Pt(size)
            run.font.bold = i == 0 or i in bold_rows
            run.font.color.rgb = rgb(INK if i == 0 or i in bold_rows else INK2)
            if color_cells and (i, j) in color_cells:
                run.font.color.rgb = rgb(ORANGE if color_cells[(i, j)] == ORANGE
                                         else INK)
                run.font.bold = True
            # thin borders
            tcPr = c._tc.get_or_add_tcPr()
            for k, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                ln = tcPr.makeelement(qn(tag), {"w": "9525"})
                sf = ln.makeelement(qn("a:solidFill"), {})
                sf.append(sf.makeelement(qn("a:srgbClr"), {"val": "DAD6CC"}))
                ln.append(sf)
                tcPr.insert(k, ln)
    return tbl


# ── Numbers from the run ──────────────────────────────────────────────

def f3(v):
    return f"{v:.3f}"


def signed(v, d=3):
    s = f"{v:+.{d}f}"
    return s.replace("-", "−")


def pfmt(p):
    return "< 0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
                                         if p >= 0.1 else f"{p:.3f}")


def fmt_params(model, params):
    p = {k.replace("clf__", ""): v for k, v in params.items()}
    out = []
    if model == "KNN":
        out.append(f"k = {p.get('n_neighbors')}")
        if p.get("weights") == "distance":
            out.append("distance weighting")
        elif "weights" in p:
            out.append("uniform weights")
    elif model == "GaussianNB":
        out.append(f"var_smoothing = {p['var_smoothing']:.0e}".replace("e-0", "e-"))
    elif model in ("DecisionTree", "RandomForest", "GradientBoosting", "XGBoost"):
        if "n_estimators" in p:
            out.append(f"{p['n_estimators']} trees")
        if "max_depth" in p:
            out.append("no depth limit" if p["max_depth"] is None
                       else f"depth {p['max_depth']}")
        if "learning_rate" in p:
            out.append(f"learning rate {p['learning_rate']:g}")
        if "min_samples_leaf" in p:
            out.append(f"min_samples_leaf = {p['min_samples_leaf']}")
        for k in ("subsample", "max_features"):
            if k in p:
                out.append(f"{k} = {p[k]}")
    else:
        if "C" in p:
            out.append(f"C = {p['C']:g}")
        if "gamma" in p:
            out.append(f"γ = {p['gamma']}")
        if "l1_ratio" in p and model == "LogReg_ElasticNet":
            out.append(f"l1_ratio = {p['l1_ratio']:g}")
    extra = {"LogReg_L1": " (liblinear)", "LogReg_ElasticNet": " (saga)"}
    return ", ".join(out) + extra.get(model, "")


def load_numbers(out):
    N = {}
    m = pd.read_csv(out / "test_metrics.csv", index_col=0)
    sig = pd.read_csv(out / "significance.csv").set_index("model")
    cv = pd.read_csv(out / "cv_results.csv").set_index("model")
    tab = out / "tables"
    err = pd.read_csv(tab / "error_by_failure_mode.csv").set_index("model")
    l1 = pd.read_csv(tab / "l1_path.csv")
    nb = pd.read_csv(tab / "nb_diagnosis.csv").set_index("check")["value"]
    perm = pd.read_csv(tab / "permutation_raw.csv")
    agree = pd.read_csv(tab / "importance_agreement_summary.csv")
    abl = pd.read_csv(out / "ablation_results.csv", index_col=0)
    abl_std = pd.read_csv(out / "ablation_results_std.csv", index_col=0)
    smote = pd.read_csv(out / "smote_comparison.csv").set_index("model")
    meta = json.loads((out / "run_metadata.json").read_text())
    N.update(m=m, sig=sig, cv=cv, err=err, l1=l1, nb=nb, perm=perm,
             agree=agree, abl=abl, abl_std=abl_std, smote=smote, meta=meta)

    order = list(m.index)
    N["order"] = order
    N["best"], N["second"], N["third"] = order[:3]
    N["base_rate"] = 68 / 2000
    N["roc_lo"], N["roc_hi"] = m["ROC-AUC"].min(), m["ROC-AUC"].max()
    N["pr_lo"], N["pr_hi"] = m["PR-AUC"].min(), m["PR-AUC"].max()
    others = sig.drop(index=N["best"])
    N["n_sig"] = int((others["p_holm"] < 0.05).sum())
    N["sig_max_p"] = others.loc[others["p_holm"] < 0.05, "p_holm"].max()
    N["n_tied"] = int((others["p_holm"] >= 0.05).sum())
    N["ci_width"] = float((sig["ci_high"] - sig["ci_low"]).loc[N["best"]])

    # ablation
    base, inter, pca = abl.loc["baseline"], abl.loc["interactions"], abl.loc["PCA_only"]
    lin = [k for k, v in MODEL_FAMILIES.items() if v == "Linear"]
    N["lin_base"], N["lin_inter"] = base[lin].mean(), inter[lin].mean()
    d_int = (inter - base)
    N["inter_losers"] = [k for k in d_int.index if d_int[k] < 0]
    N["inter_gainers_nonlin"] = [k for k in d_int.index if d_int[k] > 0 and k not in lin]
    N["d_int"] = d_int
    d_pca = (pca - base)
    N["pca_losers"] = [k for k in d_pca.index if d_pca[k] < 0]
    N["pca_gainers"] = [k for k in d_pca.index if d_pca[k] > 0]
    N["d_pca"] = d_pca
    N["ens_inter"] = inter[["GradientBoosting", "XGBoost"]].max()

    # L1
    sel = l1[l1["cv_selected"]].iloc[0]
    N["l1_C"], N["l1_nz"], N["l1_nfeat"] = sel["C"], int(sel["n_nonzero"]), int(sel["n_features"])
    # C at which the number of zero coefficients is closest to half
    k = (l1["n_exactly_zero"] - l1["n_features"] / 2).abs().idxmin()
    N["l1_half_C"] = l1.loc[k, "C"]
    N["en_conv"] = int(cv.loc["LogReg_ElasticNet", "convergence_warnings"])
    N["en_fits"] = int(cv.loc["LogReg_ElasticNet", "n_fits"])
    N["r_air_proc"] = float(nb["pearson_r_air_vs_process_temp_train"])
    n_hdf = int(err.loc["GaussianNB", "n_HDF"])
    N["nb_hdf"] = (n_hdf - int(err.loc["GaussianNB", "fn_HDF"]), n_hdf)

    # error analysis
    N["twf_lo"], N["twf_hi"] = err["recall_TWF"].min(), err["recall_TWF"].max()
    N["n_twf"] = int(err["n_TWF"].iloc[0])
    N["n_osf"] = int(err["n_OSF"].iloc[0])
    N["osf_all"] = [k for k in order if int(err.loc[k, "fn_OSF"]) == 0]
    N["n_rnf_test"] = int(err["n_RNF"].iloc[0])

    # importance
    ranks = perm.pivot(index="model", columns="variable", values="rank")
    N["ranks"] = ranks
    N["first"] = {mdl: ranks.loc[mdl].idxmin() for mdl in ranks.index}
    N["tool_median_rank"] = float(ranks["Tool wear [min]"].median())
    N["type_median_rank"] = float(ranks["Type"].median())
    a = agree.set_index(["family_a", "family_b"])["rho_mean"]
    N["rho_lin"] = a.get(("Linear", "Linear"), np.nan)
    N["rho_tree"] = a.get(("Tree-based", "Tree-based"), np.nan)
    N["rho_lin_tree"] = a.get(("Linear", "Tree-based"), a.get(("Tree-based", "Linear"), np.nan))
    return N


def lab(mdl):
    return MODEL_LABELS.get(mdl, mdl)


def lab_lower(mdl):
    s = lab(mdl)
    return s.lower() if mdl in ("DecisionTree", "RandomForest",
                                "GradientBoosting") else s


def describe(models):
    """Model list with complete families collapsed, e.g. 'all four tree models'."""
    words = {"Linear": "all four linear models", "Tree-based": "all four tree models",
             "Kernel / instance-based": "both kernel / instance-based models"}
    rest, parts = list(models), []
    for fam, phrase in words.items():
        members = [k for k, f in MODEL_FAMILIES.items() if f == fam]
        if all(k in rest for k in members):
            parts.append(phrase)
            rest = [k for k in rest if k not in members]
    parts = [lab_lower(k) for k in rest] + parts
    if not parts:
        return "none"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def join(names):
    names = [lab_lower(n) for n in names]
    if not names:
        return "none"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ── The deck ──────────────────────────────────────────────────────────

def build(out, dest):
    N = load_numbers(out)
    m, sig, err = N["m"], N["sig"], N["err"]
    best, second, third = N["best"], N["second"], N["third"]
    SF = out / "slide_figures"
    FG = out / "figures"
    D = Deck()

    # 1 · Title ----------------------------------------------------------
    s = D.new(dark=True)
    box(s, 0, 0, 0.18, HGT, fill=ORANGE)
    text(s, ML, 0.9, CW, 0.3, "MAP 6114 MACHINE LEARNING · FALL 2026 · "
         "UNIVERSITY OF WEST FLORIDA", size=12, bold=True, color=ORANGE_L)
    text(s, ML, 1.75, CW, 2.2, "Benchmarking Linear, Kernel and Tree-Based "
         "Classifiers for Predictive Maintenance", size=40, bold=True, font=H,
         color=ON_DARK, spacing=0.98, anchor="b")
    text(s, ML, 4.1, CW, 0.4, "Eleven classifiers · imbalanced industrial "
         "sensor data (AI4I 2020) · 3.4% failures", size=18, color=ON_DARK_2)
    box(s, ML, 4.75, 1.2, 0.04, fill=ORANGE_L)
    text(s, ML, 5.25, CW, 0.3, "TEAM ALIENS", size=12, bold=True, font=H,
         color=ORANGE_L)
    text(s, ML, 5.58, CW, 0.4, " · ".join(TEAM), size=16, color=ON_DARK)
    notes(s, "GIORGIO (about 35 seconds): Hello everyone, and welcome to the "
          "final presentation of Team Aliens for MAP 6114, Machine Learning. I "
          "am Giorgio Bianchini, and I am presenting with my teammates Pratigya "
          "Paudel and Jacopo Ghinato. Our project benchmarks eleven classifiers, "
          "from linear, kernel, instance-based, probabilistic and tree-based "
          "families, on a predictive maintenance task in which machine failures "
          "are rare. Each of us will present the part of the work that we led. I "
          "will start with the problem, the data and our research questions.")

    # 2 · Problem --------------------------------------------------------
    s = D.new()
    D.header(s, "Problem", "Predicting rare machine failures", "Problem")
    stat(s, ML, 1.85, 3.7, "3.39%", "of the 10,000 records are failures (339)")
    stat(s, ML + 3.9, 1.85, 3.9, "96.6%", "accuracy of always predicting "
         "“no failure”, which detects none")
    stat(s, ML + 8.0, 1.85, 3.6, "2.1–3.9%", "failure rate by product type "
         "(H lowest, L highest)")
    picture(s, SF / "s01_class_balance.png", ML, 3.2, CW, 3.35)
    D.footer(s, GIORGIO)
    notes(s, "GIORGIO (about 55 seconds): Predictive maintenance means using "
          "sensor data to anticipate a failure before it happens, so that "
          "maintenance can be planned instead of reacting to breakdowns. We "
          "study this problem on the AI4I 2020 Predictive Maintenance dataset "
          "from the UCI repository. It contains ten thousand records of a "
          "milling process, and only 339 of them are failures, which is 3.39 "
          "percent. This imbalance is the core difficulty. A model that always "
          "answers “no failure” reaches 96.6 percent accuracy, yet it never "
          "detects a single failure, so accuracy is useless here. On the right "
          "you can see that the failure rate also depends on the product type: "
          "low-quality L products fail most often, at 3.9 percent, and "
          "high-quality H products least often, at 2.1 percent.")

    # 3 · Data -----------------------------------------------------------
    s = D.new()
    D.header(s, "Data · AI4I 2020 (UCI, CC BY 4.0)",
             "Six inputs, one label, five failure modes", "Problem")
    text(s, ML, 1.8, CW, 0.35, [[{"t": "Inputs:  ", "b": True, "c": INK},
         "product type (L / M / H), air temperature, process temperature, "
         "rotational speed, torque and tool wear."]], size=15, color=INK2)
    rows = [["Mode", "Rule that generates the failure", "Rows"],
            ["HDF · heat dissipation", "temperature difference < 8.6 K and speed < 1,380 rpm", "115"],
            ["PWF · power", "power < 3,500 W or > 9,000 W", "95"],
            ["OSF · overstrain", "wear × torque > 11,000–13,000 min·Nm (by type)", "98"],
            ["TWF · tool wear", "tool fails at a random wear time of 200–240 min", "46"],
            ["RNF · random", "0.1% chance per process, whatever the inputs", "19"]]
    table(s, ML, 2.45, 7.5, rows, [2.25, 4.55, 0.7], row_h=0.52, size=13,
          align=["l", "l", "r"], color_cells={(4, 0): ORANGE})
    callout(s, ML + 7.85, 2.45, CW - 7.85, 1.42, "Flags removed",
            "The five mode flags reveal the label, so they are dropped before "
            "training.")
    callout(s, ML + 7.85, 4.05, CW - 7.85, 1.52, "Label noise",
            "18 rows carry a flag but no failure, and all 18 are RNF. "
            "9 failures carry no flag.")
    text(s, ML, 5.85, CW, 0.6, [[{"t": "Why it matters:  ", "b": True, "c": INK},
         "four of the five modes follow deterministic rules on the sensors; "
         "tool-wear failures happen at a random wear time, and come back in the "
         "error analysis."]], size=13.5, color=INK2)
    D.footer(s, GIORGIO)
    notes(s, "GIORGIO (about 65 seconds): The dataset has six input variables: "
          "the product quality type, which is low, medium or high, and five "
          "process variables, which are air temperature, process temperature, "
          "rotational speed, torque and tool wear. Besides the binary target, "
          "the file also flags which of five failure modes caused each failure, "
          "and the documentation gives the rule behind each mode, as you can see "
          "in the table. For example, a heat dissipation failure happens when "
          "the difference between process and air temperature is below 8.6 "
          "kelvin and the rotational speed is below 1,380 rpm. Two details "
          "matter for our work. First, we removed the five flags before "
          "training, because they reveal the label. Second, while checking them "
          "we found some label noise: 18 rows carry a flag but are labelled as "
          "no failure, and all 18 of them are random failures, while 9 failures "
          "carry no flag at all.")

    # 4 · What failures look like (new) ----------------------------------
    s = D.new()
    D.header(s, "Exploratory analysis",
             "Failures sit on the physical rule boundaries", "Problem")
    picture(s, SF / "s02_failure_physics.png", ML, 1.8, CW, 3.95)
    bullets(s, ML, 5.95, CW, 0.8, [
        [{"t": "Power and overstrain failures ", "b": True, "c": INK},
         "cluster exactly where the rules place them, so they should be learnable."],
        [{"t": "Tool-wear failures ", "b": True, "c": INK},
         "spread over the 200–240 min band with no sharp boundary."]],
        size=13.5, after=4)
    D.footer(s, GIORGIO)
    notes(s, "GIORGIO (about 40 seconds): Before modelling, we plotted the "
          "failures on the variables that define the rules. Each grey dot is a "
          "normal record and each orange dot is a failure. On the left, torque "
          "against rotational speed: power failures sit outside the two dashed "
          "curves, which are the 3.5 and 9 kilowatt limits. On the right, "
          "torque against tool wear: overstrain failures sit above the dashed "
          "curve, where wear times torque exceeds the limit. These modes have "
          "sharp boundaries, so a model can learn them. Tool-wear failures are "
          "different: they are spread across the 200 to 240 minute band, which "
          "is why they will be hard for every model.")

    # 5 · Research questions ---------------------------------------------
    s = D.new()
    D.header(s, "Research questions", "Three questions guided the benchmark",
             "Problem")
    cw3 = (CW - 0.5) / 3
    rq = [("RQ1 · Comparison", "How do linear, kernel, instance-based, "
           "probabilistic and tree-based classifiers compare at detecting the "
           "rare failure class?", "Hypothesis: tree ensembles best; Naive Bayes "
           "weakest; ROC-AUC less informative than PR-AUC"),
          ("RQ2 · Features", "Do interaction terms and PCA help the simpler, "
           "interpretable models close the gap to the ensembles?",
           "Hypothesis: interactions help the linear models"),
          ("RQ3 · Drivers", "Which sensor variables matter most for failure, "
           "and do the model families agree?",
           "Hypothesis: torque and tool wear dominate")]
    for k, (kick, q, hyp) in enumerate(rq):
        x = ML + k * (cw3 + 0.25)
        box(s, x, 1.85, cw3, 4.6, fill=CARD, line=BORDER, radius=0.04)
        text(s, x + 0.3, 2.1, cw3 - 0.6, 0.3, kick.upper(), size=12, bold=True,
             color=ORANGE)
        text(s, x + 0.3, 2.5, cw3 - 0.6, 2.3, q, size=19, bold=True, font=H,
             color=INK, spacing=1.08)
        box(s, x + 0.3, 4.95, cw3 - 0.6, 0.012, fill=RULE)
        text(s, x + 0.3, 5.1, cw3 - 0.6, 1.2, hyp, size=13, color=INK2,
             spacing=1.1)
    D.footer(s, GIORGIO)
    notes(s, "GIORGIO (about 45 seconds): These observations led to three "
          "research questions. RQ1 asks how the different families compare at "
          "detecting the rare failure class, when every model is tuned and "
          "evaluated with imbalance-aware metrics. RQ2 asks whether engineered "
          "features, namely pairwise interaction terms, and PCA help the "
          "simpler and more interpretable models close the gap to the "
          "ensembles. RQ3 asks which sensor variables are most associated with "
          "failure, and whether different model families agree on them. In our "
          "midterm report we expected tree ensembles to be the best, "
          "interactions to help the linear models, and Naive Bayes to be the "
          "weakest model. Now Pratigya will explain how we built the "
          "experiments.")

    # 6 · Pipeline -------------------------------------------------------
    s = D.new()
    D.header(s, "Method · Pipeline", "One leakage-free pipeline for all eleven "
             "models", "Method")
    steps = [("Clean", "Drop the IDs and the five failure-mode flags, which leak "
              "the label"),
             ("Split", "Stratified 80/20, seed 42: 8,000 train (271 failures), "
              "2,000 test (68)"),
             ("Preprocess", "One-hot type, scaling, pairwise interactions "
              "(27 features), optional PCA"),
             ("Tune", "Grid search, stratified 5-fold CV, scored by PR-AUC; "
              "balanced class weights"),
             ("Threshold", "Maximise F1 on out-of-fold training predictions, "
              "not 0.5"),
             ("Test once", "PR-AUC with bootstrap CI, ROC-AUC, macro-F1, "
              "confusion matrix")]
    sw, gap = (CW - 5 * 0.28) / 6, 0.28
    for k, (t, d) in enumerate(steps):
        x = ML + k * (sw + gap)
        inpipe = k in (2, 3)
        box(s, x, 1.95, sw, 2.75, fill=CARD, line=ORANGE if inpipe else BORDER,
            radius=0.05, lw=1.5 if inpipe else 0.75)
        text(s, x + 0.18, 2.12, 0.6, 0.4, f"{k + 1:02d}", size=20, bold=True,
             font=H, color=ORANGE)
        text(s, x + 0.18, 2.6, sw - 0.36, 0.4, t, size=17, bold=True, font=H,
             color=INK)
        text(s, x + 0.18, 3.05, sw - 0.36, 1.6, d, size=12.5, color=INK2,
             spacing=1.1)
        if k < 5:
            text(s, x + sw, 3.0, gap, 0.4, "›", size=26, bold=True,
                 color=ORANGE, align="c")
    callout(s, ML, 5.0, CW, 0.98, "Steps 3–4 are one scikit-learn Pipeline",
            "Encoding, scaling, interactions, PCA and the classifier are "
            "refitted inside every CV fold, so no validation or test "
            "information reaches training.")
    text(s, ML, 6.2, CW, 0.35, f"11 models  ·  {int(N['cv']['n_configs'].sum())} grid "
         f"configurations  ·  {int(N['cv']['n_fits'].sum()):,} CV fits  ·  "
         "2,000 bootstrap resamples  ·  one fixed seed",
         size=12.5, color=MUTED, bold=True)
    D.footer(s, PRATIGYA)
    notes(s, "PRATIGYA (about 75 seconds): Thank you, Giorgio. This is our "
          "experimental pipeline, from left to right. First, we clean the data "
          "by dropping the identifiers and the five failure-mode flags, because "
          "they leak the label. Second, we make a stratified 80/20 split with "
          "seed 42, which gives 8,000 training rows with 271 failures and 2,000 "
          "test rows with 68 failures. Third, preprocessing: we one-hot encode "
          "the product type, standardise the variables, add all pairwise "
          "interaction terms, which gives 27 features, and optionally apply "
          "PCA. Fourth, we tune each model with a grid search over stratified "
          "five-fold cross-validation, scored by PR-AUC, and we handle the "
          "imbalance with balanced class weights. Fifth, instead of the default "
          "cut-off of 0.5, we choose the decision threshold that maximises F1 "
          "on out-of-fold training predictions. Finally, we evaluate each model "
          "only once on the test set. Importantly, the two highlighted steps, "
          "preprocessing and the classifier, form a single scikit-learn "
          "pipeline, refitted inside every fold, so no information from the "
          "validation or test data leaks into training.")

    # 7 · Models ---------------------------------------------------------
    s = D.new()
    D.header(s, "Method · Models", "Eleven classifiers from four families",
             "Method")
    cv = N["cv"]
    fam_order = ["Linear", "Kernel / instance-based", "Probabilistic", "Tree-based"]
    names = {"LogReg_L2": "Logistic regression, L2", "LogReg_L1": "Logistic regression, L1",
             "LogReg_ElasticNet": "Logistic regression, elastic net",
             "LinearSVM": "Linear SVM", "RBF_SVM": "RBF SVM",
             "KNN": "k-nearest neighbours", "GaussianNB": "Gaussian Naive Bayes",
             "DecisionTree": "Decision tree", "RandomForest": "Random forest",
             "GradientBoosting": "Gradient boosting", "XGBoost": "XGBoost"}
    rows = [["Family", "Model", "Setting selected by the grid search", "CV PR-AUC"]]
    colors = {}
    for fam in fam_order:
        first = True
        for mdl, f in MODEL_FAMILIES.items():
            if f != fam:
                continue
            params = json.loads(cv.loc[mdl, "best_params"])
            rows.append([fam if first else "", names[mdl], fmt_params(mdl, params),
                         f"{cv.loc[mdl, 'best_cv_mean']:.3f}"])
            if first:
                colors[(len(rows) - 1, 0)] = FAMILY_COLORS[fam].lstrip("#")
            first = False
    table(s, ML, 1.8, CW, rows, [2.6, 3.0, 4.5, 1.53], row_h=0.375, size=12.5,
          align=["l", "l", "l", "r"], color_cells=colors)
    text(s, ML, 6.42, CW, 0.3, [[{"t": "Imbalance:  ", "b": True, "c": INK},
         "balanced class weights (failure weight ≈ 14.8); balanced sample "
         "weights for gradient boosting; scale_pos_weight for XGBoost."]],
         size=12.5, color=INK2)
    D.footer(s, PRATIGYA)
    notes(s, "PRATIGYA (about 60 seconds): We compared eleven models, grouped "
          "into four families; the family colours you see here are used in all "
          "our charts. In the linear family there are three logistic "
          "regressions, with L2, L1 and elastic-net penalties, and a linear "
          "SVM. Then we have an RBF-kernel SVM and k-nearest neighbours, "
          "Gaussian Naive Bayes as the probabilistic model, and four tree-based "
          "models: a decision tree, a random forest, gradient boosting and "
          "XGBoost. The table shows the hyperparameters selected by the grid "
          "search and the cross-validated PR-AUC of each model. For the "
          "imbalance, every model that accepts class weights uses balanced "
          "weights, which give a failure about 14.8 times the weight of a "
          "normal row. Gradient boosting receives the same balance through "
          "sample weights, and XGBoost through its scale_pos_weight parameter. "
          "The whole benchmark can be reproduced from our repository with one "
          "command.")

    # 8 · Evaluation -----------------------------------------------------
    s = D.new()
    D.header(s, "Method · Evaluation", "Why PR-AUC, not accuracy or ROC-AUC",
             "Method")
    stat(s, ML, 1.95, 5.2, "96.6%", "accuracy of a model that never predicts "
         "a failure", h_small=0.5)
    stat(s, ML, 3.25, 5.2, f"{N['roc_lo']:.3f} – {N['roc_hi']:.3f}",
         "ROC-AUC of all 11 models: true negatives dominate, so every model "
         "looks good")
    stat(s, ML, 4.75, 5.2, f"{N['pr_lo']:.3f} – {N['pr_hi']:.3f}",
         f"PR-AUC of the same models, against a random baseline of "
         f"{N['base_rate']:.3f}")
    picture(s, SF / "s03_roc_vs_pr.png", ML + 5.6, 1.8, CW - 5.6, 4.75)
    D.footer(s, JACOPO)
    notes(s, "JACOPO (about 55 seconds): Thank you, Pratigya. Before the "
          "results, a word on how we measure them. Because only 3.4 percent of "
          "the rows are failures, accuracy rewards a model that never predicts "
          "a failure. ROC-AUC is better, but it is still dominated by the very "
          "large number of true negatives. In the chart, each row is a model: "
          f"the hollow circles are ROC-AUC, all squeezed between "
          f"{N['roc_lo']:.3f} and {N['roc_hi']:.3f} in the grey band, so every "
          "model looks good. The coloured dots are PR-AUC, also called average "
          "precision, which focuses on the failure class. Here the same models "
          f"spread from {N['pr_lo']:.3f} to {N['pr_hi']:.3f}, against a random "
          f"baseline of only {N['base_rate']:.3f}. This is why PR-AUC is our "
          "primary metric, both for tuning and for the final comparison, as "
          "Saito and Rehmsmeier recommend for imbalanced data.")

    # 9 · Key result 1 ---------------------------------------------------
    s = D.new()
    D.header(s, "Key result 1 · RQ1", "Boosted trees lead, with the top "
             "two tied", "Results")
    picture(s, SF / "s04_ranking_ci.png", ML, 1.8, 7.6, 4.75)
    x2 = ML + 7.95
    w2 = CW - 7.95
    p2 = sig.loc[second, "p_holm"]
    p3 = sig.loc[third, "p_holm"]
    stat(s, x2, 1.85, w2, f"{f3(m.loc[best, 'PR-AUC'])} vs "
         f"{f3(m.loc[second, 'PR-AUC'])}",
         f"{lab(best)} and {lab_lower(second)}: "
         f"{'tied' if p2 >= 0.05 else 'different'} (Holm p = {pfmt(p2)})")
    stat(s, x2, 3.35, w2, f3(m.loc[third, "PR-AUC"]),
         f"{lab(third)}: {'not significantly lower' if p3 >= 0.05 else 'significantly lower'} "
         f"after Holm (p = {pfmt(p3)})")
    stat(s, x2, 4.85, w2, f"{N['n_sig']} of {len(m) - 1}",
         f"other models significantly below {lab(best)} (Holm p ≤ "
         f"{N['sig_max_p']:.3f})")
    D.footer(s, JACOPO)
    lo, hi = sig.loc[best, "ci_low"], sig.loc[best, "ci_high"]
    notes(s, "JACOPO (about 60 seconds): Our first key result answers RQ1. The "
          "chart shows the test PR-AUC of every model, with its 95 percent "
          "bootstrap confidence interval, coloured by family. "
          f"{lab(best)} reaches {f3(m.loc[best, 'PR-AUC'])} and "
          f"{lab_lower(second)} {f3(m.loc[second, 'PR-AUC'])}, followed by "
          f"{lab_lower(third)} at {f3(m.loc[third, 'PR-AUC'])}. To check whether "
          "these gaps are real, we ran paired bootstrap tests of the best model "
          "against every other model, with a Holm correction for the ten "
          f"comparisons. {lab(best)} and {lab_lower(second)} are statistically "
          f"tied, with an adjusted p-value of {pfmt(p2)}, and "
          f"{lab_lower(third)} is "
          f"{'not significantly lower' if p3 >= 0.05 else 'significantly lower'} "
          f"after the correction. The other {N['n_sig']} models are all "
          f"significantly worse. Note how wide the intervals are: for "
          f"{lab(best)} it goes from {lo:.3f} to {hi:.3f}, because the test set "
          "has only 68 failures.")

    # 10 · What the boosted models catch (new) ---------------------------
    s = D.new()
    D.header(s, "Key result 1 · Operating point",
             "Same PR-AUC, different trade-off at the threshold", "Results")
    picture(s, SF / "s05_confusion_boosted.png", ML, 1.8, 7.6, 4.75)
    a, b = "XGBoost", "GradientBoosting"
    ta, tb = m.loc[a], m.loc[b]
    stat(s, x2, 1.85, w2, f"{int(tb['TP'])} vs {int(ta['TP'])}",
         f"failures caught (of 68) by gradient boosting vs XGBoost")
    stat(s, x2, 3.35, w2, f"{int(ta['FP'])} vs {int(tb['FP'])}",
         f"false alarms (of 1,932 normal rows) by XGBoost vs gradient boosting")
    stat(s, x2, 4.85, w2, "Cost decides",
         "a missed failure vs an unnecessary inspection: the threshold should "
         "come from maintenance costs")
    D.footer(s, JACOPO)
    notes(s, "JACOPO (about 40 seconds): Since the two boosted models are tied "
          "on PR-AUC, it is worth looking at what they actually do at their "
          "selected thresholds. These are their confusion matrices on the 2,000 "
          f"test rows. Gradient boosting catches {int(tb['TP'])} of the 68 "
          f"failures, against {int(ta['TP'])} for XGBoost, but it raises "
          f"{int(tb['FP'])} false alarms instead of {int(ta['FP'])}. So the "
          "choice between them depends on whether a missed failure or a false "
          "alarm costs more, and in a real plant the threshold should be set "
          "from those costs, not only from F1.")

    # 11 · Key result 2 --------------------------------------------------
    s = D.new()
    D.header(s, "Key result 2 · RQ2", "Interactions help linear models only; "
             "PCA hurts", "Results")
    picture(s, SF / "s06_ablation_delta.png", ML, 1.8, 6.9, 4.75)
    x3, w3 = ML + 7.25, CW - 7.25
    d_int, d_pca = N["d_int"], N["d_pca"]
    stat(s, x3, 1.85, w3, signed(N["lin_inter"] - N["lin_base"], 2),
         f"interactions lift the four linear models from about "
         f"{N['lin_base']:.2f} to {N['lin_inter']:.2f} (CV PR-AUC)")
    losers = N["inter_losers"]
    stat(s, x3, 3.05, w3, f"{len(losers)} of 11",
         "models score lower with interactions, e.g. " +
         join(sorted(losers, key=lambda k: d_int[k])[:3]))
    pl = N["pca_losers"]
    pg = N["pca_gainers"]
    stat(s, x3, 4.25, w3, f"{len(pl)} of 11",
         f"models lose with PCA at 95% variance"
         + (f"; only {join(pg)} gain" if pg else ""))
    stat(s, x3, 5.45, w3, f"{N['lin_inter']:.2f} vs {N['ens_inter']:.2f}",
         "linear models stay far below the boosted ensembles", h_small=0.4)
    D.footer(s, PRATIGYA)
    notes(s, "PRATIGYA (about 65 seconds): The second key result answers RQ2. "
          "In this ablation every model was re-tuned with four preprocessing "
          "set-ups: scaling only, with interaction terms, with PCA only, and "
          "with both. The chart shows how much each set-up changes the "
          "cross-validated PR-AUC compared with scaling only, whose value is in "
          "brackets next to each model: blue means better, red means worse. "
          "Interaction terms help the four linear models by about "
          f"{N['lin_inter'] - N['lin_base']:.2f}, from around "
          f"{N['lin_base']:.2f} to {N['lin_inter']:.2f}. However, they lower "
          f"{len(losers)} of the eleven models. Even with the interactions, the "
          f"linear models stay far below the ensembles, at "
          f"{N['lin_inter']:.2f} against about {N['ens_inter']:.2f}. PCA, "
          f"keeping 95 percent of the variance, lowers the score of {len(pl)} "
          "of the eleven models"
          + (f"; the only exception is {join(pg)}, probably because PCA removes "
             "the correlation between its inputs" if pg == ["GaussianNB"] else "")
          + ". So feature engineering narrows the gap only a little, and PCA "
          "does not help.")

    # 12 · SMOTE ---------------------------------------------------------
    s = D.new()
    D.header(s, "Imbalance handling", "SMOTE does not beat class weighting",
             "Results")
    sm = N["smote"]
    rows = [["Model", "Class weighting", "SMOTE", "Δ"]]
    for mdl, r in sm.iterrows():
        rows.append([lab(mdl), f"{r['class_weight_CV']:.3f} ± {r['class_weight_CV_std']:.3f}",
                     f"{r['SMOTE_CV']:.3f} ± {r['SMOTE_CV_std']:.3f}", signed(r["diff"])])
    table(s, ML, 1.85, 6.4, rows, [2.1, 1.75, 1.6, 0.95], row_h=0.5, size=13,
          align=["l", "r", "r", "r"])
    text(s, ML, 4.5, 6.4, 0.8, "Cross-validated PR-AUC, mean ± std over 5 "
         "folds; same grids and folds for both. SMOTE runs after scaling and "
         "before the interaction terms.", size=12, color=MUTED)
    picture(s, SF / "s07_smote.png", ML + 6.75, 1.8, CW - 6.75, 3.6)
    within = bool((sm["diff"].abs() < sm[["class_weight_CV_std", "SMOTE_CV_std"]].min(axis=1)).all())
    callout(s, ML, 5.55, CW, 0.98, "Takeaway",
            ("Every difference is smaller than one fold standard deviation, so "
             if within else "The differences are small, so ")
            + "the simpler and cheaper class weighting is enough.")
    D.footer(s, PRATIGYA)
    worst = sm["diff"].idxmin()
    notes(s, "PRATIGYA (about 45 seconds): We also compared SMOTE oversampling "
          "with class weighting on four representative models, using the same "
          "grids and the same folds. SMOTE was applied after scaling and before "
          "the interaction terms. "
          + " ".join(f"For {lab_lower(k)} the change is "
                     f"{signed(v).replace('−', 'minus ').replace('+', 'plus ')}."
                     for k, v in sm["diff"].items())
          + (" All these differences are smaller than one fold standard "
             "deviation, as the chart shows." if within else "")
          + " So, in our setting, synthetic oversampling does not beat simple "
          "class weighting, which is also cheaper. Now Giorgio will discuss the "
          "linear models in more detail.")

    # 13 · Linear models & NB --------------------------------------------
    s = D.new()
    D.header(s, "Linear models and Naive Bayes", "L1 gave almost no sparsity "
             "at the selected C", "Results")
    picture(s, SF / "s08_l1_path.png", ML, 1.8, CW, 3.75)
    nz0 = N["l1_nfeat"] - N["l1_nz"]
    cw3 = (CW - 0.5) / 3
    stat(s, ML, 5.72, cw3, f"{nz0} of {N['l1_nfeat']}",
         f"coefficients set to zero by L1 at C = {N['l1_C']:g}; half are zero "
         f"only at C ≈ {N['l1_half_C']:.2g}", big_size=22, small_size=12,
         h_small=0.55)
    stat(s, ML + cw3 + 0.25, 5.72, cw3, f"{N['en_conv']} of {N['en_fits']}",
         "elastic-net CV fits hit the iteration limit with balanced weights",
         big_size=22, small_size=12, h_small=0.55)
    stat(s, ML + 2 * (cw3 + 0.25), 5.72, cw3, f"r = {N['r_air_proc']:.2f}",
         f"air vs process temperature, so Naive Bayes finds only "
         f"{N['nb_hdf'][0]} of {N['nb_hdf'][1]} HDF failures", big_size=22,
         small_size=12, h_small=0.55)
    D.footer(s, GIORGIO)
    notes(s, "GIORGIO (about 75 seconds): Thanks, Pratigya. I analysed the "
          "linear models and Naive Bayes more closely. In the midterm we "
          "expected the L1 penalty to perform built-in feature selection. This "
          "plot shows the L1 regularisation path: on the left, how the "
          "coefficients change as the regularisation becomes weaker, and on the "
          "right, how many coefficients are not zero. At the value chosen by "
          f"cross-validation, C equal to {N['l1_C']:g}, L1 removes only {nz0} "
          f"of the {N['l1_nfeat']} features, and the three logistic regressions "
          "end up with very similar coefficients. Sparsity appears only with "
          "much stronger regularisation; for example, about half of the "
          f"coefficients are zero at C equal to {N['l1_half_C']:.2g}. We also "
          "found that the elastic-net model does not converge with balanced "
          f"class weights: {N['en_conv']} of its {N['en_fits']} "
          "cross-validation fits hit the iteration limit. Finally, Naive Bayes "
          "is the weakest model, because air and process temperature are "
          f"strongly correlated, with r equal to {N['r_air_proc']:.2f}, which "
          "violates its independence assumption. As a result, it detects only "
          f"{N['nb_hdf'][0]} of the {N['nb_hdf'][1]} heat-dissipation failures, "
          "which depend exactly on the difference between these two "
          "temperatures.")

    # 14 · Key result 3 --------------------------------------------------
    s = D.new()
    D.header(s, "Key result 3 · Error analysis", "Tool-wear failures are "
             "missed by every model", "Results")
    picture(s, SF / "s09_recall_by_mode.png", ML, 1.8, 6.9, 4.75)
    boosted = ["XGBoost", "GradientBoosting"]
    twf_b = [int(err.loc[k, "n_TWF"] - err.loc[k, "fn_TWF"]) for k in boosted]
    fn_twf = [int(err.loc[k, "fn_TWF"]) for k in boosted]
    fn_tot = [int(err.loc[k, "FN"]) for k in boosted]
    stat(s, x3, 1.85, w3, f"{N['twf_lo']:.1f} – {N['twf_hi']:.1f}",
         f"TWF recall for all 11 models; the boosted models catch "
         f"{twf_b[0]} and {twf_b[1]} of {N['n_twf']}", h_small=0.55)
    osf = N["osf_all"]
    osf_txt = (describe(osf) if len(osf) <= 3 else
               f"{len(osf)} of 11 models, including {join(osf[:3])}")
    stat(s, x3, 3.15, w3, f"{N['n_osf']} / {N['n_osf']}",
         f"OSF failures caught by {osf_txt}" if osf else
         "OSF failures: no model catches all of them", h_small=0.55)
    stat(s, x3, 4.45, w3, f"{fn_twf[0]} of {fn_tot[0]} · {fn_twf[1]} of {fn_tot[1]}",
         "missed failures of XGBoost and gradient boosting that are TWF",
         h_small=0.4)
    text(s, x3, 5.55, w3, 0.9, [[{"t": "Why: ", "b": True, "c": INK},
         "a tool fails at a random wear time between 200 and 240 min, so tool "
         "wear alone cannot time it."]], size=13, color=INK2)
    D.footer(s, JACOPO)
    notes(s, "JACOPO (about 70 seconds): Our third key result comes from the "
          "error analysis by failure mode. After training, we joined the "
          "failure-mode flags back to the test predictions and counted, for "
          "each model and mode, how many failures were caught. Overstrain "
          f"failures are easy: {osf_txt if osf else 'no model'} detect "
          f"all {N['n_osf']} of them. Tool-wear failures, in the highlighted "
          f"column, are the opposite: every model has a recall between "
          f"{N['twf_lo']:.1f} and {N['twf_hi']:.1f}. Tool-wear failures account "
          f"for {fn_twf[0]} of the {fn_tot[0]} failures missed by XGBoost and "
          f"{fn_twf[1]} of the {fn_tot[1]} missed by gradient boosting. This is "
          "consistent with how the data was generated: a tool fails at a random "
          "wear time between 200 and 240 minutes, so tool wear alone cannot "
          "tell when the failure will happen. Random failures could not be "
          "evaluated, because there are none in the test set.")

    # 15 · RQ3 importance ------------------------------------------------
    s = D.new()
    D.header(s, "RQ3 · Feature importance", "Model families disagree on what "
             "matters", "Results")
    picture(s, SF / "s10_importance_family.png", ML, 1.8, 7.7, 4.1)
    first = N["first"]
    torque_first = [k for k in N["order"] if first.get(k) == "Torque [Nm]"]
    air_first = [k for k in N["order"] if first.get(k) == "Air temperature [K]"]
    x4, w4 = ML + 8.05, CW - 8.05
    y4 = 1.85
    for big, small in [
        ("Torque", f"ranks first for {describe(torque_first)}"),
        ("Air temp.", f"ranks first for {describe(air_first)}"),
        (f"ρ {N['rho_lin_tree']:.2f}", f"mean Spearman linear vs trees "
                                      f"(within: {N['rho_lin']:.2f} linear, "
                                      f"{N['rho_tree']:.2f} trees)"),
        (f"Rank {N['tool_median_rank']:g}", "median rank of tool wear (of 6); "
                                            "type ranks last almost everywhere")]:
        stat(s, x4, y4, w4, big, small, big_size=20, small_size=12,
             h_small=0.62)
        y4 += 1.2
    text(s, ML, 6.05, 7.7, 0.6, "Permutation importance of the six original "
         "variables through the whole pipeline, test set, average-precision "
         "scoring, 10 repeats. Bars: family mean; dots: individual models.",
         size=11.5, color=MUTED)
    D.footer(s, f"{JACOPO} · {GIORGIO}")
    notes(s, "JACOPO (about 30 seconds): For RQ3 we measured the permutation "
          "importance of the six original variables for every model, through "
          "the whole pipeline, on the test set. The bars show the family "
          "average and the dots the individual models. Torque is the most "
          f"important variable for {describe(torque_first)}, while air "
          f"temperature comes first for {describe(air_first)}. "
          "GIORGIO (about 35 seconds): When we compare the rankings with the "
          "Spearman correlation, models agree strongly within the same family, "
          f"about {N['rho_lin']:.2f} for linear and {N['rho_tree']:.2f} for "
          "tree models, but much less across families, with a mean of "
          f"{N['rho_lin_tree']:.2f} between linear and tree models. A plausible "
          "explanation is that linear models can represent the temperature "
          "difference behind heat-dissipation failures, while trees capture "
          "threshold rules on torque. Tool wear has a median rank of only "
          f"{N['tool_median_rank']:g}, which matches the low recall on "
          "tool-wear failures.")

    # 16 · Limitations ---------------------------------------------------
    s = D.new()
    D.header(s, "Limitations and future work", "What limits these results, "
             "and what comes next", "Conclusions")
    hw = (CW - 0.3) / 2
    gb_w = N["cv"].loc["GradientBoosting", "best_cv_mean"]
    for k, (title, items) in enumerate([
        ("Limitations", [
            f"Only 68 test failures: the 95% CIs are about "
            f"{N['ci_width']:.2f} wide",
            "Synthetic data, with label noise in the RNF flags",
            "One interaction set-up for all models, although "
            f"{len(N['inter_losers'])} models score higher without it",
            "Elastic net does not converge; balanced weights lower gradient "
            f"boosting’s CV score (0.819 → {gb_w:.3f})"]),
        ("Future work", [
            "Model each failure mode separately, starting with tool wear",
            "Choose preprocessing per model, using the ablation",
            "Set thresholds from real maintenance costs",
            "Validate on real, time-ordered plant data"])]):
        x = ML + k * (hw + 0.3)
        box(s, x, 1.85, hw, 4.6, fill=CARD, line=BORDER, radius=0.04)
        box(s, x, 1.85, hw, 0.08, fill=ORANGE if k == 0 else NAVY)
        text(s, x + 0.35, 2.15, hw - 0.7, 0.45, title, size=20, bold=True,
             font=H, color=INK)
        bullets(s, x + 0.35, 2.8, hw - 0.7, 3.5, items, size=15,
                dot=ORANGE if k == 0 else NAVY, after=12)
    D.footer(s, PRATIGYA)
    notes(s, "PRATIGYA (about 55 seconds): Our study has some limitations. "
          "First, the test set contains only 68 failures, so the 95 percent "
          f"confidence intervals are about {N['ci_width']:.2f} wide. Second, the "
          "data is synthetic and contains some label noise in the "
          "random-failure flags. Third, we used the same interaction set-up for "
          "every model, although the ablation shows that "
          f"{len(N['inter_losers'])} models do better without it. Fourth, the "
          "elastic net did not converge, and the balanced weights lowered the "
          "cross-validated score of gradient boosting from 0.819 to "
          f"{gb_w:.3f}. For future work, we would model each failure mode "
          "separately, starting with tool wear, choose the preprocessing for "
          "each model based on the ablation, set the decision thresholds from "
          "real maintenance costs, and validate the approach on real, "
          "time-ordered plant data.")

    # 17 · Conclusions ---------------------------------------------------
    s = D.new(dark=True)
    D.header(s, "Conclusions", "What we learned", "Conclusions", dark=True)
    concl = [
        ("RQ1", f"Boosted trees detect rare failures best ({lab(best)} "
                f"{f3(m.loc[best, 'PR-AUC'])}, {lab_lower(second)} "
                f"{f3(m.loc[second, 'PR-AUC'])}, tied); ROC-AUC hides the gap "
                "that PR-AUC shows."),
        ("RQ2", f"Interactions lift only the linear models, which stay at "
                f"{N['lin_inter']:.2f}; PCA hurts {len(N['pca_losers'])} of 11 "
                "models; SMOTE does not beat class weights."),
        ("RQ3", "Families rely on different variables (trees on torque, linear "
                "models on air temperature), and no model handles tool-wear "
                "failures.")]
    for k, (rqk, t) in enumerate(concl):
        y = 1.9 + k * 1.05
        box(s, ML, y, CW, 0.012, fill="2E3B59")
        text(s, ML, y + 0.25, 1.0, 0.4, rqk, size=16, bold=True, font=H,
             color=ORANGE_L)
        text(s, ML + 1.1, y + 0.22, CW - 1.1, 0.8, t, size=17, color=ON_DARK,
             spacing=1.1)
    box(s, ML, 5.25, CW, 1.2, fill="1D2C4D", radius=0.06)
    box(s, ML, 5.25, 0.08, 1.2, fill=ORANGE_L)
    text(s, ML + 0.4, 5.25, CW - 0.6, 1.2, "Judge rare-failure detectors by "
         "PR-AUC and recall per failure mode, not by accuracy.", size=22,
         bold=True, font=H, color=ORANGE_L, anchor="m")
    D.footer(s, JACOPO, dark=True)
    notes(s, "JACOPO (about 50 seconds): To conclude. For RQ1, boosted trees "
          f"are the best detectors of rare failures, with {lab(best)} and "
          f"{lab_lower(second)} statistically tied, and ROC-AUC hides most of the "
          "differences that PR-AUC reveals. For RQ2, interaction terms help "
          "only the linear models, which still stay far below the ensembles; "
          "PCA hurts almost every model, and SMOTE does not beat class "
          "weighting. For RQ3, the model families rely on different variables, "
          "torque for the trees and air temperature for the linear models, and "
          "no model handles tool-wear failures. Our main message is that "
          "detectors of rare failures should be judged with PR-AUC and with "
          "recall for each failure mode, not with accuracy.")

    # 18 · Team ----------------------------------------------------------
    s = D.new()
    D.header(s, "Team contributions", "Who did what", "Conclusions")
    team = [(GIORGIO, "Data cleaning, exploratory analysis, preprocessing "
             "pipeline (encoding, scaling, interactions, PCA variance "
             "analysis), coefficient analysis",
             "LogReg L1 · L2 · Elastic net · Gaussian NB"),
            (PRATIGYA, "Cross-validation and tuning framework, threshold "
             "selection, interaction and PCA ablation, SMOTE comparison",
             "Linear SVM · RBF SVM · k-NN"),
            (JACOPO, "Evaluation and interpretation module: PR and ROC curves, "
             "confusion matrices, importances, significance tests, error "
             "analysis", "Decision tree · Random forest · GB · XGBoost")]
    for k, (name, body, models) in enumerate(team):
        x = ML + k * (cw3 + 0.25)
        box(s, x, 1.85, cw3, 3.3, fill=CARD, line=BORDER, radius=0.04)
        text(s, x + 0.3, 2.1, cw3 - 0.6, 0.4, name, size=19, bold=True, font=H,
             color=INK)
        text(s, x + 0.3, 2.6, cw3 - 0.6, 1.7, body, size=13.5, color=INK2,
             spacing=1.12)
        box(s, x + 0.3, 4.35, cw3 - 0.6, 0.012, fill=RULE)
        text(s, x + 0.3, 4.48, cw3 - 0.6, 0.6, models.upper(), size=11,
             bold=True, color=ORANGE, spacing=1.05)
    text(s, ML, 5.45, CW, 0.4, [[{"t": "Together:  ", "b": True, "c": INK},
         "literature review, weekly meetings, code review through pull "
         "requests, final comparison and this presentation."]], size=14,
         color=INK2)
    text(s, ML, 5.95, CW, 0.4, "As agreed by the whole team, the code was "
         "written with the help of an AI coding assistant (Claude Code); each "
         "report documents this use.", size=12, color=MUTED)
    D.footer(s, "All three members")
    notes(s, "GIORGIO (about 15 seconds): I was responsible for data cleaning, "
          "the exploratory analysis and the preprocessing pipeline, including "
          "the PCA variance analysis, and for the logistic regression and Naive "
          "Bayes models and their coefficient analysis. PRATIGYA (about 15 "
          "seconds): I built the cross-validation and tuning framework and the "
          "threshold selection, ran the interaction and PCA ablation and the "
          "SMOTE comparison, and was responsible for the two SVMs and k-NN. "
          "JACOPO (about 15 seconds): I built the evaluation and interpretation "
          "module, with the curves, confusion matrices, feature importances, "
          "significance tests and error analysis, and I was responsible for the "
          "four tree-based models. GIORGIO (about 15 seconds): Together we did "
          "the literature review, met every week, reviewed each other’s code "
          "through pull requests, and prepared this presentation. As agreed by "
          "the whole team, the code was written with the help of an AI coding "
          "assistant, Claude Code, and each of our reports documents this.")

    # 19 · References / thank you ---------------------------------------
    s = D.new()
    D.header(s, "References", "Thank you — questions?", "Conclusions")
    refs = [
        "Zonta et al. (2020). Predictive maintenance in Industry 4.0: a systematic literature review. Comput. Ind. Eng., 150, 106889.",
        "Carvalho et al. (2019). A systematic literature review of machine learning methods applied to predictive maintenance. Comput. Ind. Eng., 137, 106024.",
        "Matzka (2020). Explainable artificial intelligence for predictive maintenance applications. Proc. AI4I 2020, IEEE, 69–74.",
        "UCI ML Repository. AI4I 2020 Predictive Maintenance Dataset. doi:10.24432/C5HS5C (CC BY 4.0).",
        "Susto et al. (2015). Machine learning for predictive maintenance: a multiple classifier approach. IEEE Trans. Ind. Informatics, 11(3), 812–820.",
        "He & Garcia (2009). Learning from imbalanced data. IEEE TKDE, 21(9), 1263–1284.",
        "Chawla et al. (2002). SMOTE: synthetic minority over-sampling technique. JAIR, 16, 321–357.",
        "Saito & Rehmsmeier (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 10(3), e0118432.",
        "Zou & Hastie (2005). Regularization and variable selection via the elastic net. J. R. Stat. Soc. B, 67(2), 301–320.",
        "Breiman (2001). Random forests. Machine Learning, 45(1), 5–32.",
        "Friedman (2001). Greedy function approximation: a gradient boosting machine. Ann. Statist., 29(5), 1189–1232.",
        "Chen & Guestrin (2016). XGBoost: a scalable tree boosting system. Proc. KDD, 785–794.",
        "Holm (1979). A simple sequentially rejective multiple test procedure. Scand. J. Statist., 6(2), 65–70.",
        "Pedregosa et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12, 2825–2830."]
    colw = (CW - 0.4) / 2
    for col in range(2):
        part = refs[:7] if col == 0 else refs[7:]
        start = 1 if col == 0 else 8
        text(s, ML + col * (colw + 0.4), 1.85, colw, 4.7,
             [[{"t": f"[{start + i}]  ", "b": True, "c": ORANGE},
               {"t": r}] for i, r in enumerate(part)],
             size=11.5, color=INK2, after=6, spacing=1.08)
    D.footer(s, "Code: github.com/pratigya2/Benchmarking-Linear-Kernel-and-Tree-Based")
    notes(s, "GIORGIO (about 10 seconds): These are the main references of our "
          "work, and our code is available in the repository shown at the "
          "bottom. Thank you for your attention; we are happy to take "
          "questions.")

    # ── Backup slides (for Q&A) ─────────────────────────────────────────
    s = D.new(dark=True)
    box(s, 0, 0, 0.18, HGT, fill=ORANGE)
    text(s, ML, 2.7, CW, 0.4, "BACKUP SLIDES", size=14, bold=True,
         color=ORANGE_L)
    text(s, ML, 3.15, CW, 1.0, "Additional outputs for questions", size=36,
         bold=True, font=H, color=ON_DARK)
    text(s, ML, 4.2, CW, 0.5, "PR and ROC curves · all confusion matrices · "
         "threshold and calibration · SHAP · importance agreement · "
         "reproducibility", size=16, color=ON_DARK_2)
    notes(s, "Backup slides: not presented; use them to answer questions.")

    def backup(kicker, title, imgs, caption, who="Team Aliens"):
        imgs = [i for i in imgs if Path(i).exists()]
        if not imgs:
            print(f"Backup slide '{kicker}' skipped: figures not found.")
            return None
        s = D.new()
        D.header(s, f"Backup · {kicker}", title)
        n = len(imgs)
        gw = (CW - 0.3 * (n - 1)) / n
        for k, img in enumerate(imgs):
            picture(s, img, ML + k * (gw + 0.3), 1.8, gw, 4.45)
        text(s, ML, 6.33, CW, 0.4, caption, size=11.5, color=MUTED)
        D.footer(s, who, appendix=True)
        return s

    backup("Curves", "Precision-recall and ROC curves of all eleven models",
           [FG / "07_pr_curves.png", FG / "08_roc_curves.png"],
           "Test set. The three best models by PR-AUC (left) and ROC-AUC "
           "(right) are drawn thick; colours follow the model family.")
    backup("Confusion matrices", "Every model at its CV-selected threshold",
           [FG / "09b_confusion_all.png"],
           "Test set (2,000 rows, 68 failures). Ordered by test PR-AUC; cell "
           "shade is the share of the actual class.")
    backup("Threshold and calibration", f"{lab(best)}: threshold choice and "
           "probability calibration",
           [SF / "s11_threshold.png", FG / "11_calibration.png"],
           "Left: test-set precision, recall and F1 against the threshold; the "
           "dashed line is the threshold chosen on out-of-fold training "
           "predictions, the dotted line is 0.5. Right: reliability diagram.")
    backup("Explainability", f"SHAP values of {lab(best)}",
           [FG / "14_shap_summary.png", FG / "15_shap_bar.png"],
           "TreeExplainer on the 27 pipeline features of the test set. Left: "
           "each dot is a test row (colour = feature value). Right: mean "
           "|SHAP value|.")
    backup("Importance agreement", "Do the models agree on what matters?", [FG / "21_importance_agreement.png",
                                 FG / "18_recall_by_failure_mode.png"],
           "Left: agreement of permutation-importance rankings (6 raw "
           "variables). Right: recall by failure mode with counts.")
    meta = N["meta"]
    s = D.new()
    D.header(s, "Backup · Reproducibility", "One command reproduces every "
             "number and figure")
    lib = meta.get("libraries", {})
    rows = [["Item", "Value"],
            ["Command", "python main.py   (then tools/slide_figures.py, tools/build_deck.py)"],
            ["Seed · split · CV", f"{meta.get('seed')} · 80/20 stratified · "
                                  f"{meta.get('cv_folds')}-fold stratified"],
            ["Python", meta.get("python_version", "")],
            ["Libraries", ", ".join(f"{k} {v}" for k, v in list(lib.items())[:5])],
            ["", ", ".join(f"{k} {v}" for k, v in list(lib.items())[5:])],
            ["Data file MD5", meta.get("data_md5", "")],
            ["Wall-clock time", f"{meta.get('wall_clock_seconds', 0) / 60:.0f} min "
                                f"({meta.get('cpu_model') or meta.get('machine', '')})"]]
    table(s, ML, 1.85, CW, rows, [2.6, CW - 2.6], row_h=0.5, size=13)
    text(s, ML, 6.1, CW, 0.5, "Outputs: outputs/ (metrics, tables, 26 report "
         "figures), outputs/slide_figures/ (the charts in this deck), "
         "results/ (frozen tables).", size=11.5, color=MUTED)
    D.footer(s, "Team Aliens", appendix=True)

    D.finish()
    D.prs.save(dest)
    print(f"Saved {dest} ({len(D.prs.slides)} slides)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    ap.add_argument("--out", default=str(config.ROOT / "presentation.pptx"))
    args = ap.parse_args(argv)
    config.set_out_dir(args.out_dir)
    build(config.OUT_DIR, args.out)


if __name__ == "__main__":
    main()
