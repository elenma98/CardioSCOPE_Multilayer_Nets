"""
7_shap.py

Figura SHAP stile "beeswarm + dependence plot" per i miRNA, con SHAP values
aggregati sui test set delle 5 fold (out-of-fold). Legge i file salvati da
4_separability_test.py (SAVE_SHAP_DATA = True) in Results/Separability/fold{n}/.

Default (SINGLE_FIGURE = True): UN'UNICA figura

    shap_summary.png / .pdf
        griglia di beeswarm: righe = modelli, colonne = classi (SAP, STEMI,
        NSTEMI); stessi miRNA nello stesso ordine in tutti i pannelli,
        asse x condiviso per riga
    shap_summary_stats.csv
        n fold, n campioni, mean |SHAP| per modello, classe e miRNA

Con --separate (o SINGLE_FIGURE = False), per ogni modello e classe:

    shap_figure_<model>_<classe>
        A) beeswarm: un punto per campione di test (5 fold insieme),
           colore = valore del miRNA (basso -> alto)
        B) dependence plot di un miRNA: x = valore originale,
           y = SHAP verso la classe, colore = P(classe) predetta

    shap_dependence_grid_<model>_<classe>
        dependence plot per ogni miRNA nel plot

    shap_stats_<model>_<classe>.csv
        n fold, n campioni, mean |SHAP| per miRNA

Scelta dei miRNA:
    - lista data in input (--mirna, --mirna-file o MIRNA_LIST), oppure
    - automatica: miRNA (prefisso "hsa-") presenti in >= --min-folds fold
      (default 4/5), i --top piu' importanti per mean |SHAP|

Uso:
    python 7_shap.py                                          # automatico, figura unica
    python 7_shap.py --mirna hsa-miR-208b-5p hsa-miR-302a-5p  # tua lista, figura unica
    python 7_shap.py --mirna ... --separate                   # una figura A+B per modello/classe
    python 7_shap.py --model LogReg --cls STEMI --separate \
        --mirna-file mirna.txt --dependence hsa-miR-21-5p
"""

import argparse
import difflib
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# =============================================================================
# CONFIGURAZIONE
# =============================================================================

RESULTS = "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/Results"
SEP_DIR = os.path.join(RESULTS, "Separability")      # OUT_DIR di 4_separability_test.py
OUT_DIR = os.path.join(RESULTS, "Plots", "SHAP")

FOLDS = (1, 2, 3, 4, 5)
CLASSES = ("SAP", "STEMI", "NSTEMI")

MODELS = {
    "LogReg": "Logistic Regression",
    "RandomForest": "Random Forest",
}

# File in SEP_DIR/fold{n}/ (vedi save_shap_data in 4_separability_test.py)
SHAP_FILE = "shap_{model}_{cls}.csv"
XRAW_FILE = "xtest_raw.csv"
PRED_FILE = "pred_{model}.csv"

# Lista usata se non si passano --mirna / --mirna-file.
# Vuota = selezione automatica (MIN_FOLDS / TOP_N).
MIRNA_LIST = [
    "hsa-miR-208a-5p",
]
MIRNA_PREFIX = "hsa-"
MIN_FOLDS = 4
TOP_N = 15

SINGLE_FIGURE = True             # False = figure separate (come --separate)
SORT_BY_IMPORTANCE = True        # False = mantiene l'ordine della lista
FEATURE_UNIT = "expression"      # etichetta asse x del dependence plot
# LABEL_POS = "favours {cls}"      # SHAP > 0
# LABEL_NEG = "against {cls}"      # SHAP < 0

FORMATS = ("png", "pdf")

# Stile
INK = "#242424"
MUTED = "#666666"
GRID = "#E7E7E7"
MISSING = "#BDBDBD"              # valore mancante nel test (prima dell'imputazione)
FOLD_COLORS = ("#0072B2", "#E69F00", "#5CB470", "#CC79A7", "#7F7F7F")
CMAP_FEATURE = LinearSegmentedColormap.from_list(
    "blue_red", ["#0000FF", "#7A00C8", "#FF0000"]
).with_extremes(bad=MISSING)
CMAP_PROBA = plt.get_cmap("plasma")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# =============================================================================
# INPUT
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="SHAP beeswarm + dependence plot (pooled sulle fold)")
    p.add_argument("--model", default="all", choices=list(MODELS) + ["all"])
    p.add_argument("--cls", default="all", choices=list(CLASSES) + ["all"])
    p.add_argument("--mirna", nargs="+", help="lista di miRNA")
    p.add_argument("--mirna-file", help="file di testo, un miRNA per riga")
    p.add_argument("--dependence", help="miRNA per il pannello B (default: il piu' importante)")
    p.add_argument("--min-folds", type=int, default=MIN_FOLDS,
                   help="solo selezione automatica: fold minime in cui il miRNA compare")
    p.add_argument("--top", type=int, default=TOP_N,
                   help="solo selezione automatica: numero massimo di miRNA")
    p.add_argument("--separate", action="store_true",
                   help="una figura A+B (e una griglia) per ogni modello e classe")
    args = p.parse_args()

    mirnas = list(args.mirna or [])
    if args.mirna_file:
        with open(args.mirna_file) as fh:
            mirnas += [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    if not mirnas:
        mirnas = list(MIRNA_LIST)
    args.mirnas = list(dict.fromkeys(mirnas)) or None   # None = selezione automatica
    return args


# =============================================================================
# CARICAMENTO E POOLING
# =============================================================================

def _read(path):
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df


def _to_long(df, value_name):
    tmp = df.copy()
    tmp.index.name = "sample"
    return tmp.reset_index().melt(id_vars="sample", var_name="feature", value_name=value_name)


def load_fold(model, cls, fold):
    """(shap_df, x_raw, proba) del test set di una fold; None se mancano i file."""
    fdir = os.path.join(SEP_DIR, f"fold{fold}")
    shap_path = os.path.join(fdir, SHAP_FILE.format(model=model, cls=cls))
    x_path = os.path.join(fdir, XRAW_FILE)
    pred_path = os.path.join(fdir, PRED_FILE.format(model=model))

    if not (os.path.exists(shap_path) and os.path.exists(x_path)):
        print(f"[WARN] File assenti per {model} / {cls} / fold {fold}")
        return None, None, None

    shap_df = _read(shap_path)
    x_df = _read(x_path).reindex(index=shap_df.index)

    proba = None
    if os.path.exists(pred_path):
        pred = _read(pred_path)
        if cls in pred.columns:
            proba = pred[cls].reindex(shap_df.index)

    return shap_df, x_df, proba


def pool(model, cls, mirnas):
    """Formato lungo: sample, feature, shap, x, proba, fold, color."""
    frames = []
    all_cols = set()

    for fold in FOLDS:
        shap_df, x_df, proba = load_fold(model, cls, fold)
        if shap_df is None:
            continue

        all_cols |= set(shap_df.columns)
        if mirnas is None:
            cols = [c for c in shap_df.columns if str(c).startswith(MIRNA_PREFIX)]
        else:
            cols = [m for m in mirnas if m in shap_df.columns]
        if not cols:
            continue

        s = _to_long(shap_df[cols], "shap")
        x = _to_long(x_df.reindex(columns=cols), "x")
        long = s.merge(x, on=["sample", "feature"], how="left")
        long["proba"] = long["sample"].map(proba) if proba is not None else np.nan
        long["fold"] = fold
        frames.append(long.dropna(subset=["shap"]))

    if not frames:
        return pd.DataFrame(), all_cols

    data = pd.concat(frames, ignore_index=True)

    if (data.groupby(["sample", "feature"])["fold"].nunique() > 1).any():
        print("[WARN] Alcuni campioni compaiono nel test di piu' fold: "
              "saranno plottati piu' volte.")

    # Colore del beeswarm: percentile del valore originale, calcolato sul pool
    data["color"] = data.groupby("feature")["x"].rank(pct=True)
    return data, all_cols


def warn_missing(mirnas, all_cols):
    for m in mirnas:
        if m not in all_cols:
            hint = difflib.get_close_matches(m, list(all_cols), n=3)
            msg = f" Forse: {', '.join(hint)}" if hint else ""
            print(f"[WARN] '{m}' non trovato in nessuna fold.{msg}")


def feature_stats(data, mirnas, min_folds, top):
    stats = data.groupby("feature").agg(
        n_folds=("fold", "nunique"),
        n_samples=("shap", "size"),
        mean_abs_shap=("shap", lambda v: np.abs(v).mean()),
        mean_shap=("shap", "mean"),
    )
    if mirnas is None:
        stats = stats[stats["n_folds"] >= min_folds]
        return stats.sort_values("mean_abs_shap", ascending=False).head(top)
    if SORT_BY_IMPORTANCE:
        return stats.sort_values("mean_abs_shap", ascending=False)
    return stats.reindex([m for m in mirnas if m in stats.index])


# =============================================================================
# PANNELLI
# =============================================================================

def swarm_offsets(x, width=0.4, nbins=70, seed=0):
    """Offset verticali stile beeswarm: impila i punti con SHAP simile."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    span = (x.max() - x.min()) or 1.0
    idx = np.floor((x - x.min()) / span * nbins).astype(int)

    rng = np.random.default_rng(seed)
    off = np.zeros(x.size)
    for b in np.unique(idx):
        members = rng.permutation(np.where(idx == b)[0])
        k = np.arange(members.size)
        off[members] = np.ceil(k / 2) * np.where(k % 2 == 0, 1, -1)
    return off * width / max(np.abs(off).max(), 1)


def _row_label(f, stats):
    n = stats.loc[f, "n_folds"]
    return f if n == len(FOLDS) else f"{f}  ({n}/{len(FOLDS)})"


def draw_beeswarm(ax, data, feats, stats, cls):
    order = feats[::-1]  # piu' importante in alto
    sc = None

    for i, f in enumerate(order):
        ax.axhline(i, color=GRID, lw=0.7, ls=(0, (1, 2)), zorder=1)
        d = data[data["feature"] == f]
        y = i + swarm_offsets(d["shap"].to_numpy(), seed=i)
        sc = ax.scatter(
            d["shap"], y,
            c=d["color"], cmap=CMAP_FEATURE, vmin=0, vmax=1,
            s=14, alpha=0.9, linewidths=0, zorder=3, rasterized=True,
            plotnonfinite=True,
        )

    ax.axvline(0, color="#999999", lw=1.0, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([_row_label(f, stats) for f in order], fontsize=12)
    ax.set_ylim(-1.1, len(order) - 0.4)
    ax.set_xlabel(f"SHAP value (impact on {cls} output)", fontsize=12)

    # ax.text(0.01, 0.01, LABEL_NEG.format(cls=cls), transform=ax.transAxes,
    #         ha="left", va="bottom", fontsize=10, color=INK)
    # ax.text(0.99, 0.01, LABEL_POS.format(cls=cls), transform=ax.transAxes,
    #         ha="right", va="bottom", fontsize=10, color=INK)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return sc


def draw_dependence(ax, data, feat, cls, small=False):
    d = data[data["feature"] == feat].dropna(subset=["x", "shap"])
    size = 12 if small else 18
    sc = None

    if d["proba"].notna().any():
        sc = ax.scatter(
            d["x"], d["shap"],
            c=d["proba"], cmap=CMAP_PROBA, vmin=0, vmax=1,
            s=size, alpha=0.9, linewidths=0, zorder=3, rasterized=True,
        )
    else:
        for j, fold in enumerate(sorted(d["fold"].unique())):
            dd = d[d["fold"] == fold]
            ax.scatter(dd["x"], dd["shap"], color=FOLD_COLORS[j % len(FOLD_COLORS)],
                       s=size, alpha=0.9, linewidths=0, zorder=3,
                       label=f"Fold {fold}", rasterized=True)
        ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax.axhline(0, color=MUTED, ls="--", lw=0.9, zorder=1)

    xlabel = f"{feat} ({FEATURE_UNIT})" if FEATURE_UNIT else feat
    ax.set_xlabel(xlabel, fontsize=10 if small else 12)
    ax.set_ylabel(f"SHAP value for {feat}", fontsize=10 if small else 12)

    fs = 9 if small else 10
    ax.text(0.02, 0.98, LABEL_POS.format(cls=cls), transform=ax.transAxes,
            ha="left", va="top", fontsize=fs, color=INK)
    ax.text(0.02, 0.02, LABEL_NEG.format(cls=cls), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=fs, color=INK)
    return sc


def _feature_colorbar(fig, sc, ax):
    cb = fig.colorbar(sc, ax=ax, aspect=30, pad=0.02, fraction=0.04)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature value", labelpad=-8)
    cb.outline.set_visible(False)


def _proba_colorbar(fig, sc, cls, ax=None, cax=None):
    cb = fig.colorbar(sc, ax=ax, cax=cax, aspect=30, pad=0.03, fraction=0.05)
    cb.set_label(f"Predicted P({cls})")
    cb.outline.set_visible(False)


# =============================================================================
# FIGURE
# =============================================================================

def _save(fig, name):
    for ext in FORMATS:
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"[OK] Salvato: {path}")
    plt.close(fig)


def plot_main_figure(model, cls, data, feats, stats, dep_feat):
    n = len(feats)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(14, max(4.8, 0.42 * n + 2.0)),
        gridspec_kw={"width_ratios": [1.3, 1]},
        constrained_layout=True,
    )

    sc_a = draw_beeswarm(ax_a, data, feats, stats, cls)
    _feature_colorbar(fig, sc_a, ax_a)

    sc_b = draw_dependence(ax_b, data, dep_feat, cls)
    if sc_b is not None:
        _proba_colorbar(fig, sc_b, cls, ax=ax_b)

    for ax, tag in ((ax_a, "A"), (ax_b, "B")):
        ax.set_title(tag, loc="left", fontsize=16, fontweight="bold", pad=10)

    fig.suptitle(f"{cls}  —  {MODELS[model]}", x=0.01, ha="left",
                 fontsize=13, color=MUTED)
    _save(fig, f"shap_figure_{model}_{cls}")


def plot_dependence_grid(model, cls, data, feats):
    n = len(feats)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols + 1.0, 3.8 * nrows),
                             squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.88, wspace=0.38, hspace=0.42)

    sc = None
    for ax, f in zip(axes.flat, feats):
        sc = draw_dependence(ax, data, f, cls, small=True) or sc
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    if sc is not None:
        cax = fig.add_axes([0.9, 0.2, 0.012, 0.6])
        _proba_colorbar(fig, sc, cls, cax=cax)

    fig.suptitle(f"SHAP dependence plots — {cls}, {MODELS[model]}",
                 x=0.07, ha="left", fontsize=14, fontweight="bold", color=INK)
    _save(fig, f"shap_dependence_grid_{model}_{cls}")


def plot_summary(models, classes, pooled, feats, stats):
    """Un'unica figura: righe = modelli, colonne = classi, beeswarm in ogni pannello."""
    n = len(feats)
    nrows, ncols = len(models), len(classes)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5.6 * ncols + 2.5, (0.42 * n + 1.8) * nrows),
        sharex="row", squeeze=False, constrained_layout=True,
    )

    sc = None
    for r, model in enumerate(models):
        for c, cls in enumerate(classes):
            ax = axes[r, c]
            data = pooled.get((model, cls))
            if data is None or data.empty:
                ax.set_axis_off()
                continue
            sc = draw_beeswarm(ax, data, feats, stats, cls) or sc
            ax.set_xlabel("SHAP value" if r == nrows - 1 else "", fontsize=11)
            if c > 0:
                ax.set_yticklabels([])
            ax.set_title(f"{MODELS[model]}  ·  {cls}", loc="left",
                         fontsize=12, fontweight="bold", color=INK, pad=8)

    if sc is not None:
        cb = fig.colorbar(sc, ax=axes, aspect=40, pad=0.01, fraction=0.02)
        cb.set_ticks([0, 1])
        cb.set_ticklabels(["Low", "High"])
        cb.set_label("Feature value", labelpad=-8)
        cb.outline.set_visible(False)

    name = "shap_summary" if len(models) > 1 else f"shap_summary_{models[0]}"
    _save(fig, name)


def overall_stats(pooled, mirnas, min_folds, top):
    """Ordine comune dei miRNA per tutti i pannelli della figura unica."""
    all_data = pd.concat([d for d in pooled.values() if not d.empty], ignore_index=True)
    stats = all_data.groupby("feature").agg(
        n_folds=("fold", "nunique"),
        mean_abs_shap=("shap", lambda v: np.abs(v).mean()),
    )
    if mirnas is None:
        stats = stats[stats["n_folds"] >= min_folds]
        return stats.sort_values("mean_abs_shap", ascending=False).head(top)
    if SORT_BY_IMPORTANCE:
        return stats.sort_values("mean_abs_shap", ascending=False)
    return stats.reindex([m for m in mirnas if m in stats.index])


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    models = list(MODELS) if args.model == "all" else [args.model]
    classes = list(CLASSES) if args.cls == "all" else [args.cls]

    if SINGLE_FIGURE and not args.separate:
        pooled, warned = {}, False
        for model in models:
            for cls in classes:
                data, all_cols = pool(model, cls, args.mirnas)
                if args.mirnas and not warned and all_cols:
                    warn_missing(args.mirnas, all_cols)
                    warned = True
                pooled[(model, cls)] = data

        if all(d.empty for d in pooled.values()):
            raise SystemExit("[ERRORE] Nessun miRNA trovato nei file SHAP.")

        stats = overall_stats(pooled, args.mirnas, args.min_folds, args.top)
        if stats.empty:
            raise SystemExit(f"[ERRORE] Nessun miRNA in >= {args.min_folds} fold.")
        feats = list(stats.index)

        rows = []
        for (model, cls), data in pooled.items():
            if data.empty:
                continue
            st = feature_stats(data[data["feature"].isin(feats)], feats, 0, len(feats))
            rows.append(st.reset_index().assign(model=model, cls=cls))
        table = pd.concat(rows, ignore_index=True)[
            ["model", "cls", "feature", "n_folds", "n_samples", "mean_abs_shap", "mean_shap"]]
        table.round(4).to_csv(os.path.join(OUT_DIR, "shap_summary_stats.csv"), index=False)
        print(table.round(4).to_string(index=False))

        plot_summary(models, classes, pooled, feats, stats)
        return

    for model in models:
        warned = False
        for cls in classes:
            data, all_cols = pool(model, cls, args.mirnas)
            if args.mirnas and not warned and all_cols:
                warn_missing(args.mirnas, all_cols)
                warned = True

            if data.empty:
                print(f"[WARN] {model} / {cls}: nessun miRNA trovato")
                continue

            stats = feature_stats(data, args.mirnas, args.min_folds, args.top)
            if stats.empty:
                print(f"[WARN] {model} / {cls}: nessun miRNA in >= {args.min_folds} fold")
                continue
            feats = list(stats.index)

            print(f"\n{MODELS[model]} - {cls}:")
            print(stats.round(4).to_string())
            stats.round(4).to_csv(os.path.join(OUT_DIR, f"shap_stats_{model}_{cls}.csv"))

            dep = args.dependence
            if dep is None or dep not in feats:
                if dep is not None:
                    print(f"[WARN] '{dep}' non disponibile per il pannello B, uso '{feats[0]}'")
                dep = feats[0]

            plot_main_figure(model, cls, data, feats, stats, dep)
            plot_dependence_grid(model, cls, data, feats)


if __name__ == "__main__":
    main()