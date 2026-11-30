"""
6_plots.py

Confronto delle performance sui 5 seed/fold.

FIGURA 1 - Network layers:
    Network met + miRNA vs met-only network vs miRNA-only network

FIGURA 2 - Feature selection:
    Network met + miRNA vs ANOVA features vs tutte le feature pre-ANOVA

Ogni figura contiene:
    a) MCC - Logistic Regression
    b) MCC - Random Forest
    c) AUC - Logistic Regression
    d) AUC - Random Forest

Visualizzazione:
    - Boxplot: mediana e intervallo interquartile
    - Punti: performance sui singoli seed/fold
    - Linee grigie: collegamento dei risultati dello stesso seed
    - Linea tratteggiata: livello del caso

Output:
    Results/Plots/plot1_network_layers.png / .pdf
    Results/Plots/plot2_feature_selection.png / .pdf
    Results/Plots/summary_table.csv
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURAZIONE
# =============================================================================

RESULTS = (
    "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/Results"
)
BENCH = os.path.join(RESULTS, "Separability_benchmarks")
OUT_DIR = os.path.join(RESULTS, "Plots")
os.makedirs(OUT_DIR, exist_ok=True)

FORMATS = ("png", "pdf")

SHOW_CI = False
CI_CAPSIZE = 3
CI_LINEWIDTH = 1.4
POINT_SIZE = 65

FEATURE_SETS = {
    "network": {
        "label": "Network: met + miRNA",
        "path": os.path.join(RESULTS, "Separability", "scores.csv"),
        "color": "#0072B2",
    },
    "met": {
        "label": "Met-only network",
        "path": os.path.join(
            BENCH, "met_only_networks", "scores.csv"
        ),
        "color": "#5CB470", 
    },
    "mirna": {
        "label": "miRNA-only network",
        "path": os.path.join(
            BENCH, "mirna_only_networks", "scores.csv"
        ),
        "color": "#CC79A7",
    },
    "anova": {
        "label": "ANOVA features",
        "path": os.path.join(BENCH, "anova", "scores.csv"),
        "color": "#E69F00",
    },
    "all": {
        "label": "All features (pre-ANOVA)",
        "path": os.path.join(BENCH, "allfeat", "scores.csv"),
        "color": "#7F7F7F",
    },
}


NETWORK_SETS = ("network", "met", "mirna")
FEATURE_SELECTION_SETS = ("network", "anova", "all")

MODELS = {
    "LogReg": "Logistic Regression",
    "RandomForest": "Random Forest",
}

METRICS = {
    "MCC": 0.0,
    "AUC": 0.5,
}

PANELS = (
    ("a", "MCC", "LogReg"),
    ("b", "MCC", "RandomForest"),
    ("c", "AUC", "LogReg"),
    ("d", "AUC", "RandomForest"),
)

# Stile grafico
INK = "#242424"
MUTED = "#666666"
GRID = "#E7E7E7"
PAIR = "#B9B9B9"
BACKGROUND = "#F7F7F5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# =============================================================================
# CARICAMENTO DATI
# =============================================================================

def load_scores():
    frames = []

    for key, cfg in FEATURE_SETS.items():
        if not os.path.exists(cfg["path"]):
            print(f"[WARN] File assente: {cfg['path']}")
            continue

        df = pd.read_csv(cfg["path"])
        df["set"] = key

        # Supporta sia il nome fold sia seed, se presente nel CSV.
        if "fold" not in df.columns:
            if "seed" in df.columns:
                df = df.rename(columns={"seed": "fold"})
            else:
                raise ValueError(
                    f"{cfg['path']}: manca la colonna 'fold' "
                    "o 'seed'."
                )

        required = {"fold", "model"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{cfg['path']}: colonne mancanti: {missing}"
            )

        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "Nessun scores.csv trovato."
        )

    scores = pd.concat(frames, ignore_index=True)

    # Verifica che ogni coppia set/model/fold sia univoca.
    keys = ["set", "model", "fold"]

    duplicates = scores.duplicated(keys, keep=False)

    if duplicates.any():
        print(
            "[WARN] Ci sono righe duplicate per set/model/fold. "
            "Controllare i CSV prima dell'analisi."
        )
        print(scores.loc[duplicates, keys].to_string(index=False))
        raise ValueError(
            "Impossibile eseguire confronti appaiati con "
            "righe duplicate."
        )

    return scores


def available_sets(scores, requested):
    present = set(scores["set"])
    return [s for s in requested if s in present]


# =============================================================================
# ESTRAZIONE DELLE PERFORMANCE
# =============================================================================

def get_metric_column(scores, metric):
    """
    MCC e AUC sono memorizzati come MCC_test e AUC_test.
    """
    col = f"{metric}_test"

    if col not in scores.columns:
        raise ValueError(
            f"Colonna '{col}' assente nei risultati."
        )

    return col


def get_paired_values(scores, sets, metric, model):
    """
    Matrice:
        righe    = fold/seed
        colonne  = set di feature

    Ogni riga permette di confrontare i set sullo stesso seed.
    """
    col = get_metric_column(scores, metric)

    d = scores[
        scores["set"].isin(sets)
        & (scores["model"] == model)
    ]

    pivot = d.pivot(
        index="fold",
        columns="set",
        values=col,
    )

    # Mantiene l'ordine desiderato dei set.
    pivot = pivot.reindex(columns=sets)

    return pivot.sort_index()


def get_ylim(metric):
    """Limiti degli assi ottimizzati per la leggibilità."""
    if metric == "MCC":
        if SHOW_CI: 
            return -1.0, 1.0
        else: 
            return 0.0, 1.0

    if metric == "AUC":
        if SHOW_CI:
            return 0.0, 1.0
        else:
            return 0.50, 1.0

    raise ValueError(f"Metrica non riconosciuta: {metric}")


# =============================================================================
# STILE DEGLI ASSI
# =============================================================================

def style_axis(ax, metric):
    ax.axhline(
        METRICS[metric],
        color=MUTED,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        zorder=1,
    )

    ax.set_ylabel(metric, color=MUTED, labelpad=8)
    ax.set_ylim(*get_ylim(metric))

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.8,
        zorder=0,
    )
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    ax.tick_params(axis="both", length=0, pad=7)

    ax.set_facecolor("white")


# =============================================================================
# BOXPLOT + PUNTI + LINEE APPAIATE
# =============================================================================

def draw_comparison(ax, scores, sets, metric, model):
    """
    Stripplot: un punto per seed/fold, con CI verticale opzionale.

    SHOW_CI = True  -> mostra i CI disponibili
    SHOW_CI = False -> mostra soltanto i punti

    I punti sono leggermente jitterati orizzontalmente per
    rendere visibili anche osservazioni sovrapposte.
    """
    pivot = get_paired_values(scores, sets, metric, model)
    x = np.arange(len(sets), dtype=float)

    ci_low_col = f"{metric}_test_ci_low"
    ci_high_col = f"{metric}_test_ci_high"

    for i, s in enumerate(sets):
        d = scores[
            (scores["set"] == s)
            & (scores["model"] == model)
        ].set_index("fold").reindex(pivot.index)

        values = pivot[s].astype(float)
        valid = values.notna()
        values = values[valid]

        if values.empty:
            continue

        color = FEATURE_SETS[s]["color"]

        # Jitter deterministico: non cambia tra esecuzioni.
        n = len(values)
        offsets = (
            np.linspace(-0.09, 0.09, n)
            if n > 1 else np.array([0.0])
        )
        x_points = np.full(n, x[i]) + offsets
        y_points = values.to_numpy()

        # CI verticale per ogni seed, se richiesto e disponibile.
        if (
            SHOW_CI
            and ci_low_col in d.columns
            and ci_high_col in d.columns
        ):
            ci_low = d.loc[valid, ci_low_col].astype(float).to_numpy()
            ci_high = d.loc[valid, ci_high_col].astype(float).to_numpy()

            ci_valid = (
                np.isfinite(ci_low)
                & np.isfinite(ci_high)
                & np.isfinite(y_points)
                & (ci_low <= ci_high)
            )

            if ci_valid.any():
                ax.errorbar(
                    x_points[ci_valid],
                    y_points[ci_valid],
                    yerr=np.vstack([
                        y_points[ci_valid] - ci_low[ci_valid],
                        ci_high[ci_valid] - y_points[ci_valid],
                    ]),
                    fmt="none",
                    ecolor=color,
                    elinewidth=CI_LINEWIDTH,
                    capsize=CI_CAPSIZE,
                    capthick=CI_LINEWIDTH,
                    alpha=0.8,
                    zorder=3,
                )

        # Punti del stripplot.
        ax.scatter(
            x_points,
            y_points,
            s=POINT_SIZE,
            color=color,
            edgecolors="white",
            linewidths=1.2,
            alpha=0.95,
            zorder=4,
        )

    # Etichette asse x.
    ax.set_xticks(x)
    ax.set_xticklabels(
        [FEATURE_SETS[s]["label"] for s in sets],
        rotation=0,
        ha="center",
    )

    for i, s in enumerate(sets):
        ax.get_xticklabels()[i].set_color(
            FEATURE_SETS[s]["color"]
        )
        ax.get_xticklabels()[i].set_fontweight("medium")

    style_axis(ax, metric)


# =============================================================================
# CREAZIONE DELLE FIGURE 2x2
# =============================================================================

def plot_comparison(scores, sets_requested, filename, title, subtitle):
    sets = available_sets(scores, sets_requested)

    if SHOW_CI and not filename.endswith("_ci"):
        filename = f"{filename}_ci"

    if len(sets) < 2:
        print(
            f"[WARN] Set insufficienti per '{filename}': {sets}"
        )
        return

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.5, 9.5),
        sharey=False,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.12,
        top=0.82,
        hspace=0.42,
        wspace=0.19,
    )

    for ax, (tag, metric, model) in zip(axes.flat, PANELS):
        draw_comparison(
            ax,
            scores,
            sets,
            metric,
            model,
        )

        ax.set_title(
            f"{tag}  |  {metric} — {MODELS[model]}",
            loc="left",
            color=INK,
            fontweight="bold",
            pad=12,
        )

    fig.suptitle(
        title,
        x=0.09,
        y=0.965,
        ha="left",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )

    fig.text(
        0.09,
        0.925,
        subtitle,
        ha="left",
        fontsize=10,
        color=MUTED,
    )

    # fig.text(
    #     0.09,
    #     0.055,
    #     "Box = mediana e IQR  |  "
    #     "Punti = singoli seed/fold  |  "
    #     "Linee grigie = confronti appaiati  |  "
    #     "Tratteggio = livello del caso",
    #     ha="left",
    #     fontsize=9,
    #     color=MUTED,
    # )

    for ext in FORMATS:
        path = os.path.join(
            OUT_DIR,
            f"{filename}.{ext}",
        )
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
        print(f"[OK] Salvato: {path}")

    plt.close(fig)


# =============================================================================
# TABELLA RIASSUNTIVA E DIFFERENZE APPAIATE
# =============================================================================

def summary_table(scores):
    rows = []

    for model in MODELS:
        for metric in ("MCC", "AUC"):
            pivot = get_paired_values(
                scores,
                available_sets(scores, FEATURE_SETS.keys()),
                metric,
                model,
            )

            if "network" not in pivot.columns:
                continue

            reference = pivot["network"]

            for s in pivot.columns:
                values = pivot[s].dropna()

                row = {
                    "model": model,
                    "metric": metric,
                    "set": FEATURE_SETS[s]["label"],
                    "n_seeds": int(values.count()),
                    "mean": values.mean(),
                    "sd": values.std(ddof=1),
                    "median": values.median(),
                    "q25": values.quantile(0.25),
                    "q75": values.quantile(0.75),
                }

                if s != "network":
                    paired = pivot[[s, "network"]].dropna()
                    diff = paired[s] - paired["network"]

                    row.update({
                        "n_paired": len(diff),
                        "diff_mean_vs_network": diff.mean(),
                        "diff_sd_vs_network": diff.std(ddof=1),
                        "n_seeds_better": int((diff > 0).sum()),
                    })
                else:
                    row.update({
                        "n_paired": len(values),
                        "diff_mean_vs_network": 0.0,
                        "diff_sd_vs_network": 0.0,
                        "n_seeds_better": np.nan,
                    })

                rows.append(row)

    table = pd.DataFrame(rows)

    if not table.empty:
        numeric_cols = table.select_dtypes(
            include="number"
        ).columns
        table[numeric_cols] = table[numeric_cols].round(3)

    path = os.path.join(OUT_DIR, "summary_table.csv")
    table.to_csv(path, index=False)
    print(f"[OK] Salvata tabella: {path}")

    return table


# =============================================================================
# MAIN
# =============================================================================

def main():
    scores = load_scores()

    print("\nSeed/fold disponibili per set:")
    print(
        scores.groupby("set")["fold"]
        .agg(["nunique", "min", "max"])
        .to_string()
    )

    plot_comparison(
        scores=scores,
        sets_requested=NETWORK_SETS,
        filename="plot1_network_layers_ci",
        title="",
        subtitle=(
            ""
        ),
    )

    plot_comparison(
        scores=scores,
        sets_requested=FEATURE_SELECTION_SETS,
        filename="plot2_feature_selection_ci",
        title="Feature selection comparison",
        subtitle=(
            "Network features versus ANOVA-selected "
            "and pre-ANOVA features"
        ),
    )

    table = summary_table(scores)

    if not table.empty:
        print("\nRiepilogo delle performance:")
        with pd.option_context(
            "display.width", 220,
            "display.max_columns", None,
        ):
            print(table.to_string(index=False))

    print(f"\nGrafici e tabella salvati in: {OUT_DIR}")


if __name__ == "__main__":
    main()