"""
5_benchmarks.py

Benchmark del separability test (4_separability_test.py) con set di feature diversi.
Stessi fold, stessi modelli (RF + LogReg), stesse metriche, stessi output SHAP.

STEP 1 - costruzione dei dataset in Data/Benchmarks/{benchmark}_fold{n}/{train,test}.csv
  met_only_networks_fold{n}     solo i metaboliti selezionati dalle reti del fold
  mirna_only_networks_fold{n}   solo i miRNA selezionati dalle reti del fold
  anova_fold{n}                 tutte le feature selezionate dall'ANOVA (nessuna selezione da rete)
  allfeat_fold{n}               tutte le feature dopo il preprocessing, prima dell'ANOVA
                                -> scritto dallo script di split (questo script verifica che esista)

STEP 2 - separability test su ciascun benchmark
  Results/Separability_benchmarks/{benchmark}/...    stessi output di 4_separability_test.py
  Results/Separability_benchmarks/benchmark_summary.csv / .png   confronto tra benchmark

Il riferimento (feature di rete, metaboliti + miRNA) e' letto da Results/Separability/scores.csv
se esiste: non viene ricalcolato.

Uso:
  python3 5_benchmarks.py --task 2              un benchmark (indice in BENCHMARKS, per SLURM array)
  python3 5_benchmarks.py --benchmark anova     un benchmark per nome
  python3 5_benchmarks.py --compare             solo tabella/figura di confronto
  python3 5_benchmarks.py                       tutti i benchmark in sequenza + confronto

Indici di --task: 0 met_only_networks, 1 mirna_only_networks, 2 allfeat, 3 anova
"""

import argparse
import importlib.util
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
#  import di 4_separability_test.py (il nome inizia con una cifra)
# -----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_spec = importlib.util.spec_from_file_location(
    "separability_test", os.path.join(HERE, "4_separability_test.py"))
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

NETWORK_FEATURES = st.fold_features          # set() delle feature di rete del fold
TRAINTEST_DIR = st.DATA_DIR                   # Data/TrainTest
REFERENCE_DIR = st.OUT_DIR                    # Results/Separability

BENCH_DATA_DIR = os.path.join(os.path.dirname(TRAINTEST_DIR), "Benchmarks")       # Data/Benchmarks
BENCH_RES_DIR = os.path.join(os.path.dirname(st.OUT_DIR), "Separability_benchmarks")
os.makedirs(BENCH_DATA_DIR, exist_ok=True)
os.makedirs(BENCH_RES_DIR, exist_ok=True)

ID_COL = "customerID"
NON_FEATURE_COLS = {ID_COL, st.DIAGNOSIS_COL}


def is_mirna(feature):
    return feature.startswith("hsa-")


def fold_dir(name, fold):
    return os.path.join(BENCH_DATA_DIR, f"{name}_fold{fold}")


# =============================================================================
#  SET DI FEATURE (partono dai file ANOVA in Data/TrainTest)
# =============================================================================
def network_metabolites(feats_all, fold, cols):
    return [f for f in NETWORK_FEATURES(feats_all, fold) if not is_mirna(f)]


def network_mirna(feats_all, fold, cols):
    return [f for f in NETWORK_FEATURES(feats_all, fold) if is_mirna(f)]


def all_anova(feats_all, fold, cols):
    return cols


BENCHMARKS = {
    "met_only_networks":   {"label": "Rete - metaboliti", "select": network_metabolites},
    "mirna_only_networks": {"label": "Rete - miRNA",      "select": network_mirna},
    "allfeat":             {"label": "Tutte (pre-ANOVA)", "select": None},   # dallo script di split
    "anova":               {"label": "Tutte ANOVA",       "select": all_anova},
}
REFERENCE = ("network", "Rete - tutte", REFERENCE_DIR)


# =============================================================================
#  STEP 1 - DATASET
# =============================================================================
def build_datasets(feats_all, names):
    """Costruisce solo i dataset dei benchmark in names (ogni task SLURM scrive solo i suoi)."""
    print("\n" + "=" * st.W)
    print(f" COSTRUZIONE DATASET in {BENCH_DATA_DIR}")
    print("=" * st.W)
    for fold in range(1, st.N_FOLDS + 1):
        train = pd.read_csv(os.path.join(TRAINTEST_DIR, st.TRAIN_FILE.format(fold=fold)))
        test = pd.read_csv(os.path.join(TRAINTEST_DIR, st.TEST_FILE.format(fold=fold)))
        cols = [c for c in train.columns if c not in NON_FEATURE_COLS and c in test.columns]

        for name in names:
            cfg = BENCHMARKS[name]
            out = fold_dir(name, fold)
            if cfg["select"] is None:
                ok = all(os.path.exists(os.path.join(out, f)) for f in ("train.csv", "test.csv"))
                status = "presente" if ok else "MANCANTE: rilanciare lo script di split"
                print(f"  {name}_fold{fold:<3} {status}")
                continue

            selected = cfg["select"](feats_all, fold, cols)
            missing = [f for f in selected if f not in cols]
            if missing:
                print(f"  [warn] {name} fold {fold}: feature assenti nei dati, ignorate: {missing}")
            selected = [f for f in selected if f in cols]
            if not selected:
                raise ValueError(f"{name} fold {fold}: nessuna feature nel set.")

            os.makedirs(out, exist_ok=True)
            keep = [ID_COL, st.DIAGNOSIS_COL] + selected
            train[keep].to_csv(os.path.join(out, "train.csv"), index=False)
            test[keep].to_csv(os.path.join(out, "test.csv"), index=False)
            n_mirna = sum(map(is_mirna, selected))
            print(f"  {name}_fold{fold:<3} {len(selected):>4} feature "
                  f"({len(selected) - n_mirna} metaboliti, {n_mirna} miRNA)")


# =============================================================================
#  STEP 2 - SEPARABILITY TEST
# =============================================================================
def features_in_file(feats_all, fold):
    """Il set di feature e' il contenuto del file di train del benchmark."""
    path = os.path.join(st.DATA_DIR, st.TRAIN_FILE.format(fold=fold))
    return [c for c in pd.read_csv(path, nrows=0).columns if c not in NON_FEATURE_COLS]


def run_benchmark(name, cfg):
    for fold in range(1, st.N_FOLDS + 1):
        if not os.path.exists(os.path.join(fold_dir(name, fold), "train.csv")):
            # errore esplicito: il task SLURM risulta FAILED invece di finire "vuoto"
            raise FileNotFoundError(f"{name}: dati del fold {fold} assenti in {BENCH_DATA_DIR}")

    out_dir = os.path.join(BENCH_RES_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    # 4_separability_test.py legge questi globali al momento della chiamata
    st.DATA_DIR = BENCH_DATA_DIR
    st.TRAIN_FILE = os.path.join(f"{name}_fold{{fold}}", "train.csv")
    st.TEST_FILE = os.path.join(f"{name}_fold{{fold}}", "test.csv")
    st.OUT_DIR = out_dir
    st.fold_features = features_in_file

    print("\n\n" + "#" * st.W)
    print(f"#  BENCHMARK: {name}  ({cfg['label']})")
    print("#" * st.W)
    st.main()


# =============================================================================
#  CONFRONTO
# =============================================================================
SUMMARY_METRICS = {"MCC": "MCC_test", "AUC": "AUC_test", "Bal. acc.": "balanced_accuracy"}


def collect_scores():
    sources = [REFERENCE] + [(n, c["label"], os.path.join(BENCH_RES_DIR, n))
                             for n, c in BENCHMARKS.items()]
    frames = []
    for name, label, folder in sources:
        path = os.path.join(folder, "scores.csv")
        if not os.path.exists(path):
            print(f"  [warn] {path} assente: '{name}' escluso dal confronto")
            continue
        frames.append(pd.read_csv(path).assign(benchmark=name, label=label))
    return pd.concat(frames, ignore_index=True)


def summarize(scores):
    agg = {"n_features": ("n_features", "mean")}
    for short, col in SUMMARY_METRICS.items():
        agg[f"{short} mean"] = (col, "mean")
        agg[f"{short} sd"] = (col, "std")
    order = list(dict.fromkeys(scores["label"]))
    return (scores.groupby(["label", "model"], sort=False).agg(**agg)
                  .reindex(pd.MultiIndex.from_product([order, st.MODELS],
                                                      names=["benchmark", "model"]))
                  .dropna(how="all")
                  .round(3))


def plot_summary(scores, path):
    labels = list(dict.fromkeys(scores["label"]))
    metrics = ("MCC", "AUC")
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.5 * len(metrics), 5), squeeze=False)
    offset = dict(zip(st.MODELS, (-0.15, 0.15)))
    for ax, short in zip(axes[0], metrics):
        col = SUMMARY_METRICS[short]
        for model in st.MODELS:
            sty = st.MODEL_STYLE[model]
            for i, lab in enumerate(labels):
                v = scores.loc[(scores["label"] == lab) & (scores["model"] == model), col].astype(float)
                if v.empty:
                    continue
                x = i + offset[model]
                ax.scatter(np.full(len(v), x), v, s=18, color=sty["color"], alpha=0.45, zorder=3)
                ax.vlines(x, v.mean() - v.std(), v.mean() + v.std(),
                          color=sty["color"], lw=4, zorder=2, capstyle="round")
                ax.scatter(x, v.mean(), s=110, marker=sty["marker"], color=sty["color"],
                           edgecolor="white", linewidth=1.5, zorder=4,
                           label=st.MODEL_LABEL[model] if i == 0 else None)
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel(short, color=st.INK_MUTED)
        ax.grid(axis="y", color=st.GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="both", colors=st.INK_MUTED, length=0)
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def compare():
    scores = collect_scores()
    summary = summarize(scores)
    summary.to_csv(os.path.join(BENCH_RES_DIR, "benchmark_summary.csv"))
    plot_summary(scores, os.path.join(BENCH_RES_DIR, "benchmark_summary.png"))

    print("\n\n" + "=" * st.W)
    print(" CONFRONTO BENCHMARK - test fold, media e sd sui fold")
    print("=" * st.W)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string())
    print(f"\n  Risultati salvati in {BENCH_RES_DIR}")


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark del separability test")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--task", type=int, choices=range(len(BENCHMARKS)),
                   help="indice del benchmark (es. $SLURM_ARRAY_TASK_ID)")
    g.add_argument("--benchmark", choices=list(BENCHMARKS), help="nome del benchmark")
    g.add_argument("--compare", action="store_true",
                   help="solo confronto tra benchmark dai scores.csv esistenti")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.compare:
        compare()
        sys.exit(0)

    if args.task is not None:
        names = [list(BENCHMARKS)[args.task]]
    elif args.benchmark:
        names = [args.benchmark]
    else:
        names = list(BENCHMARKS)

    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    if job:
        print(f"SLURM job {job}, task {os.environ.get('SLURM_ARRAY_TASK_ID', '-')}: {names}")

    build_datasets(pd.read_csv(st.FEATURES_FILE), names)
    for name in names:
        run_benchmark(name, BENCHMARKS[name])

    if len(names) == len(BENCHMARKS):     # esecuzione locale completa
        compare()