"""
main.py

Per ogni fold di training:
  1. carica train_fold{n}.csv e controlla le feature e i campioni per diagnosi
  2. per ogni diagnosi (codici 1.0, 3.0, 4.0), STABILITY SELECTION:
     N_ITER ricampionamenti (subsampling all'80% senza reinserimento, oppure
     bootstrap), rete di Pearson a ogni iterazione, conteggio degli archi
     selezionati
  3. tiene gli archi con stability score >= STABILITY_THR e li salva

File salvati per ogni (fold, diagnosi):
  edges_pearson_stable_{diag}_seed{n}.csv   archi stabili
  stability_all_{diag}_seed{n}.csv          coppie selezionate almeno una volta
e alla fine:
  stable_edges_summary.csv                  numero di archi stabili per fold/diagnosi

Le funzioni sono in network_utils.py.
"""

import os

import numpy as np
import pandas as pd

from network_utils import *


# =============================================================================
#  CONFIGURAZIONE
# =============================================================================
DATA_DIR = "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/Data/TrainTest"
RESULTS_DIR = "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/Results/Edges"
os.makedirs(RESULTS_DIR, exist_ok=True)
N_FOLDS = 5

DIAGNOSIS_COL = "Diagnosis"

DIAGNOSIS = {
    1.0: "SAP",
    3.0: "STEMI",
    4.0: "NSTEMI",
}

# ---- stability selection
N_ITER = 1000                   # iterazioni di ricampionamento
RESAMPLING = "bootstrap"      # "subsample" (senza reinserimento) o "bootstrap"
SUBSAMPLE_FRAC = 0.80         # frazione di campioni (solo per "subsample")
STABILITY_THR = 0.60          # arco tenuto se selezionato in >= 60% iterazioni

# ---- criterio per l'arco a ogni iterazione
# correzione per gruppo: (metodo, alpha). Metodi: "fdr_bh", "bonferroni", ...
CORRECTION = {
    "met-met":     ("fdr_bh", 0.05),
    "mirna-mirna": ("fdr_bh", 0.05),
    "met-mirna":   ("fdr_bh", 0.05),
}
pearson_threshold = None   # |r| minimo (None = solo correzione)

min_samples = 10              # minimo di osservazioni complete per coppia

lst_metabolomics = [
    'VLDL-C', 'IDL-C', 'LDL-C', 'HDL-C',
    'VLDL-TG', 'IDL-TG', 'LDL-TG', 'HDL-TG',
    'VLDL-P (nmol/L)', 'LDL-P (nmol/L)', 'HDL-P (μmol/L)',
    'Glyc-B (μmol/L)', 'Glyc-F (μmol/L)', 'Glyc-A (μmol/L)',
    '3-Hydroxybutyrate', 'Acetate', 'Acetone', 'Alanine',
    'Creatinine', 'Creatine', 'Glucose(mmol/L)', 'Glutamate',
    'Glutamine', 'Glycerol', 'Glycine', 'Histidine', 'Lactate',
    'Proline', 'Pyruvate', 'Tyrosine', 'Valine', 'Isoleucine',
    'Leucine', 'EC', 'FC', 'PL', 'PC', 'SM', 'LPC', 'PUFA',
    'LA', 'SFA', 'w6+w7', 'w9', 'w3', 'DHA', 'ARA+EPA'
]

display_cols = ["feature1", "feature2", "weight", "sign", "stability", "r_full"]


def main():

    # =========================================================================
    #  1. CARICAMENTO DEI 10 FOLD
    # =========================================================================
    dfs = {}
    for fold in range(1, N_FOLDS + 1):
        dfs[fold] = pd.read_csv(f"{DATA_DIR}/train_fold{fold}.csv")

    # =========================================================================
    #  2. CONTROLLO DELLE FEATURE E DEI CAMPIONI PER DIAGNOSI
    # =========================================================================
    for fold in range(1, N_FOLDS + 1):
        df = dfs[fold]
        met_present, mirna_present = get_feature_lists(df, lst_metabolomics)
        diag_codes = pd.to_numeric(df[DIAGNOSIS_COL], errors="coerce")

        print(f"\n---- Fold {fold}")
        print("met:", len(met_present))
        print("mirna:", len(mirna_present))
        print("campioni:", ", ".join(
            f"{name} ({code:g})={(diag_codes == code).sum()}"
            for code, name in DIAGNOSIS.items()))

        other = sorted(set(diag_codes.dropna().unique()) - set(DIAGNOSIS))
        if other:
            print(f"  [warn] diagnosi non previste, ignorate: {other}")

    # =========================================================================
    #  3. STABILITY SELECTION PER FOLD E DIAGNOSI
    # =========================================================================
    stability_by_seed = {}      # {seed: {diag: DataFrame}}
    stable_edges_by_seed = {}   # {seed: {diag: DataFrame}}
    summary = []

    resampling_info = (
        f"subsampling {int(SUBSAMPLE_FRAC * 100)}%" if RESAMPLING == "subsample"
        else "bootstrap"
    )

    for seed in range(1, N_FOLDS + 1):

        print(f"\n{'=' * 60}")
        print(f"SEED {seed}")
        print(f"{'=' * 60}")

        rng = np.random.default_rng(seed)
        df_fold = dfs[seed]
        diag_codes = pd.to_numeric(df_fold[DIAGNOSIS_COL], errors="coerce")

        stability_by_seed[seed] = {}
        stable_edges_by_seed[seed] = {}

        for code, diag in DIAGNOSIS.items():

            df_diag = df_fold[diag_codes == code].reset_index(drop=True)

            print(f"\n  --- {diag}: stability selection "
                  f"({N_ITER} iter, {resampling_info}, thr={STABILITY_THR}) "
                  f"- {len(df_diag)} campioni ---")

            if len(df_diag) < min_samples:
                print(f"  [warn] {diag}: campioni insufficienti, saltato")
                continue

            stability, stable_edges = stability_selection(
                df=df_diag,
                lst_metabolomics=lst_metabolomics,
                n_iter=N_ITER,
                frac=SUBSAMPLE_FRAC,
                stability_thr=STABILITY_THR,
                resampling=RESAMPLING,
                correction=CORRECTION,
                pearson_threshold=pearson_threshold,
                min_samples=min_samples,
                rng=rng,
                verbose=False,
            )

            stability_by_seed[seed][diag] = stability
            stable_edges_by_seed[seed][diag] = stable_edges

            row = {"seed": seed, "diagnosis": diag, "code": code,
                   "n_samples": len(df_diag)}
            for group in GROUPS:
                e = stable_edges[stable_edges["group"] == group]
                n_pos = (e["sign"] == "positive").sum()
                n_neg = (e["sign"] == "negative").sum()
                row[group] = len(e)
                print(f"\n  {group}: {len(e)} archi stabili (+{n_pos} / -{n_neg})")
                if len(e) > 0:
                    print(e[display_cols].to_string(index=False))
            summary.append(row)

            stable_edges.to_csv(
                os.path.join(RESULTS_DIR, f"edges_pearson_stable_{diag}_seed{seed}.csv"), index=False)
            stability.to_csv(
                os.path.join(RESULTS_DIR, f"stability_all_{diag}_seed{seed}.csv"), index=False)

    # =========================================================================
    #  RIEPILOGO
    # =========================================================================
    df_summary = pd.DataFrame(summary)
    print("\n\n=== ARCHI STABILI PER FOLD E DIAGNOSI ===")
    print(df_summary.to_string(index=False))
    df_summary.to_csv(os.path.join(RESULTS_DIR, "stable_edges_summary.csv"), index=False)

    return stability_by_seed, stable_edges_by_seed


if __name__ == "__main__":
    stability_by_seed, stable_edges_by_seed = main()