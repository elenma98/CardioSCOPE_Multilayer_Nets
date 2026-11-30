
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import f_classif


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

data_path = (
    "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/"
    "Data/CardioSCOPE_CoronaryTranscript_integrated_10062025.xlsx"
)

mirna_combat_path = (
    "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/"
    "Data/mirna_combat_logcpm.csv"
)

output_dir = (
    "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/"
    "Data/TrainTest"
)

os.makedirs(output_dir, exist_ok=True)

id_col = "customerID"
target_col = "Diagnosis"

n_splits = 5
random_state = 42
alpha = 0.05

# Metabolomica
lod_pattern = "<LOD"
max_missing_fraction = 0.30

# miRNA: filtro di prevalenza sui conteggi originali
miRNA_threshold = 1
min_fraction = 0.15


# ============================================================
# 2. CARICAMENTO EXCEL E DEFINIZIONE DELLE FEATURE
# ============================================================

df = pd.read_excel(data_path, header=1)

df = df.dropna(subset=[id_col]).copy()
df = df.reset_index(drop=True)

# Normalizzazione degli ID per l'allineamento
df[id_col] = df[id_col].astype(str).str.strip()

if df[id_col].duplicated().any():
    raise ValueError(
        "customerID duplicati nell'Excel. "
        "Verificare i pazienti ripetuti prima dello split."
    )

if df[target_col].isna().any():
    raise ValueError("Sono presenti diagnosi mancanti.")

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

# Mantiene la definizione originale dei miRNA dall'Excel.
lst_mirna = df.loc[
    :, "hsa-let-7a-2-3p":"hsa-miR-99b-5p"
].columns.tolist()

lst_metabolomics = list(dict.fromkeys(lst_metabolomics))
lst_mirna = list(dict.fromkeys(lst_mirna))

missing_met = [
    c for c in lst_metabolomics if c not in df.columns
]
missing_mirna = [
    c for c in lst_mirna if c not in df.columns
]

if missing_met or missing_mirna:
    raise ValueError(
        f"Metaboliti mancanti: {missing_met}\n"
        f"miRNA mancanti: {missing_mirna}"
    )

print("Numero campioni:", len(df))
print("\nDistribuzione diagnosi:")
print(df[target_col].value_counts())


# ============================================================
# 3. CARICAMENTO miRNA CORRETTI CON COMBAT
# ============================================================

# Assunzione: righe = miRNA, colonne = campioni.
mirna_combat = pd.read_csv(
    mirna_combat_path,
    index_col=0
)

mirna_combat = mirna_combat.T
mirna_combat.index.name = id_col
mirna_combat = mirna_combat.reset_index()

mirna_combat[id_col] = (
    mirna_combat[id_col].astype(str).str.strip()
)

if mirna_combat[id_col].duplicated().any():
    raise ValueError(
        "customerID duplicati nel file miRNA ComBat."
    )

missing_combat_features = [
    c for c in lst_mirna if c not in mirna_combat.columns
]

if missing_combat_features:
    raise ValueError(
        "miRNA mancanti nel file ComBat: "
        f"{missing_combat_features}"
    )

mirna_lookup = mirna_combat.set_index(id_col)

missing_ids = sorted(
    set(df[id_col]) - set(mirna_lookup.index)
)

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} campioni Excel non trovati "
        "nel file ComBat. Verificare il formato dei customerID."
    )

# Riordina i miRNA secondo l'ordine dell'Excel.
# L'indice finale coincide con quello di df.
mirna_matrix = mirna_lookup.reindex(
    df[id_col]
)[lst_mirna].copy()

mirna_matrix.index = df.index

mirna_matrix = mirna_matrix.apply(
    pd.to_numeric, errors="coerce"
)

print("\nNumero miRNA nel file ComBat:", len(lst_mirna))


# ============================================================
# 4. CROSS-VALIDATION
# ============================================================

class_counts = df[target_col].value_counts()

if class_counts.min() < n_splits:
    raise ValueError(
        f"La classe meno numerosa ha {class_counts.min()} "
        f"campioni: non è possibile usare {n_splits} fold."
    )

skf = StratifiedKFold(
    n_splits=n_splits,
    shuffle=True,
    random_state=random_state
)

# Split generato una sola volta e poi riutilizzato
folds = list(skf.split(df, df[target_col]))

# Verifica 1: ogni paziente compare in UN SOLO test set
all_test_ids = np.concatenate(
    [df.loc[test_idx, id_col].to_numpy() for _, test_idx in folds]
)
if len(all_test_ids) != len(df) or len(set(all_test_ids)) != len(df):
    raise ValueError("Pazienti ripetuti o mancanti nei test set.")

# Verifica 2: nessuna sovrapposizione train/test all'interno di ciascun fold
for f, (train_idx, test_idx) in enumerate(folds, start=1):
    if not set(df.loc[train_idx, id_col]).isdisjoint(df.loc[test_idx, id_col]):
        raise ValueError(f"Fold {f}: pazienti presenti sia in train che in test.")

# Salva l'assegnazione paziente -> fold di test (riutilizzabile)
fold_assignment = df[[id_col, target_col]].copy()
fold_assignment["test_fold"] = 0
for f, (_, test_idx) in enumerate(folds, start=1):
    fold_assignment.loc[test_idx, "test_fold"] = f

fold_assignment.to_csv(
    os.path.join(output_dir, "fold_assignment.csv"), index=False
)
print(fold_assignment.groupby(["test_fold", target_col]).size().unstack())

for fold, (train_idx, test_idx) in enumerate(folds, start=1):

    print(f"\n{'=' * 60}")
    print(f"FOLD {fold}")
    print(f"{'=' * 60}")

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    y_train = train[target_col]

    # ========================================================
    # 5. PREPROCESSING METABOLOMICA
    # ========================================================

    # Tratta <LOD come valore mancante.
    # Non usa la diagnosi per sostituire il valore.
    X_met_train = train[lst_metabolomics].copy()
    X_met_test = test[lst_metabolomics].copy()

    X_met_train = X_met_train.replace(
        r"^\s*<LOD\s*$", np.nan, regex=True
    )
    X_met_test = X_met_test.replace(
        r"^\s*<LOD\s*$", np.nan, regex=True
    )

    X_met_train = X_met_train.apply(
        pd.to_numeric, errors="coerce"
    )
    X_met_test = X_met_test.apply(
        pd.to_numeric, errors="coerce"
    )

    # Evita valori infiniti.
    X_met_train = X_met_train.replace(
        [np.inf, -np.inf], np.nan
    )
    X_met_test = X_met_test.replace(
        [np.inf, -np.inf], np.nan
    )

    # Elimina feature completamente mancanti nel train.
    valid_met = X_met_train.columns[
        X_met_train.notna().any(axis=0)
    ].tolist()

    X_met_train = X_met_train[valid_met]
    X_met_test = X_met_test[valid_met]

    # Filtro missingness stimato SOLO sul train.
    missing_fraction = X_met_train.isna().mean()

    kept_met = missing_fraction[
        missing_fraction <= max_missing_fraction
    ].index.tolist()

    X_met_train = X_met_train[kept_met]
    X_met_test = X_met_test[kept_met]

    # Imputazione: fit sul train, transform sul test.
    if kept_met:
        imputer_met = SimpleImputer(strategy="median")

        X_met_train = pd.DataFrame(
            imputer_met.fit_transform(X_met_train),
            columns=kept_met,
            index=train.index
        )

        X_met_test = pd.DataFrame(
            imputer_met.transform(X_met_test),
            columns=kept_met,
            index=test.index
        )
    else:
        X_met_train = pd.DataFrame(index=train.index)
        X_met_test = pd.DataFrame(index=test.index)

        # ========================================================
    # 6. PREPROCESSING miRNA
    # ========================================================

    # 6.1 Conteggi originali dall'Excel: servono SOLO per il filtro
    raw_mirna_train = df.loc[train.index, lst_mirna].apply(
        pd.to_numeric, errors="coerce"
    )

    # 6.2 Filtro di prevalenza calcolato esclusivamente sul train
    fractions = (
        raw_mirna_train.gt(miRNA_threshold)
        .groupby(y_train.to_numpy())
        .mean()
    )

    keep_mirna = fractions.ge(min_fraction).any(axis=0)
    selected_mirna = fractions.columns[keep_mirna].tolist()

    # 6.3 Valori normalizzati/ComBat: usati per l'analisi
    X_mirna_train = mirna_matrix.loc[train.index, selected_mirna].copy()
    X_mirna_test = mirna_matrix.loc[test.index, selected_mirna].copy()

    # 6.4 Rimuove i miRNA completamente mancanti nel train
    valid_mirna = X_mirna_train.columns[
        X_mirna_train.notna().any(axis=0)
    ].tolist()

    X_mirna_train = X_mirna_train[valid_mirna]
    X_mirna_test = X_mirna_test[valid_mirna]

    # 6.5 Imputazione: parametri stimati esclusivamente sul train
    if valid_mirna:
        imputer_mirna = SimpleImputer(strategy="median")

        X_mirna_train = pd.DataFrame(
            imputer_mirna.fit_transform(X_mirna_train),
            columns=valid_mirna,
            index=train.index
        )

        X_mirna_test = pd.DataFrame(
            imputer_mirna.transform(X_mirna_test),
            columns=valid_mirna,
            index=test.index
        )
    else:
        X_mirna_train = pd.DataFrame(index=train.index)
        X_mirna_test = pd.DataFrame(index=test.index)

    # ========================================================
    # 7. CONCATENAZIONE DEI LAYER
    # ========================================================

    X_train = pd.concat(
        [X_met_train, X_mirna_train], axis=1
    )

    X_test = pd.concat(
        [X_met_test, X_mirna_test], axis=1
    )

    X_test = X_test.reindex(columns=X_train.columns)

    if X_train.shape[1] == 0:
        raise ValueError(
            f"Fold {fold}: nessuna feature disponibile."
        )

    if X_train.isna().any().any():
        raise ValueError(
            f"Fold {fold}: NaN residui nel train."
        )

    if X_test.isna().any().any():
        raise ValueError(
            f"Fold {fold}: NaN residui nel test."
        )

    # ========================================================
    # 8. ANOVA: SOLO SUL TRAIN
    # ========================================================

    # Elimina feature costanti nel train.
    non_constant = X_train.nunique(dropna=False) > 1

    X_train = X_train.loc[:, non_constant]
    X_test = X_test.loc[:, X_train.columns]

    # Benchmark "allfeat": feature dopo il preprocessing, prima dell'ANOVA
    allfeat_dir = os.path.join(os.path.dirname(output_dir), "Benchmarks", f"allfeat_fold{fold}")
    os.makedirs(allfeat_dir, exist_ok=True)
    pd.concat([train[[id_col, target_col]], X_train], axis=1).to_csv(
        os.path.join(allfeat_dir, "train.csv"), index=False)
    pd.concat([test[[id_col, target_col]], X_test], axis=1).to_csv(
        os.path.join(allfeat_dir, "test.csv"), index=False)

    if X_train.shape[1] == 0:
        raise ValueError(
            f"Fold {fold}: tutte le feature sono costanti."
        )

    F_values, p_values = f_classif(X_train, y_train)

    # Mantiene il criterio originale p < 0.05.
    valid_p = np.isfinite(p_values)

    selected = X_train.columns[
        valid_p & (p_values < alpha)
    ].tolist()

    # Salva tutti i risultati ANOVA per audit.
    anova_results = pd.DataFrame({
        "feature": X_train.columns,
        "F_statistic": F_values,
        "p_value": p_values
    }).sort_values("p_value", na_position="last")

    anova_results["selected"] = (
        anova_results["p_value"] < alpha
    ) & np.isfinite(anova_results["p_value"])

    if not selected:
        print(
            f"Fold {fold}: nessuna feature con p < {alpha}. "
            "Train/test non salvati perché non esistono "
            "feature selezionate."
        )
        continue

    # Il test riceve esclusivamente le feature selezionate
    # nel train. Nessuna ANOVA viene calcolata sul test.
    X_train_selected = X_train[selected]
    X_test_selected = X_test[selected]

    n_mirna = sum(c in lst_mirna for c in selected)
    n_met = sum(c in lst_metabolomics for c in selected)

    print(
        f"Fold {fold}: {len(selected)} feature selezionate "
        f"({n_mirna} miRNA, {n_met} metaboliti)"
    )
    print("Feature:", selected)

    # ========================================================
    # 9. SALVATAGGIO TRAIN E TEST
    # ========================================================

    df_train_out = pd.concat(
        [
            train[[id_col, target_col]],
            X_train_selected
        ],
        axis=1
    )

    df_test_out = pd.concat(
        [
            test[[id_col, target_col]],
            X_test_selected
        ],
        axis=1
    )

    df_train_out.to_csv(
        os.path.join(output_dir, f"train_fold{fold}.csv"),
        index=False
    )

    df_test_out.to_csv(
        os.path.join(output_dir, f"test_fold{fold}.csv"),
        index=False
    )

print("\nCross-validation completata.")
