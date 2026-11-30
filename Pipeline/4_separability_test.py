"""
4_separability_test.py

Separability test delle feature estratte dalle reti multilayer.

Per ogni fold:
  1. feature set = set() dei nodi selezionati da 3_features_selection.py
     nelle 3 reti (SAP, STEMI, NSTEMI) di quel fold
  2. carica train_fold{n}.csv / test_fold{n}.csv, tiene solo le 3 diagnosi
  3. Random Forest e Logistic Regression con le classi di pipelines.py
     (imputazione + scaling fittati sul train, tuning in CV sul train)
  4. sul test fold: MCC, balanced accuracy, tabella di contingenza
  5. SHAP: TreeExplainer (RF, calcolato dentro run_rf) e LinearExplainer (LR)

File salvati in OUT_DIR:
  fold{n}/shap_rf.png, fold{n}/shap_logreg.png       beeswarm per classe
  fold{n}/contingency_{model}.csv                    tabella di contingenza del fold
  contingency_{model}_all_folds.csv                  somma delle tabelle sui fold
  contingency_tables.png                             tutte le tabelle in un'unica figura
  shap_importance_{model}.csv                        mean |SHAP| per fold, feature e classe
  shap_ranking_{model}.csv                           mean |SHAP| medio sui fold
  scores.csv                                         MCC, AUC e balanced accuracy per fold e modello

  Dati per i plot SHAP pooled (8_shap_figure.py), se SAVE_SHAP_DATA = True:
  fold{n}/shap_{model}_{classe}.csv     SHAP per campione del test (una riga per campione)
  fold{n}/xtest_raw.csv                 valori del test in scala originale (pre imputazione/scaling)
  fold{n}/xtest_proc_{model}.csv        valori del test come visti dal modello
  fold{n}/pred_{model}.csv              y_true, y_pred e probabilita' predette per classe
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from ml_models import LogisticRegressionPipeline, RandomForestPipeline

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

# =============================================================================
#  CONFIGURAZIONE
# =============================================================================
FEATURES_FILE = os.path.join(os.path.dirname(RESULTS_DIR), "Features", "features_all.csv")
OUT_DIR = os.path.join(os.path.dirname(RESULTS_DIR), "Separability")
os.makedirs(OUT_DIR, exist_ok=True)
 
TRAIN_FILE = "train_fold{fold}.csv"
TEST_FILE = "test_fold{fold}.csv"
 
SEED = 42
MAX_DISPLAY = 20                       # feature mostrate nei beeswarm
CLASSES = sorted(DIAGNOSIS.values())   # stesso ordine di LabelEncoder e LogisticRegression.classes_
SHAP_ORDER = ("SAP", "STEMI", "NSTEMI")   # ordine verticale dei pannelli nei beeswarm
MODELS = ("RandomForest", "LogReg")
 
# griglia di C per la LogReg (valori molto piu' piccoli azzerano i coefficienti)
LR_C_GRID = np.logspace(-3, 2, 11)

# Salvataggio degli SHAP per campione (servono a 8_shap_figure.py)
SAVE_SHAP_DATA = True
# Colonna con l'ID del paziente nei CSV train/test. Se None, l'ID diventa
# "fold{n}_test_{riga}" (unico tra le fold, ma non riconducibile al paziente).
SAMPLE_ID_COL = None
 
warnings.filterwarnings("ignore", category=FutureWarning)
 
 
# =============================================================================
#  DATI
# =============================================================================
def fold_features(feats_all, fold):
    """set() delle feature selezionate nelle 3 reti del fold."""
    return sorted(set(feats_all.loc[feats_all["seed"] == fold, "node"]))
 
 
def load_split(path, features, prefix):
    df = pd.read_csv(path)
    if SAMPLE_ID_COL and SAMPLE_ID_COL in df.columns:
        df.index = df[SAMPLE_ID_COL].astype(str)
    else:
        df.index = [f"{prefix}_{i}" for i in df.index]
    codes = pd.to_numeric(df[DIAGNOSIS_COL], errors="coerce")
    mask = codes.isin(list(DIAGNOSIS))
    X = df.loc[mask, features].astype(float)
    y = codes[mask].map(DIAGNOSIS).rename("diagnosis")
    return X, y
 
 
def load_fold(fold, features):
    train_path = os.path.join(DATA_DIR, TRAIN_FILE.format(fold=fold))
    test_path = os.path.join(DATA_DIR, TEST_FILE.format(fold=fold))
 
    cols = set(pd.read_csv(train_path, nrows=0).columns) & set(pd.read_csv(test_path, nrows=0).columns)
    missing = [f for f in features if f not in cols]
    if missing:
        print(f"  [warn] feature assenti nei dati, ignorate: {missing}")
    features = [f for f in features if f in cols]
 
    X_tr, y_tr = load_split(train_path, features, f"fold{fold}_train")
    X_te, y_te = load_split(test_path, features, f"fold{fold}_test")
    return X_tr, X_te, y_tr, y_te
 
 
# =============================================================================
#  METRICHE E TABELLE
# =============================================================================
def contingency(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame(cm, index=pd.Index(CLASSES, name="true"),
                        columns=pd.Index(CLASSES, name="predicted"))
 
 
def balanced_accuracy(y_true, y_pred):
    return round(balanced_accuracy_score(y_true, y_pred), 3)
 
 
def plot_contingency(tables, path):
    """tables: {model: {label: DataFrame}} -> una riga per modello, una colonna per fold + totale."""
    labels = list(next(iter(tables.values())).keys())
    fig, axes = plt.subplots(len(tables), len(labels),
                             figsize=(3.2 * len(labels), 3.2 * len(tables)), squeeze=False)
    for i, (model, by_label) in enumerate(tables.items()):
        for j, label in enumerate(labels):
            ax, cm = axes[i, j], by_label[label]
            ax.imshow(cm.values, cmap="Blues")
            for (r, c), v in np.ndenumerate(cm.values):
                ax.text(c, r, v, ha="center", va="center",
                        color="white" if v > cm.values.max() / 2 else "black")
            ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=8)
            ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
            ax.set_title(f"{model} - {label}", fontsize=9)
            if j == 0:
                ax.set_ylabel("true")
            ax.set_xlabel("predicted")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
 
 
# =============================================================================
#  SHAP
# =============================================================================
def per_class(shap_values, n_classes):
    """Uniforma l'output di SHAP a una lista [classe] di array (n_campioni, n_feature)."""
    if isinstance(shap_values, list):
        return shap_values
    sv = np.asarray(shap_values)
    return [sv[:, :, k] for k in range(n_classes)]
 
 
def shap_importance(shap_list, features):
    df = pd.DataFrame({cls: np.abs(sv).mean(axis=0) for cls, sv in zip(CLASSES, shap_list)},
                      index=pd.Index(features, name="feature"))
    df["mean_abs_shap"] = df.mean(axis=1)
    return df.sort_values("mean_abs_shap", ascending=False)
 
 
def plot_beeswarm(shap_list, X, path):
    """Un beeswarm per diagnosi, impilati nell'ordine SHAP_ORDER; titolo = solo la diagnosi."""
    fig, axes = plt.subplots(len(SHAP_ORDER), 1, figsize=(10, 7 * len(SHAP_ORDER)))
    for ax, cls in zip(np.atleast_1d(axes), SHAP_ORDER):
        plt.sca(ax)
        shap.summary_plot(shap_list[CLASSES.index(cls)], X, max_display=MAX_DISPLAY,
                          show=False, plot_size=None)
        ax.set_title(cls, fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout(h_pad=4)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
 
 
def as_frame(X, ref):
    """Riporta X (array o DataFrame) a DataFrame con index e colonne di ref."""
    if isinstance(X, pd.DataFrame):
        out = X.copy()
        out.index = ref.index
        return out
    X = np.asarray(X)
    cols = ref.columns if X.shape[1] == ref.shape[1] else [f"f{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, index=ref.index, columns=cols)


def save_shap_data(fold_dir, model, shap_list, X_raw, X_proc, proba, y_true, y_pred):
    """Salva SHAP per campione, valori del test e probabilita' predette del fold."""
    if not SAVE_SHAP_DATA:
        return
    X_raw.to_csv(os.path.join(fold_dir, "xtest_raw.csv"))
    X_proc.to_csv(os.path.join(fold_dir, f"xtest_proc_{model}.csv"))
    for cls, sv in zip(CLASSES, shap_list):
        pd.DataFrame(np.asarray(sv), index=X_proc.index, columns=X_proc.columns).to_csv(
            os.path.join(fold_dir, f"shap_{model}_{cls}.csv"))
    pred = proba.copy()
    pred.insert(0, "y_pred", np.asarray(y_pred))
    pred.insert(0, "y_true", np.asarray(y_true))
    pred.to_csv(os.path.join(fold_dir, f"pred_{model}.csv"))


# =============================================================================
#  MODELLI
# =============================================================================
def run_random_forest(X_tr, X_te, y_tr, y_te, fold_dir):
    rf = RandomForestPipeline(seed=SEED, verbose=False)
    metrics, _, model, _, _, X_te_proc, shap_values = rf.run_rf(
        X_tr, X_te, y_tr, y_te, compute_shap=True,
        shap_plot_path=os.path.join(fold_dir, "shap_rf.png"))
 
    # run_rf salva un suo beeswarm: lo sovrascrivo con quello nell'ordine SAP, STEMI, NSTEMI
    shap_list = per_class(shap_values, len(CLASSES))
    plot_beeswarm(shap_list, X_te_proc, os.path.join(fold_dir, "shap_rf.png"))

    y_pred = rf.label_encoder.inverse_transform(model.predict(X_te_proc))

    proba = pd.DataFrame(model.predict_proba(X_te_proc), index=X_te.index,
                         columns=rf.label_encoder.inverse_transform(model.classes_))
    save_shap_data(fold_dir, "RandomForest", shap_list, X_te,
                   as_frame(X_te_proc, X_te), proba, y_te, y_pred)

    params = {k: v for k, v in model.get_params().items()
              if k in rf.random_forest_params and len(rf.random_forest_params[k]) > 1}
    metrics["params"] = ", ".join(f"{k}={v}" for k, v in params.items())
    return y_pred, shap_list, metrics
 
 
def run_logreg(X_tr, X_te, y_tr, y_te, fold_dir):
    lr = LogisticRegressionPipeline(seed=SEED, C_vector=LR_C_GRID, verbose=False)
    best_C, metrics = lr.find_best_C(X_tr, y_tr)
    test_m, model, y_pred, _, _, X_te_s = lr.run_lg(X_tr, X_te, y_tr, y_te, best_C)
    metrics.update(test_m)
 
    # imputer e scaler sono stati fittati sul train da run_lg
    X_tr_s = lr.scaler.transform(lr.imputer.transform(X_tr.values))
    X_te_df = pd.DataFrame(X_te_s, columns=X_tr.columns, index=X_te.index)
 
    shap_list = per_class(shap.LinearExplainer(model, X_tr_s).shap_values(X_te_s), len(CLASSES))
    plot_beeswarm(shap_list, X_te_df, os.path.join(fold_dir, "shap_logreg.png"))

    proba = pd.DataFrame(model.predict_proba(X_te_s), index=X_te.index, columns=model.classes_)
    save_shap_data(fold_dir, "LogReg", shap_list, X_te, X_te_df, proba, y_te, y_pred)
 
    metrics["params"] = f"C={best_C:.3g}"
    return y_pred, shap_list, metrics
 
 
RUNNERS = {"RandomForest": run_random_forest, "LogReg": run_logreg}
MODEL_LABEL = {"RandomForest": "Random Forest", "LogReg": "Logistic Regression"}
METRICS = ("MCC", "AUC")
 
 
# =============================================================================
#  STAMPA
# =============================================================================
W = 76
 
 
def fmt(value, ci, signed=True):
    if value is None or pd.isna(value):
        return "n.d."
    v = f"{value:+.3f}" if signed else f"{value:.3f}"
    if ci is None or ci[0] is None:
        return f"{v}  [  n.d.  ]"
    if signed:
        return f"{v}  [{ci[0]:+.2f}, {ci[1]:+.2f}]"
    return f"{v}  [{ci[0]:.2f}, {ci[1]:.2f}]"
 
 
def counts(y):
    vc = y.value_counts()
    return "  ".join(f"{c} {vc.get(c, 0):>3}" for c in CLASSES)
 
 
def indent(text, pad="    "):
    return pad + text.replace("\n", "\n" + pad)
 
 
def print_fold_header(fold, X_tr, y_tr, y_te):
    n_mirna = sum(c.startswith("hsa-") for c in X_tr.columns)
    print("\n" + "=" * W)
    print(f" FOLD {fold}")
    print("=" * W)
    print(f"  Feature   {X_tr.shape[1]:>4}   ({X_tr.shape[1] - n_mirna} metaboliti, {n_mirna} miRNA)")
    print(f"  Train     {len(y_tr):>4}   {counts(y_tr)}")
    print(f"  Test      {len(y_te):>4}   {counts(y_te)}")
 
 
def print_model_block(model, m, cm, shap_imp, top=5):
    title = MODEL_LABEL[model]
    print(f"\n  {title}  " + "-" * (W - 4 - len(title)))
    print(f"    Iperparametri   {m['params']}")
    print(f"\n    {'':<16}{'CV (train)':<26}{'Test'}")
    for name in METRICS:
        signed = name == "MCC"
        print(f"    {name:<16}{fmt(m[f'{name}_cv'], m[f'{name}_cv_ci'], signed):<26}"
              f"{fmt(m[f'{name}_test'], m[f'{name}_test_ci'], signed)}")
    print(f"    {'Bal. accuracy':<16}{'':<26}{m['balanced_accuracy']:.3f}")
    print("\n    Tabella di contingenza (righe = vere, colonne = predette)")
    print(indent(cm.to_string(), "      "))
    print(f"\n    Top {top} SHAP (mean |SHAP|)")
    for feat, v in shap_imp["mean_abs_shap"].head(top).items():
        print(f"      {feat:<30} {v:.4f}")
 
 
def print_summary(df_scores):
    print("\n\n" + "=" * W)
    print(" RIEPILOGO - metriche sul test fold")
    print("=" * W)
    for name in METRICS:
        signed = name == "MCC"
        header = f"  {name:<8}" + "".join(f"{MODEL_LABEL[m]:>28}" for m in MODELS)
        print("\n" + header)
        print("  " + "-" * (len(header) - 2))
        for fold, g in df_scores.groupby("fold"):
            cells = []
            for m in MODELS:
                r = g[g["model"] == m].iloc[0]
                cells.append(fmt(r[f"{name}_test"], r[f"{name}_test_ci"], signed).rjust(28))
            print(f"  {'fold ' + str(fold):<8}" + "".join(cells))
        print("  " + "-" * (len(header) - 2))
        cells = []
        for m in MODELS:
            v = df_scores.loc[df_scores["model"] == m, f"{name}_test"].astype(float)
            cells.append(f"{v.mean():.3f} +/- {v.std():.3f}".rjust(28))
        print(f"  {'media':<8}" + "".join(cells))
 
 
# =============================================================================
#  FIGURA DI RIEPILOGO
# =============================================================================
MODEL_STYLE = {                     # colore + forma: l'identita' non e' affidata al solo colore
    "RandomForest": {"color": "#2dac1dc8", "marker": "o"},
    "LogReg":       {"color": "#c57e62", "marker": "s"},
}
INK, INK_MUTED, GRID, BAND = "#1f1f1d", "#6b6a66", "#e8e7e3", "#f4f3ef"
METRIC_TITLE = {"MCC": "", "AUC": ""}
 
 
def draw_metric(ax, scores, name):
    """Un pannello: per ogni fold e modello il valore sul test con IC 95%; a destra media +/- sd."""
    folds = sorted(scores["fold"].unique())
    x_mean = len(folds) + 1.0
    offset = {m: d for m, d in zip(MODELS, (-0.16, 0.16))}
 
    ax.axvspan(len(folds) + 0.5, x_mean + 0.5, color=BAND, zorder=0, lw=0)
 
    for model in MODELS:
        st = MODEL_STYLE[model]
        d = scores[scores["model"] == model].set_index("fold").reindex(folds)
        x = np.arange(1, len(folds) + 1) + offset[model]
        val = d[f"{name}_test"].astype(float).values
        lo = d[f"{name}_test_ci_low"].astype(float).values
        hi = d[f"{name}_test_ci_high"].astype(float).values
        ax.vlines(x, lo, hi, color=st["color"], lw=2, zorder=2, capstyle="round")
        ax.scatter(x, val, s=80, marker=st["marker"], color=st["color"],
                   edgecolor="white", linewidth=1.5, zorder=4)
 
        mean, sd = np.nanmean(val), np.nanstd(val, ddof=1)
        xm = x_mean + offset[model]
        ax.vlines(xm, mean - sd, mean + sd, color=st["color"], lw=4, zorder=2, capstyle="round")
        ax.scatter(xm, mean, s=110, marker=st["marker"], color=st["color"],
                   edgecolor="white", linewidth=1.5, zorder=4)
        # ax.text(xm, min(mean + sd + 0.025, 1.0), f"{mean:.2f}", ha="center", va="bottom",
        #         fontsize=9, fontweight="bold", color=INK)
 
    vals = pd.concat([scores[f"{name}_test_ci_low"], scores[f"{name}_test"]]).astype(float)
    ax.set_ylim(max(np.floor((np.nanmin(vals) - 0.05) * 10) / 10, -1.0), 1.05)
    ax.set_xlim(0.4, x_mean + 0.5)
    ax.set_xticks(list(range(1, len(folds) + 1)) + [x_mean],
                  [f"Fold {f}" for f in folds] + ["Media\n\u00b1 sd"])
    ax.set_ylabel(name, fontsize=10, color=INK_MUTED)
    ax.set_title(METRIC_TITLE[name], loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", colors=INK_MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", pad=6)
 
 
# def add_legend(fig):
#     """Legenda e nota nella fascia alta riservata con subplots_adjust(top=...)."""
#     handles = [plt.Line2D([], [], ls="-", lw=2, marker=MODEL_STYLE[m]["marker"], markersize=8,
#                           markeredgecolor="white", color=MODEL_STYLE[m]["color"],
#                           label=MODEL_LABEL[m]) for m in MODELS]
#     fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
#                fontsize=10, bbox_to_anchor=(0.5, 0.995), handlelength=1.6, columnspacing=2.5)
 
 
def plot_scores(scores, path):
    """
    scores: DataFrame come scores.csv (colonne {MCC,AUC}_test e {..}_test_ci_low/high).
    Salva una figura con MCC e AUC affiancati (path) e una figura per metrica
    (path con suffisso _MCC / _AUC).
    """
    root, ext = os.path.splitext(path)
 
    # figura combinata
    fig, axes = plt.subplots(1, len(METRICS), figsize=(6 * len(METRICS), 5.4))
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.07, right=0.98, wspace=0.28)
    for ax, name in zip(np.atleast_1d(axes), METRICS):
        draw_metric(ax, scores, name)
    # add_legend(fig)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
 
    # una figura per metrica
    for name in METRICS:
        fig, ax = plt.subplots(figsize=(6.6, 5.4))
        fig.subplots_adjust(top=0.78, bottom=0.12, left=0.13, right=0.97)
        draw_metric(ax, scores, name)
        # add_legend(fig)
        fig.savefig(f"{root}_{name}{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
 
 
# =============================================================================
#  MAIN
# =============================================================================
def main():
    feats_all = pd.read_csv(FEATURES_FILE)
 
    rows = []
    tables = {m: {} for m in MODELS}
    shap_rows = {m: [] for m in MODELS}
 
    for fold in range(1, N_FOLDS + 1):
        fold_dir = os.path.join(OUT_DIR, f"fold{fold}")
        os.makedirs(fold_dir, exist_ok=True)
 
        X_tr, X_te, y_tr, y_te = load_fold(fold, fold_features(feats_all, fold))
        print_fold_header(fold, X_tr, y_tr, y_te)
 
        for model in MODELS:
            y_pred, shap_list, m = RUNNERS[model](X_tr, X_te, y_tr, y_te, fold_dir)
            m["balanced_accuracy"] = balanced_accuracy(y_te, y_pred)
            cm = contingency(y_te, y_pred)
            imp = shap_importance(shap_list, X_tr.columns)
            print_model_block(model, m, cm, imp)
 
            tables[model][f"fold {fold}"] = cm
            cm.to_csv(os.path.join(fold_dir, f"contingency_{model}.csv"))
            rows.append({"fold": fold, "model": model, "n_features": X_tr.shape[1],
                         "n_train": len(y_tr), "n_test": len(y_te), **m})
            imp = imp.reset_index()
            imp.insert(0, "fold", fold)
            shap_rows[model].append(imp)
 
    # ---- punteggi
    df_scores = pd.DataFrame(rows)
    print_summary(df_scores)
    out = df_scores.copy()
    ci_cols = [c for c in out.columns if c.endswith("_ci")]
    for col in ci_cols:
        out[col + "_low"] = out[col].map(lambda c: c[0] if c else None)
        out[col + "_high"] = out[col].map(lambda c: c[1] if c else None)
    out = out.drop(columns=ci_cols)
    out.to_csv(os.path.join(OUT_DIR, "scores.csv"), index=False)
    plot_scores(out, os.path.join(OUT_DIR, "scores_summary.png"))
 
    # ---- tabelle di contingenza (somma sui fold)
    print("\n\n  Tabelle di contingenza - somma sui fold (righe = vere, colonne = predette)")
    for model in MODELS:
        total = sum(tables[model].values())
        tables[model]["tutti i fold"] = total
        total.to_csv(os.path.join(OUT_DIR, f"contingency_{model}_all_folds.csv"))
        print(f"\n    {MODEL_LABEL[model]}")
        print(indent(total.to_string(), "      "))
    plot_contingency(tables, os.path.join(OUT_DIR, "contingency_tables.png"))
 
    # ---- SHAP
    for model in MODELS:
        imp = pd.concat(shap_rows[model], ignore_index=True)
        imp.to_csv(os.path.join(OUT_DIR, f"shap_importance_{model}.csv"), index=False)
        ranking = (imp.groupby("feature")
                      .agg(n_folds=("fold", "nunique"),
                           **{c: (c, "mean") for c in CLASSES + ["mean_abs_shap"]})
                      .sort_values("mean_abs_shap", ascending=False))
        ranking.to_csv(os.path.join(OUT_DIR, f"shap_ranking_{model}.csv"))
        print(f"\n  Top 10 SHAP - {MODEL_LABEL[model]} (mean |SHAP| medio sui fold)")
        print(indent(ranking.head(10).round(4).to_string(), "    "))
 
    print(f"\n  Risultati salvati in {OUT_DIR}")
    return df_scores, tables
 
PLOT_ONLY = False 

if __name__ == "__main__":
    if PLOT_ONLY:
        plot_scores(pd.read_csv(os.path.join(OUT_DIR, "scores.csv")),
                    os.path.join(OUT_DIR, "scores_summary.png"))
        print(f"Figura salvata in {os.path.join(OUT_DIR, 'scores_summary.png')}")
    else:
        df_scores, contingency_tables = main()