"""
network_utils.py

Reti di associazione di Pearson tra metaboliti e miRNA, con stability
selection degli archi.

Le correlazioni sono calcolate in forma matriciale (tutte le coppie insieme,
con osservazioni complete a coppie), quindi ogni iterazione di resampling
richiede una frazione di secondo.
"""

import numpy as np
import pandas as pd

from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests


GROUPS = ["met-met", "mirna-mirna", "met-mirna"]

# correzione per test multipli per gruppo: (metodo statsmodels, alpha)
DEFAULT_CORRECTION = {g: ("fdr_bh", 0.05) for g in GROUPS}

__all__ = [
    "GROUPS",
    "DEFAULT_CORRECTION",
    "get_feature_lists",
    "calculate_associations",
    "stability_selection",
]


# =============================================================================
#  FUNZIONI DI BASE
# =============================================================================
def get_feature_lists(df, lst_metabolomics, mirna_prefix="hsa"):
    """Metaboliti (nell'ordine di lst_metabolomics) e miRNA presenti nel df."""
    met = [c for c in lst_metabolomics if c in df.columns]
    mirna = [c for c in df.columns if str(c).startswith(mirna_prefix)]
    return met, mirna


def _build_pairs(met, mirna):
    """
    Tutte le coppie non ordinate di feature (triangolo superiore).
    I metaboliti vengono prima dei miRNA, quindi nelle coppie met-mirna
    feature1 è sempre il metabolita e feature2 il miRNA.
    """
    features = np.array(met + mirna, dtype=object)
    n_met = len(met)
    i, j = np.triu_indices(len(features), k=1)

    group = np.where(
        (i < n_met) & (j < n_met), "met-met",
        np.where((i >= n_met) & (j >= n_met), "mirna-mirna", "met-mirna"),
    )

    pairs = pd.DataFrame({
        "group": group,
        "feature1": features[i],
        "feature2": features[j],
    })
    return pairs, i, j


def _pearson_pairs(X, i, j, min_samples):
    """
    r, p-value e numero di osservazioni complete per le coppie (i, j).
    X: array (n_campioni, n_feature) con eventuali NaN.
    Il p-value è quello del test t di Pearson (identico a scipy.stats.pearsonr).
    """
    r_mat = pd.DataFrame(X).corr(method="pearson", min_periods=min_samples).to_numpy()
    valid = (~np.isnan(X)).astype(float)
    n_mat = valid.T @ valid

    r = np.clip(r_mat[i, j], -1.0, 1.0)
    n = n_mat[i, j]

    dof = n - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = r * np.sqrt(dof / (1.0 - r ** 2))
        p = 2 * t_dist.sf(np.abs(t_stat), dof)
    p[np.abs(r) == 1.0] = 0.0
    p[np.isnan(r)] = np.nan

    return r, p, n.astype(int)


def _correct_by_group(p, group, correction):
    """Correzione per test multipli separata per gruppo. Ritorna p corretti e alpha."""
    p_adj = np.full(len(p), np.nan)
    alpha = np.full(len(p), np.nan)

    for g, (method, a) in correction.items():
        in_group = group == g
        alpha[in_group] = a
        mask = in_group & ~np.isnan(p)
        if mask.any():
            p_adj[mask] = multipletests(p[mask], method=method)[1]

    return p_adj, alpha


def _select_edges(r, p_adj, alpha, pearson_threshold):
    """Arco se p corretto < alpha [e |r| >= soglia]."""
    with np.errstate(invalid="ignore"):
        sel = p_adj < alpha
        if pearson_threshold is not None:
            sel &= np.abs(r) >= pearson_threshold
    return sel


def _prepare(df, lst_metabolomics, mirna_prefix, verbose):
    met, mirna = get_feature_lists(df, lst_metabolomics, mirna_prefix)

    missing_met = [c for c in lst_metabolomics if c not in df.columns]
    if verbose and missing_met:
        print(f"Metaboliti assenti nel fold: {missing_met}")

    X = (df[met + mirna]
         .apply(pd.to_numeric, errors="coerce")
         .to_numpy(dtype=float))

    pairs, i, j = _build_pairs(met, mirna)

    if verbose:
        counts = pairs["group"].value_counts()
        print(f"met: {len(met)} | mirna: {len(mirna)}")
        for g in GROUPS:
            print(f"  coppie {g}: {counts.get(g, 0)}")

    return X, pairs, i, j


# =============================================================================
#  RETE SUL DATASET COMPLETO (una sola stima)
# =============================================================================
def calculate_associations(
    df,
    lst_metabolomics,
    correction=None,
    pearson_threshold=0.30,
    min_samples=10,
    mirna_prefix="hsa",
    verbose=True,
):
    """
    Pearson su tutte le coppie met-met, mirna-mirna e met-mirna, usando
    tutti i campioni. Arco se p corretto < alpha [e |r| >= soglia].

    Ritorna:
        results : DataFrame con tutte le coppie
        edges   : DataFrame con i soli archi
    """
    correction = correction or DEFAULT_CORRECTION
    X, pairs, i, j = _prepare(df, lst_metabolomics, mirna_prefix, verbose)

    r, p, n = _pearson_pairs(X, i, j, min_samples)
    p_adj, alpha = _correct_by_group(p, pairs["group"].to_numpy(), correction)
    sel = _select_edges(r, p_adj, alpha, pearson_threshold)

    results = pairs.assign(n=n, pearson_r=r, pearson_p=p, p_adj=p_adj, edge=sel)

    edges = (
        results.loc[results["edge"],
                    ["group", "feature1", "feature2", "n",
                     "pearson_r", "pearson_p", "p_adj"]]
        .rename(columns={"pearson_r": "weight", "pearson_p": "p_value"})
        .copy()
    )
    edges["sign"] = np.where(edges["weight"] > 0, "positive", "negative")
    edges["abs_weight"] = edges["weight"].abs()
    edges = (edges.sort_values(["group", "abs_weight"], ascending=[True, False])
                  .reset_index(drop=True))

    return results, edges


# =============================================================================
#  STABILITY SELECTION DEGLI ARCHI
# =============================================================================
def stability_selection(
    df,
    lst_metabolomics,
    n_iter=50,
    frac=0.80,
    stability_thr=0.60,
    resampling="subsample",
    correction=None,
    pearson_threshold=0.30,
    min_samples=10,
    mirna_prefix="hsa",
    rng=None,
    verbose=True,
):
    """
    Stability selection degli archi di Pearson.

    A ogni iterazione:
      - "subsample": estrae una frazione `frac` dei campioni SENZA reinserimento
      - "bootstrap": estrae n campioni CON reinserimento (`frac` ignorato)
    poi calcola Pearson su tutte le coppie, corregge i p-value per gruppo e
    registra gli archi selezionati (p corretto < alpha [e |r| >= soglia]).

    Stability score = frazione di iterazioni in cui l'arco è selezionato.
    Un arco è stabile se stability >= stability_thr.

    Ritorna:
        stability    : DataFrame con tutte le coppie selezionate almeno una volta
        stable_edges : DataFrame con i soli archi stabili
    Colonne principali:
        stability        frazione di iterazioni in cui l'arco è selezionato
        weight           r medio nelle iterazioni in cui è selezionato
        std_r            deviazione standard di r in quelle iterazioni
        sign_consistency frazione di selezioni con il segno prevalente
        mean_p_adj       p corretto medio nelle iterazioni in cui è selezionato
        r_full           r calcolato su tutti i campioni del fold
    """
    if resampling not in ("subsample", "bootstrap"):
        raise ValueError("resampling deve essere 'subsample' oppure 'bootstrap'")

    correction = correction or DEFAULT_CORRECTION
    rng = rng if rng is not None else np.random.default_rng()

    X, pairs, i, j = _prepare(df, lst_metabolomics, mirna_prefix, verbose)
    group = pairs["group"].to_numpy()
    n_samples = X.shape[0]

    replace = resampling == "bootstrap"
    size = n_samples if replace else int(round(n_samples * frac))

    n_pairs = len(pairs)
    count = np.zeros(n_pairs)
    n_pos = np.zeros(n_pairs)
    sum_r = np.zeros(n_pairs)
    sum_r2 = np.zeros(n_pairs)
    sum_p_adj = np.zeros(n_pairs)

    for _ in range(n_iter):
        idx = rng.choice(n_samples, size=size, replace=replace)

        r, p, _n = _pearson_pairs(X[idx], i, j, min_samples)
        p_adj, alpha = _correct_by_group(p, group, correction)
        sel = _select_edges(r, p_adj, alpha, pearson_threshold)

        count += sel
        n_pos += sel & (r > 0)
        sum_r += np.where(sel, r, 0.0)
        sum_r2 += np.where(sel, r ** 2, 0.0)
        sum_p_adj += np.where(sel, p_adj, 0.0)

    # r sul fold completo, come riferimento
    r_full, _, n_full = _pearson_pairs(X, i, j, min_samples)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_r = sum_r / count
        std_r = np.sqrt(np.maximum(sum_r2 / count - mean_r ** 2, 0.0))
        mean_p_adj = sum_p_adj / count
        sign_consistency = np.maximum(n_pos, count - n_pos) / count

    stability = pairs.assign(
        n=n_full,
        n_selected=count.astype(int),
        stability=count / n_iter,
        weight=mean_r,
        std_r=std_r,
        sign_consistency=sign_consistency,
        mean_p_adj=mean_p_adj,
        r_full=r_full,
    )
    stability = stability[stability["n_selected"] > 0].copy()
    stability["sign"] = np.where(stability["weight"] > 0, "positive", "negative")
    stability["abs_weight"] = stability["weight"].abs()
    stability = (stability.sort_values(["group", "stability", "abs_weight"],
                                       ascending=[True, False, False])
                          .reset_index(drop=True))

    stable_edges = (stability[stability["stability"] >= stability_thr]
                    .reset_index(drop=True))

    return stability, stable_edges