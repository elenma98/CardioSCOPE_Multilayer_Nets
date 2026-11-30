"""
3_features_selection.py

Per ogni rete multilayer (fold/seed x diagnosi), costruita dagli archi stabili
salvati da main.py (edges_pearson_stable_{diag}_seed{n}.csv):
  1. costruisce i tre layer: met-met, mirna-mirna, met-mirna (inter-layer)
  2. community detection (Leiden, modularita' con risoluzione fissa) sui
     layer intra e ruoli di Guimera-Amaral (participation coeff. + Z)
  3. estrae le feature candidate:
       hub        -> il nodo con strength massima per layer (TOP_N_HUBS)
       interlayer -> nodi con almeno un arco stabile met-mirna
       community  -> nodi con ruolo Connector hub / Peripheral connector

File salvati in FEATURES_DIR:
  node_metrics_{diag}_seed{n}.csv   metriche di tutti i nodi dei layer intra
  features_all.csv                  feature selezionate per fold/diagnosi (formato lungo)
  features_all.json                 stesse feature come {seed: {diag: {"metabolites": {nodo: ruoli}, "miRNAs": {...}}}}
  features_{diag}_seed{n}.csv       feature selezionate per quella rete
"""

import json
import os
from collections import Counter

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd

RESULTS_DIR = "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/Results/Edges"
N_FOLDS = 5
DIAGNOSIS = {
    1.0: "SAP",
    3.0: "STEMI",
    4.0: "NSTEMI",
}


# =============================================================================
#  CONFIGURAZIONE
# =============================================================================
EDGES_DIR = RESULTS_DIR
FEATURES_DIR = os.path.join(os.path.dirname(RESULTS_DIR), "Features")
os.makedirs(FEATURES_DIR, exist_ok=True)

GROUP_MET, GROUP_MIRNA, GROUP_INTER = "met-met", "mirna-mirna", "met-mirna"

# ---- hub
TOP_N_HUBS = 1              # un solo hub per layer (il nodo con strength massima)

# ---- community detection (Leiden, modularita' di Newman generalizzata)
LEIDEN_RESOLUTION = 1.0     # 1.0 = modularita' classica; >1 comunita' piu' piccole
LEIDEN_SEED = 42

# ---- ruoli di Guimera-Amaral
Z_HUB_THR = 1.0             # Z > soglia -> hub di modulo (G-A usano 2.5, troppo alto per reti piccole)
PC_CONNECTOR_THR = 0.30     # hub: PC < 0.30 provincial, >= 0.30 connector
PC_PERIPH_CONNECTOR_THR = 0.62
# ruoli selezionati come feature "community": i nodi che collegano moduli diversi
COMMUNITY_ROLES = ("Connector hub", "Peripheral connector")


def is_mirna(node):
    return str(node).startswith("hsa-")


# =============================================================================
#  GRAFI
# =============================================================================
def load_edges(seed, diag):
    path = os.path.join(EDGES_DIR, f"edges_pearson_stable_{diag}_seed{seed}.csv")
    if not os.path.exists(path):
        print(f"  [warn] file mancante: {path}")
        return None
    return pd.read_csv(path)


def build_graph(edges):
    """
    Attributi degli archi:
      r        -> Pearson con segno (strength, hub)
      weight   -> |r|   (Leiden: la modularita' non accetta pesi negativi)
      distance -> 1/|r| (betweenness: serve una distanza positiva)
    Il segno viene dalla colonna "sign" se presente, altrimenti da "weight".
    """
    e = edges[["feature1", "feature2"]].copy()
    w = edges["weight"].astype(float)
    if "sign" in edges.columns:
        e["r"] = w.abs() * np.where(edges["sign"] == "negative", -1.0, 1.0)
    else:
        e["r"] = w
    e["weight"] = e["r"].abs()
    e["distance"] = 1.0 / e["weight"]
    return nx.from_pandas_edgelist(e, "feature1", "feature2",
                                   edge_attr=["r", "weight", "distance"])


def strengths(G, n):
    """Strength con segno (somma di r) e sue componenti positiva / negativa."""
    rs = [d["r"] for _, _, d in G.edges(n, data=True)]
    pos = sum(r for r in rs if r > 0)
    neg = sum(r for r in rs if r < 0)
    return pos + neg, pos, neg


# =============================================================================
#  COMMUNITY E RUOLI
# =============================================================================
def detect_communities(G, resolution=LEIDEN_RESOLUTION, seed=LEIDEN_SEED):
    """Leiden con funzione di qualita' modularita' (RBConfiguration)."""
    if G.number_of_edges() == 0:
        return [], np.nan

    G_ig = ig.Graph.from_networkx(G)
    names = G_ig.vs["_nx_name"]
    partition = leidenalg.find_partition(
        G_ig,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        n_iterations=-1,          # itera fino a convergenza
        seed=seed,
    )
    communities = [sorted(names[i] for i in comm) for comm in partition]
    return communities, partition.modularity


def compute_modularity_metrics(G, communities):
    """
    Participation coefficient : PC_i = 1 - sum_s (k_is / k_i)^2
    Within-module z-score     : Z_i  = (k_i,within - mean_s) / std_s,
                                calcolato sul grado DENTRO il modulo del nodo
    """
    cols = ["node", "community", "degree", "strength", "strength_pos", "strength_neg",
            "k_within", "participation_coeff", "within_module_zscore", "role"]
    if not communities:
        return pd.DataFrame(columns=cols)

    comm_of = {n: c for c, nodes in enumerate(communities) for n in nodes}

    rows = []
    for n in G.nodes():
        k = G.degree(n)
        k_by_comm = Counter(comm_of[v] for v in G.neighbors(n))
        pc = 1.0 - sum((ks / k) ** 2 for ks in k_by_comm.values()) if k else 0.0
        s, s_pos, s_neg = strengths(G, n)
        rows.append({
            "node": n,
            "community": comm_of[n],
            "degree": k,
            "strength": s,
            "strength_pos": s_pos,
            "strength_neg": s_neg,
            "k_within": k_by_comm.get(comm_of[n], 0),
            "participation_coeff": pc,
        })
    df = pd.DataFrame(rows)

    grp = df.groupby("community")["k_within"]
    mean, std = grp.transform("mean"), grp.transform("std", ddof=0)
    df["within_module_zscore"] = ((df["k_within"] - mean) / std).where(std > 0, 0.0)

    is_hub = df["within_module_zscore"] > Z_HUB_THR
    pc = df["participation_coeff"]
    df["role"] = np.select(
        [is_hub & (pc < PC_CONNECTOR_THR),
         is_hub & (pc >= PC_CONNECTOR_THR),
         ~is_hub & (pc >= PC_PERIPH_CONNECTOR_THR)],
        ["Provincial hub", "Connector hub", "Peripheral connector"],
        default="Peripheral node",
    )
    df[["participation_coeff", "within_module_zscore"]] = \
        df[["participation_coeff", "within_module_zscore"]].round(4)

    return df[cols].sort_values(
        ["participation_coeff", "within_module_zscore"], ascending=False
    ).reset_index(drop=True)


# =============================================================================
#  HUB
# =============================================================================
def compute_hubs(G, top_n=TOP_N_HUBS):
    """Top hub per strength con segno (somma di r), poi betweenness e degree.
    La betweenness usa distance = 1/|r|: archi piu' forti = nodi piu' vicini."""
    cols = ["node", "degree", "strength", "strength_pos", "strength_neg", "betweenness"]
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=cols)

    bc = nx.betweenness_centrality(G, weight="distance", normalized=True)
    rows = []
    for n in G.nodes():
        s, s_pos, s_neg = strengths(G, n)
        rows.append([n, G.degree(n), s, s_pos, s_neg, bc[n]])
    hubs = pd.DataFrame(rows, columns=cols)
    return (hubs.sort_values(["strength", "betweenness", "degree"], ascending=False)
                .head(top_n).reset_index(drop=True))


# =============================================================================
#  ESTRAZIONE FEATURE
# =============================================================================
def extract_features(G_inter, mod_met, mod_mirna, hubs_met, hubs_mirna):
    """Una riga per nodo selezionato, con i flag hub / interlayer / community."""
    rows = []
    layers = (("metabolomics", mod_met, hubs_met, False),
              ("mirna", mod_mirna, hubs_mirna, True))

    for layer, mod, hubs, mirna_layer in layers:
        hub_nodes = set(hubs["node"])
        comm_nodes = set(mod.loc[mod["role"].isin(COMMUNITY_ROLES), "node"])
        inter_nodes = {n for n in G_inter.nodes() if is_mirna(n) == mirna_layer}
        info = mod.set_index("node")

        for node in sorted(hub_nodes | comm_nodes | inter_nodes):
            roles = [r for r, s in (("hub", hub_nodes), ("interlayer", inter_nodes),
                                    ("community", comm_nodes)) if node in s]
            rows.append({
                "layer": layer,
                "node": node,
                "roles": ";".join(roles),
                "hub": node in hub_nodes,
                "interlayer": node in inter_nodes,
                "community": node in comm_nodes,
                "community_role": info.at[node, "role"] if node in info.index else None,
                "strength": info.at[node, "strength"] if node in info.index else 0.0,
                "inter_degree": G_inter.degree(node) if node in G_inter else 0,
            })
    return pd.DataFrame(rows)


def phenotype_features(seed, diag):
    edges = load_edges(seed, diag)
    if edges is None:
        return None

    G_met = build_graph(edges[edges["group"] == GROUP_MET])
    G_mirna = build_graph(edges[edges["group"] == GROUP_MIRNA])
    G_inter = build_graph(edges[edges["group"] == GROUP_INTER])
    print(f"    Stable edges -> met: {G_met.number_of_edges()}, "
          f"mirna: {G_mirna.number_of_edges()}, inter: {G_inter.number_of_edges()}")

    comms_met, q_met = detect_communities(G_met)
    comms_mirna, q_mirna = detect_communities(G_mirna)
    print(f"    Communities -> met: {len(comms_met)} (Q={q_met:.3f}), "
          f"mirna: {len(comms_mirna)} (Q={q_mirna:.3f})")

    mod_met = compute_modularity_metrics(G_met, comms_met)
    mod_mirna = compute_modularity_metrics(G_mirna, comms_mirna)
    hubs_met = compute_hubs(G_met)
    hubs_mirna = compute_hubs(G_mirna)

    pd.concat([mod_met.assign(layer="metabolomics"), mod_mirna.assign(layer="mirna")]) \
      .to_csv(os.path.join(FEATURES_DIR, f"node_metrics_{diag}_seed{seed}.csv"), index=False)

    feats = extract_features(G_inter, mod_met, mod_mirna, hubs_met, hubs_mirna)
    feats.insert(0, "diagnosis", diag)
    feats.insert(0, "seed", seed)
    return feats


def to_feature_dict(feats):
    """Formato originale: {"metabolites": {nodo: [ruoli]}, "miRNAs": {...}}."""
    out = {"metabolites": {}, "miRNAs": {}}
    for _, r in feats.iterrows():
        key = "miRNAs" if r["layer"] == "mirna" else "metabolites"
        out[key][r["node"]] = r["roles"].split(";")
    return out


# =============================================================================
#  MAIN
# =============================================================================
def main():
    all_feats = []
    feat_json = {}

    for seed in range(1, N_FOLDS + 1):
        print(f"\n{'=' * 60}\nSEED {seed}\n{'=' * 60}")
        feat_json[seed] = {}

        for diag in DIAGNOSIS.values():
            print(f"\n  --- {diag}")
            feats = phenotype_features(seed, diag)
            if feats is None or feats.empty:
                continue
            all_feats.append(feats)
            feat_json[seed][diag] = to_feature_dict(feats)
            feats.to_csv(os.path.join(FEATURES_DIR, f"features_{diag}_seed{seed}.csv"), index=False)

            for layer, f in feats.groupby("layer"):
                print(f"    {layer}: {len(f)} feature "
                      f"(hub={f['hub'].sum()}, interlayer={f['interlayer'].sum()}, "
                      f"community={f['community'].sum()})")
                print("      " + f[["node", "roles", "community_role", "strength"]]
                      .to_string(index=False).replace("\n", "\n      "))

    df = pd.concat(all_feats, ignore_index=True)
    df.to_csv(os.path.join(FEATURES_DIR, "features_all.csv"), index=False)
    with open(os.path.join(FEATURES_DIR, "features_all.json"), "w") as fh:
        json.dump(feat_json, fh, indent=2, ensure_ascii=False)

    return df, feat_json


if __name__ == "__main__":
    features_all, features_dict = main()