"""
plot_networks.py

Legge gli archi stabili salvati da main.py e, per ogni fold:
  1. costruisce una rete networkx per diagnosi (SAP, STEMI, NSTEMI)
     - nodi: TUTTE le feature del train_fold (anche isolate), con attributo "layer"
     - archi: archi stabili con attributi weight (|r|), r, sign, stability, group
  2. salva ogni rete in GraphML (Cytoscape, Gephi, R/igraph) e in pickle (networkx)
  3. produce UNA figura per fold con le 3 reti affiancate (sottotitolo = diagnosi)
  4. salva una tabella di metriche di rete (network_metrics.csv)

Output:
  Results/Networks/network_{diag}_seed{n}.graphml
  Results/Networks/network_{diag}_seed{n}.pkl
  Results/Networks/network_metrics.csv
  Results/Figures/networks_seed{n}.svg / .png
"""

import os
import pickle

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# =============================================================================
#  CONFIGURAZIONE
# =============================================================================
BASE_DIR = "/my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline"
DATA_DIR = os.path.join(BASE_DIR, "Data/TrainTest")
EDGES_DIR = os.path.join(BASE_DIR, "Results/Edges")
GRAPH_DIR = os.path.join(BASE_DIR, "Results/Networks")
FIG_DIR = os.path.join(BASE_DIR, "Results/Figures")

N_FOLDS = 5
ID_COL = "customerID"
DIAGNOSIS_COL = "Diagnosis"

DIAGNOSIS = {
    1.0: "SAP",
    3.0: "STEMI",
    4.0: "NSTEMI",
}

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
MET_SET = set(lst_metabolomics)

# ---- stile
LAYER_COLORS = {"metabolomics": "#8fae7a", "mirna": "#c97ba0"}
SIGN_COLORS = {"positive": "#c0392b", "negative": "#2c7bb6"}
N_LABELS = 12          # etichette solo per gli N nodi con grado più alto
LAYOUT_SEED = 42

# ---- vista: "3d" (multilayer, un piano per omica) oppure "2d"
PLOT_MODE = "3d"

# ---- stile 3D (dalla funzione plot_3D_multilayer_network)
LAYER_ORDER_3D = ["mirna", "metabolomics"]       # dal basso verso l'alto
LAYER_CMAPS_3D = {"mirna": "plasma", "metabolomics": "viridis"}
LAYER_EDGE_COLORS_3D = {"mirna": "#b5578a", "metabolomics": "#5f8a4a"}
LAYER_LABELS_3D = {"mirna": "miRNA", "metabolomics": "Metaboliti"}
INTER_EDGE_COLOR_3D = "#818181"
Z_SCALE = 3.0
XY_SCALE = 3.5
N_LABELS_3D = 0


# =============================================================================
#  COSTRUZIONE E SALVATAGGIO DELLE RETI
# =============================================================================
def layer_of(feature):
    return "metabolomics" if feature in MET_SET else "mirna"


def load_features(fold):
    """Feature presenti nel train del fold (solo intestazione del CSV)."""
    cols = pd.read_csv(
        os.path.join(DATA_DIR, f"train_fold{fold}.csv"), nrows=0
    ).columns
    return [c for c in cols if c not in (ID_COL, DIAGNOSIS_COL)]


def build_graph(edges, features, fold, diag):
    """Rete non orientata: tutte le feature come nodi, archi stabili come archi."""
    G = nx.Graph(fold=int(fold), diagnosis=str(diag))

    for f in features:
        G.add_node(f, layer=layer_of(f))

    for row in edges.itertuples(index=False):
        f1, f2 = str(row.feature1), str(row.feature2)
        if f1 == f2:
            continue

        w = float(row.weight)
        r = getattr(row, "r_full", np.nan)
        r = float(r) if pd.notna(r) else w
        sign = getattr(row, "sign", None)
        if not isinstance(sign, str):
            sign = "positive" if r >= 0 else "negative"
        group = getattr(row, "group", None)
        if not isinstance(group, str):
            group = "-".join(sorted(
                ["met" if layer_of(f) == "metabolomics" else "mirna"
                 for f in (f1, f2)]))

        for f in (f1, f2):
            if f not in G:
                G.add_node(f, layer=layer_of(f))

        G.add_edge(
            f1, f2,
            weight=abs(w),                 # forza dell'arco (|r|)
            r=r,                           # correlazione con segno
            sign=str(sign),
            stability=float(getattr(row, "stability", np.nan)),
            group=str(group),
        )
    return G


def save_graph(G, fold, diag):
    base = os.path.join(GRAPH_DIR, f"network_{diag}_seed{fold}")
    nx.write_graphml(G, base + ".graphml")
    with open(base + ".pkl", "wb") as fh:
        pickle.dump(G, fh)


def network_metrics(G, fold, diag):
    H = G.subgraph([n for n, d in G.degree() if d > 0])
    n_comp = nx.number_connected_components(H) if H.number_of_nodes() else 0
    largest = max((len(c) for c in nx.connected_components(H)), default=0)
    signs = [d["sign"] for _, _, d in G.edges(data=True)]
    groups = [d["group"] for _, _, d in G.edges(data=True)]
    return {
        "seed": fold,
        "diagnosis": diag,
        "n_features": G.number_of_nodes(),
        "n_connected_nodes": H.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_positive": signs.count("positive"),
        "n_negative": signs.count("negative"),
        "met-met": groups.count("met-met"),
        "mirna-mirna": groups.count("mirna-mirna"),
        "met-mirna": groups.count("met-mirna"),
        "density": nx.density(G) if G.number_of_nodes() > 1 else 0.0,
        "avg_clustering": nx.average_clustering(H) if H.number_of_nodes() else 0.0,
        "n_components": n_comp,
        "largest_component": largest,
    }


# =============================================================================
#  PLOT
# =============================================================================
def _component_layout(C):
    if C.number_of_nodes() == 1:
        return {next(iter(C.nodes())): np.array([0.0, 0.0])}
    if C.number_of_nodes() == 2:
        a, b = C.nodes()
        return {a: np.array([-0.5, 0.0]), b: np.array([0.5, 0.0])}
    try:
        return nx.kamada_kawai_layout(C, weight=None)
    except Exception:
        return nx.spring_layout(C, seed=LAYOUT_SEED)


def compute_layout(H):
    """Layout per componente connessa; le componenti sono disposte in griglia
    (la più grande in alto a sinistra) e scalate in base alla dimensione."""
    comps = sorted(nx.connected_components(H), key=len, reverse=True)
    if len(comps) == 1:
        return _component_layout(H)

    n_cols = int(np.ceil(np.sqrt(len(comps))))
    pos = {}
    for i, nodes in enumerate(comps):
        sub = _component_layout(H.subgraph(nodes))
        xy = np.array(list(sub.values()))
        xy = xy - xy.mean(axis=0)
        span = np.abs(xy).max() or 1.0
        scale = 0.45 * np.sqrt(len(nodes) / len(comps[0])) + 0.1
        xy = xy / span * scale
        row, col = divmod(i, n_cols)
        for n, p in zip(sub.keys(), xy):
            pos[n] = p + np.array([col, -row])
    return pos


def draw_network(ax, G, diag):
    """Disegna la rete di una diagnosi (solo i nodi con almeno un arco)."""
    H = G.subgraph([n for n, d in G.degree() if d > 0]).copy()
    ax.axis("off")

    if H.number_of_edges() == 0:
        ax.set_title(f"{diag}\nnessun arco stabile", fontsize=13)
        return

    pos = compute_layout(H)
    deg = dict(H.degree())

    # ---- archi: colore = segno, tratteggio = inter-layer, spessore = |r|
    for inter in (False, True):
        for sign, color in SIGN_COLORS.items():
            el = [
                (u, v) for u, v, d in H.edges(data=True)
                if d["sign"] == sign and (d["group"] == "met-mirna") == inter
            ]
            if not el:
                continue
            widths = [0.5 + 2.5 * H[u][v]["weight"] for u, v in el]
            nx.draw_networkx_edges(
                H, pos, edgelist=el, ax=ax, width=widths,
                edge_color=color, alpha=0.55,
                style="dashed" if inter else "solid",
            )

    # ---- nodi: colore = layer, dimensione = grado
    nodes = list(H.nodes())
    nx.draw_networkx_nodes(
        H, pos, nodelist=nodes, ax=ax,
        node_size=[40 + 30 * deg[n] for n in nodes],
        node_color=[LAYER_COLORS[H.nodes[n]["layer"]] for n in nodes],
        edgecolors="black", linewidths=0.5, alpha=0.95,
    )

    # ---- etichette solo per gli hub
    hubs = sorted(deg, key=deg.get, reverse=True)[:N_LABELS]
    nx.draw_networkx_labels(
        H, pos, labels={n: n for n in hubs}, ax=ax, font_size=7,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7),
    )

    n_pos = sum(d["sign"] == "positive" for _, _, d in H.edges(data=True))
    n_neg = H.number_of_edges() - n_pos
    ax.set_title(
        f"{diag}\n{H.number_of_nodes()} nodi, {H.number_of_edges()} archi "
        f"(+{n_pos} / −{n_neg})",
        fontsize=13,
    )


def _layer_positions_3d(H, layer_nodes):
    """Posizioni 2D dei nodi di un layer: layout sugli archi intra-layer;
    i nodi collegati solo con l'altro layer sono disposti su un anello esterno."""
    intra = H.subgraph(layer_nodes)
    comps = sorted(
        (c for c in nx.connected_components(intra) if len(c) > 1),
        key=len, reverse=True,
    )
    singletons = sorted(n for n in layer_nodes if intra.degree(n) == 0)

    def _normalized(nodes):
        """Layout di una componente, centrato e scalato nel cerchio di raggio 1."""
        sub = intra.subgraph(nodes).copy()
        if sub.number_of_nodes() == 2:
            a, b = sorted(sub.nodes())
            return {a: np.array([-1.0, 0.0]), b: np.array([1.0, 0.0])}
        try:
            p = nx.kamada_kawai_layout(sub, weight=None)
        except Exception:
            p = nx.spring_layout(sub, seed=LAYOUT_SEED)
        xy = np.array(list(p.values()))
        xy = xy - xy.mean(axis=0)
        r = np.linalg.norm(xy, axis=1).max() or 1.0
        return dict(zip(p.keys(), xy / r))

    pos = {}

    # ---- componente principale: occupa tutto il disco centrale (raggio 1)
    if comps:
        pos.update(_normalized(comps[0]))

    # ---- satelliti (componenti minori e nodi senza archi intra-layer):
    #      su un anello esterno, ciascuno in piccolo, senza comprimere il centro
    satellites = [sorted(c) for c in comps[1:]] + [[n] for n in singletons]
    if satellites:
        ring_r = 1.45 if comps else 0.9
        angles = np.linspace(0, 2 * np.pi, len(satellites), endpoint=False) + np.pi / 7
        for nodes, a in zip(satellites, angles):
            centre = ring_r * np.array([np.cos(a), np.sin(a)])
            if len(nodes) == 1:
                pos[nodes[0]] = centre
            else:
                size = min(0.35, 0.12 * np.sqrt(len(nodes)))
                for n, v in _normalized(nodes).items():
                    pos[n] = centre + size * v
    return pos


def draw_network_3d(ax, G, diag):
    """Versione per pannello di plot_3D_multilayer_network:
    un piano per omica, archi intra-layer colorati per layer,
    archi met–miRNA tratteggiati tra i piani, nodi colorati per grado."""
    H = G.subgraph([n for n, d in G.degree() if d > 0]).copy()
    ax.set_axis_off()

    if H.number_of_edges() == 0:
        ax.set_title(f"{diag}\nnessun arco stabile", fontsize=13)
        return

    layers = [l for l in LAYER_ORDER_3D
              if any(H.nodes[n]["layer"] == l for n in H.nodes())]
    z_levels = {l: i * Z_SCALE for i, l in enumerate(LAYER_ORDER_3D)}
    deg = dict(H.degree())

    # ---- posizioni 3D
    pos_3d = {}
    for l in layers:
        nodes_l = [n for n in H.nodes() if H.nodes[n]["layer"] == l]
        for n, (x, y) in _layer_positions_3d(H, nodes_l).items():
            pos_3d[n] = (x * XY_SCALE, y * XY_SCALE, z_levels[l])


    # ---- archi met–miRNA (sotto)
    for u, v, d in H.edges(data=True):
        if H.nodes[u]["layer"] != H.nodes[v]["layer"]:
            x, y, z = zip(pos_3d[u], pos_3d[v])
            ax.plot(x, y, z, linestyle="--", color=INTER_EDGE_COLOR_3D,
                    linewidth=0.6 + 1.2 * d["weight"], alpha=0.7, zorder=0)

    # ---- archi intra-layer
    for u, v, d in H.edges(data=True):
        lu = H.nodes[u]["layer"]
        if lu == H.nodes[v]["layer"]:
            x, y, z = zip(pos_3d[u], pos_3d[v])
            ax.plot(x, y, z, color=LAYER_EDGE_COLORS_3D[lu],
                    linewidth=0.6 + 1.5 * d["weight"], alpha=0.8, zorder=1)

    # ---- nodi: colormap del layer in funzione del grado
    for l in layers:
        nodes_l = [n for n in H.nodes() if H.nodes[n]["layer"] == l]
        d_l = np.array([deg[n] for n in nodes_l], dtype=float)
        norm = (d_l - d_l.min()) / (d_l.max() - d_l.min() + 1e-6)
        cmap = plt.get_cmap(LAYER_CMAPS_3D[l])
        xs, ys, zs = zip(*[pos_3d[n] for n in nodes_l])
        ax.scatter(xs, ys, zs, s=25 + 150 * norm, c=[cmap(v) for v in norm],
                   edgecolor="black", linewidth=0.5, alpha=0.95,
                   depthshade=False, zorder=2)

    # ---- etichette degli hub
    for n in sorted(deg, key=deg.get, reverse=True)[:N_LABELS_3D]:
        x, y, z = pos_3d[n]
        ax.text(x, y, z + 0.25, n, fontsize=6.5, ha="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

    # limiti fissi: il disco centrale e l'anello degli outlier entrano sempre
    xy_lim = 1.7 * XY_SCALE
    ax.set_xlim(-xy_lim, xy_lim)
    ax.set_ylim(-xy_lim, xy_lim)
    ax.set_zlim(-0.3, Z_SCALE * (len(LAYER_ORDER_3D) - 1) + 0.6)

    ax.view_init(elev=15, azim=45)
    ax.set_box_aspect([2.5, 2.5, 1.5], zoom=1.3)

    n_inter = sum(H.nodes[u]["layer"] != H.nodes[v]["layer"] for u, v in H.edges())
    ax.set_title(
        f"{diag}\n{H.number_of_nodes()} nodi, {H.number_of_edges()} archi "
        f"({n_inter} met–miRNA)",
        fontsize=13,
    )


def legend_3d():
    return [
        Line2D([0], [0], marker="o", ls="", markersize=9, markeredgecolor="black",
               markerfacecolor=plt.get_cmap(LAYER_CMAPS_3D["metabolomics"])(0.6),
               label="Metabolita (colore = grado)"),
        Line2D([0], [0], marker="o", ls="", markersize=9, markeredgecolor="black",
               markerfacecolor=plt.get_cmap(LAYER_CMAPS_3D["mirna"])(0.6),
               label="miRNA (colore = grado)"),
        Line2D([0], [0], color=LAYER_EDGE_COLORS_3D["metabolomics"], lw=2,
               label="met–met"),
        Line2D([0], [0], color=LAYER_EDGE_COLORS_3D["mirna"], lw=2,
               label="miRNA–miRNA"),
        Line2D([0], [0], color=INTER_EDGE_COLOR_3D, lw=2, ls="--",
               label="met–miRNA"),
    ]


def plot_fold(fold, graphs):
    if PLOT_MODE == "3d":
        fig = plt.figure(figsize=(10 * len(DIAGNOSIS), 10))
        fig.suptitle(f"Fold {fold} – reti multilayer stabili", fontsize=16, y=0.99)
        for i, diag in enumerate(DIAGNOSIS.values(), start=1):
            ax = fig.add_subplot(1, len(DIAGNOSIS), i, projection="3d")
            draw_network_3d(ax, graphs[diag], diag)
        fig.legend(handles=legend_3d(), loc="lower center", ncol=5,
                   frameon=False, fontsize=10)
        fig.subplots_adjust(left=0, right=1, bottom=0.04, top=0.88, wspace=0)

        for ext in ("svg", "png"):
            fig.savefig(os.path.join(FIG_DIR, f"networks3D_seed{fold}.{ext}"),
                        dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  figura salvata: networks3D_seed{fold}.svg/.png")
        return

    fig, axes = plt.subplots(1, len(DIAGNOSIS), figsize=(7 * len(DIAGNOSIS), 7.5))
    fig.suptitle(f"Fold {fold} – reti di correlazione stabili", fontsize=16)

    for ax, diag in zip(axes, DIAGNOSIS.values()):
        draw_network(ax, graphs[diag], diag)

    legend = [
        Line2D([0], [0], marker="o", ls="", markersize=9, markeredgecolor="black",
               markerfacecolor=LAYER_COLORS["metabolomics"], label="Metabolita"),
        Line2D([0], [0], marker="o", ls="", markersize=9, markeredgecolor="black",
               markerfacecolor=LAYER_COLORS["mirna"], label="miRNA"),
        Line2D([0], [0], color=SIGN_COLORS["positive"], lw=2, label="r > 0"),
        Line2D([0], [0], color=SIGN_COLORS["negative"], lw=2, label="r < 0"),
        Line2D([0], [0], color="grey", lw=2, label="intra-layer"),
        Line2D([0], [0], color="grey", lw=2, ls="--", label="met–miRNA"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=6, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

    for ext in ("svg", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"networks_seed{fold}.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  figura salvata: networks_seed{fold}.svg/.png")


# =============================================================================
#  MAIN
# =============================================================================
def main():
    os.makedirs(GRAPH_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    all_graphs = {}   # {fold: {diag: nx.Graph}}
    metrics = []

    for fold in range(1, N_FOLDS + 1):
        print(f"\n---- Fold {fold}")
        features = load_features(fold)
        all_graphs[fold] = {}

        for diag in DIAGNOSIS.values():
            path = os.path.join(EDGES_DIR, f"edges_pearson_stable_{diag}_seed{fold}.csv")
            if os.path.exists(path):
                edges = pd.read_csv(path)
            else:
                print(f"  [warn] {os.path.basename(path)} non trovato: rete vuota")
                edges = pd.DataFrame(columns=["feature1", "feature2", "weight"])

            G = build_graph(edges, features, fold, diag)
            save_graph(G, fold, diag)
            all_graphs[fold][diag] = G
            metrics.append(network_metrics(G, fold, diag))
            print(f"  {diag}: {G.number_of_edges()} archi")

        plot_fold(fold, all_graphs[fold])

    df_metrics = pd.DataFrame(metrics)
    df_metrics.to_csv(os.path.join(GRAPH_DIR, "network_metrics.csv"), index=False)
    print("\n=== METRICHE DI RETE ===")
    print(df_metrics.to_string(index=False))

    return all_graphs, df_metrics


if __name__ == "__main__":
    all_graphs, df_metrics = main()