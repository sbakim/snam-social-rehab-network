#!/usr/bin/env python3
"""
Theory-driven psychological construct network: analysis code for the revised manuscript.

Reads data/edges.csv and data/nodes.csv and writes every reported table to outputs/.

Conventions
  * Shortest-path measures (betweenness, closeness) use distance d(u,v) = 1 / w(u,v), so that
    stronger associations correspond to shorter paths.
  * Small-world sigma uses Erdos-Renyi G(n, p) random graphs with p equal to the observed density
    (100 connected graphs). Clustering and path length are computed on the unweighted graph.
  * Monte Carlo weight noise: each weight changes by -1, 0 or +1 with probabilities set by the
    edge's confidence level (A 0.10/0.80/0.10, B 0.25/0.50/0.25, C 0.35/0.30/0.35) and is kept
    within 1-3.
  * Composite link-prediction score: each of five indices (common neighbours, Jaccard, Adamic-Adar,
    preferential attachment, resource allocation), computed on the unweighted graph, is divided by
    its maximum over all non-adjacent pairs; the five rescaled scores are averaged.
  * Seeds: --seed (default 2026) for every random procedure; Louvain uses seed 42.

Usage:  python snam_analysis.py [--data DIR] [--out DIR] [--seed 2026] [--mc-iterations 1000]
Edge columns: node1, node2, weight (1-3), confidence (A/B/C), evidence_type. Optional extra columns
named confidence_* are analysed as alternative codings in the Monte Carlo and stratification runs.
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score

MEASURES = ["weighted_degree", "betweenness", "closeness", "eigenvector", "pagerank"]
LP_INDICES = ["common_neighbors", "jaccard", "adamic_adar", "preferential_attachment", "resource_allocation"]
NOISE_P = {"A": [0.10, 0.80, 0.10], "B": [0.25, 0.50, 0.25], "C": [0.35, 0.30, 0.35]}
LOUVAIN_SEED = 42


def build_graph(edges, nodes, weights=None, keep=None):
    G = nx.Graph()
    for r in nodes.itertuples(index=False):
        G.add_node(r.node, cluster=r.cluster)
    w_all = edges["weight"].to_numpy(float) if weights is None else np.asarray(weights, float)
    for i, r in enumerate(edges.itertuples(index=False)):
        if keep is not None and not keep(r):
            continue
        G.add_edge(r.node1, r.node2, weight=float(w_all[i]), distance=1.0 / float(w_all[i]))
    return G


def eigenvector(G):
    """Eigenvector centrality: the leading eigenvector of the weighted adjacency matrix, unit norm.

    Computed with a dense symmetric eigensolver, which is deterministic (an iterative solver with a
    random start vector leaves round-off noise where the exact value is 0). In a disconnected graph
    the leading eigenvector is 0 outside the component with the largest leading eigenvalue. If that
    eigenvalue were tied between components, the all-ones vector is projected onto its eigenspace
    (the limit of power iteration from a uniform start).
    """
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    w, V = np.linalg.eigh(A)
    P = V[:, np.isclose(w, w[-1], rtol=0, atol=1e-9)]
    v = P @ (P.T @ np.ones(len(nodes)))
    v = v / np.linalg.norm(v)
    v[np.abs(v) < 1e-12] = 0.0
    return dict(zip(nodes, v))


def centralities(G):
    out = {
        "weighted_degree": dict(G.degree(weight="weight")),
        "betweenness": nx.betweenness_centrality(G, weight="distance", normalized=True),
        "closeness": nx.closeness_centrality(G, distance="distance"),
        "pagerank": nx.pagerank(G, weight="weight"),
    }
    out["eigenvector"] = eigenvector(G)
    # Rounding makes mathematically tied values exact ties, so that rank ties do not depend on
    # floating-point summation order.
    return pd.DataFrame(out)[MEASURES].reindex(list(G.nodes())).round(10)


def safe_rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def rank_agreement(base, other):
    other = other.reindex(base.index)
    return {m: safe_rho(base[m], other[m].fillna(0.0)) for m in MEASURES}


def top_k(df, k=5, measure="weighted_degree"):
    return list(df[measure].sort_values(ascending=False, kind="mergesort").index[:k])


def descriptives(G):
    degs = dict(G.degree())
    labels = nx.get_node_attributes(G, "cluster")
    gt = [{v for v in G if labels[v] == c} for c in sorted(set(labels.values()))]
    tri = [c for c in nx.enumerate_all_cliques(G) if len(c) == 3]
    span = [len({labels[v] for v in t}) for t in tri]
    rows = [
        ("nodes", G.number_of_nodes()), ("edges", G.number_of_edges()), ("density", nx.density(G)),
        ("average_degree", 2 * G.number_of_edges() / G.number_of_nodes()),
        ("weighted_average_degree", 2 * G.size(weight="weight") / G.number_of_nodes()),
        ("degree_min", min(degs.values())), ("degree_max", max(degs.values())),
        ("diameter", nx.diameter(G)), ("average_path_length", nx.average_shortest_path_length(G)),
        ("average_local_clustering", nx.average_clustering(G)),
        ("degree_assortativity", nx.degree_assortativity_coefficient(G)),
        ("modularity_theoretical_clusters", nx.community.modularity(G, gt, weight="weight")),
        ("triangles", len(tri)), ("triangles_within_one_cluster", sum(s == 1 for s in span)),
        ("triangles_spanning_two_clusters", sum(s == 2 for s in span)),
        ("triangles_spanning_three_clusters", sum(s == 3 for s in span)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def labels_of(partition):
    return {v: i for i, c in enumerate(partition) for v in c}


def nmi(G, partition, gt_labels):
    lab, order = labels_of(partition), list(G.nodes())
    return float(normalized_mutual_info_score([gt_labels[v] for v in order], [lab[v] for v in order]))


def community_detection(G):
    gt_labels = nx.get_node_attributes(G, "cluster")
    gt = [{v for v in G if gt_labels[v] == c} for c in sorted(set(gt_labels.values()))]
    parts = {
        "Louvain": [set(c) for c in nx.community.louvain_communities(G, weight="weight", seed=LOUVAIN_SEED)],
        "Greedy modularity": [set(c) for c in nx.community.greedy_modularity_communities(G, weight="weight")],
        "Label propagation": [set(c) for c in nx.community.label_propagation_communities(G)],
    }
    best = None
    for level in nx.community.girvan_newman(G):  # edge betweenness on the unweighted graph; max-Q level kept
        level = [set(c) for c in level]
        q = nx.community.modularity(G, level, weight="weight")
        if best is None or q > best[0] + 1e-12:
            best = (q, level)
    parts["Girvan-Newman"] = best[1]
    parts["Theoretical clusters"] = gt
    table = pd.DataFrame([dict(algorithm=k, communities=len(p),
                               modularity=nx.community.modularity(G, p, weight="weight"),
                               nmi=nmi(G, p, gt_labels)) for k, p in parts.items()])
    membership = pd.DataFrame({k: pd.Series(labels_of(p)) for k, p in parts.items()}).reindex(list(G.nodes()))
    membership.insert(0, "theoretical_cluster", pd.Series(gt_labels))
    return table, membership


def small_world(G, seed, n_rand=100):
    n = G.number_of_nodes()
    H = nx.Graph(G.edges())
    C, L = nx.average_clustering(H), nx.average_shortest_path_length(H)
    rng = np.random.default_rng(seed)
    Cs, Ls, p = [], [], nx.density(H)
    while len(Cs) < n_rand:
        R = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(2**31 - 1)))
        if nx.is_connected(R):
            Cs.append(nx.average_clustering(R)); Ls.append(nx.average_shortest_path_length(R))
    cr, lr = C / np.mean(Cs), L / np.mean(Ls)
    return pd.DataFrame([dict(random_graphs=n_rand, C=C, L=L, C_rand=np.mean(Cs), L_rand=np.mean(Ls),
                              C_over_C_rand=cr, L_over_L_rand=lr, sigma=cr / lr)])


def link_prediction(G):
    labels = nx.get_node_attributes(G, "cluster")
    order = {n: i for i, n in enumerate(G.nodes())}  # node order of nodes.csv
    pairs = sorted((tuple(sorted(p, key=order.get)) for p in nx.non_edges(G)),
                   key=lambda p: (order[p[0]], order[p[1]]))  # fixed order: nx.non_edges iterates a set
    H = nx.Graph(); H.add_nodes_from(G.nodes()); H.add_edges_from(G.edges())
    S = pd.DataFrame({
        "common_neighbors": [len(list(nx.common_neighbors(H, u, v))) for u, v in pairs],
        "jaccard": [s for *_, s in nx.jaccard_coefficient(H, pairs)],
        "adamic_adar": [s for *_, s in nx.adamic_adar_index(H, pairs)],
        "preferential_attachment": [s for *_, s in nx.preferential_attachment(H, pairs)],
        "resource_allocation": [s for *_, s in nx.resource_allocation_index(H, pairs)],
    })
    S.insert(0, "node2", [b for _, b in pairs]); S.insert(0, "node1", [a for a, _ in pairs])
    mx = S[LP_INDICES].max().replace(0, np.nan)
    S["composite"] = (S[LP_INDICES] / mx).fillna(0.0).mean(axis=1)
    S["type"] = np.where([labels[a] == labels[b] for a, b in pairs], "within-cluster", "cross-cluster")
    return S.sort_values("composite", ascending=False, kind="mergesort").reset_index(drop=True)


def leave_one_edge_out(G, base):
    rows = []
    for u, v, d in G.edges(data=True):
        H = G.copy(); H.remove_edge(u, v)
        r = dict(edge=f"{u} -- {v}", weight=d["weight"], connected_after_removal=nx.is_connected(H))
        r.update(rank_agreement(base, centralities(H)))
        rows.append(r)
    return pd.DataFrame(rows)


def monte_carlo(edges, nodes, base, coding, n_iter, seed):
    rng = np.random.default_rng(seed)
    probs = np.array([NOISE_P[c] for c in edges[coding]])
    w0 = edges["weight"].to_numpy(float)
    rows = []
    for it in range(n_iter):
        noise = np.array([rng.choice([-1, 0, 1], p=p) for p in probs])
        r = dict(coding=coding, iteration=it)
        r.update(rank_agreement(base, centralities(build_graph(edges, nodes, weights=np.clip(w0 + noise, 1, 3)))))
        rows.append(r)
    return pd.DataFrame(rows)


def confidence_stratification(edges, nodes, base, codings):
    rows, full_top = [], set(top_k(base))
    for col in codings:
        for label, allowed in [("A+B", "AB"), ("A only", "A")]:
            G = build_graph(edges, nodes, keep=lambda r, col=col, allowed=allowed: getattr(r, col) in allowed)
            C = centralities(G)
            r = dict(coding=col, subnetwork=label, edges=G.number_of_edges(),
                     isolated_nodes=nx.number_of_isolates(G), isolated=", ".join(sorted(nx.isolates(G))),
                     top5_weighted_degree=", ".join(top_k(C.fillna(0))),
                     top5_same_as_full=set(top_k(C.fillna(0))) == full_top)
            r.update(rank_agreement(base, C))
            rows.append(r)
    return pd.DataFrame(rows)


def evidence_type_sensitivity(edges, nodes, base):
    rows = []
    for t in sorted(edges["evidence_type"].unique()):
        G = build_graph(edges, nodes, keep=lambda r, t=t: r.evidence_type == t)
        r = dict(evidence_type=t, edges=G.number_of_edges(), isolated_nodes=nx.number_of_isolates(G))
        r.update(rank_agreement(base, centralities(G)))
        rows.append(r)
    return pd.DataFrame(rows)


def attack_tolerance(G, base, seed, n_random=1000):
    n = G.number_of_nodes()

    def lcc(H):
        return max((len(c) for c in nx.connected_components(H)), default=0) / n

    def run(pick):
        H, curve = G.copy(), [lcc(G)]
        while H.number_of_nodes():
            H.remove_node(pick(H)); curve.append(lcc(H))
        return np.array(curve)

    def below_half(curve):
        return int(np.argmax(curve < 0.5))

    order = iter(base["weighted_degree"].sort_values(ascending=False, kind="mergesort").index)
    targeted = run(lambda H: next(order))
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(n_random):
        perm = iter(rng.permutation(list(G.nodes())))
        rand.append(run(lambda H: next(perm)))
    rand = np.array(rand)
    rb = [below_half(c) for c in rand]
    summary = pd.DataFrame([
        dict(strategy="targeted (weighted degree order)", nodes_removed_until_lcc_below_50pct=below_half(targeted)),
        dict(strategy=f"random (median of {n_random})", nodes_removed_until_lcc_below_50pct=float(np.median(rb)),
             q25=float(np.percentile(rb, 25)), q75=float(np.percentile(rb, 75)))])
    curves = pd.DataFrame({"targeted": targeted, "random_mean": rand.mean(axis=0)})
    curves.index.name = "nodes_removed"
    return summary, curves


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(here / "data"))
    ap.add_argument("--out", default=str(here / "outputs"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mc-iterations", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    edges = pd.read_csv(Path(args.data) / "edges.csv")
    nodes = pd.read_csv(Path(args.data) / "nodes.csv")
    codings = ["confidence"] + [c for c in edges.columns if c.startswith("confidence_")]
    G = build_graph(edges, nodes)
    assert nx.is_connected(G), "the full network should be connected"

    descriptives(G).to_csv(out / "table1_descriptives.csv", index=False)
    base = centralities(G)
    t2 = base.copy()
    t2.insert(0, "cluster", pd.Series(nx.get_node_attributes(G, "cluster")))
    for m in MEASURES:
        t2[f"rank_{m}"] = base[m].rank(ascending=False, method="min").astype(int)
    t2.sort_values("weighted_degree", ascending=False, kind="mergesort").to_csv(out / "table2_centrality.csv", index_label="node")
    base.corr(method="spearman").to_csv(out / "centrality_spearman_matrix.csv")

    t3, membership = community_detection(G)
    t3.to_csv(out / "table3_community_detection.csv", index=False)
    membership.to_csv(out / "community_membership.csv", index_label="node")
    small_world(G, args.seed).to_csv(out / "small_world.csv", index=False)
    lp = link_prediction(G)
    lp.to_csv(out / "link_prediction_all_nonedges.csv", index=False)
    lp.head(15).to_csv(out / "table4_link_prediction_top15.csv", index=False)

    loeo = leave_one_edge_out(G, base); loeo.to_csv(out / "robustness_leave_one_edge_out.csv", index=False)
    mc = pd.concat([monte_carlo(edges, nodes, base, c, args.mc_iterations, args.seed) for c in codings], ignore_index=True)
    mc.to_csv(out / "robustness_monte_carlo_iterations.csv", index=False)
    strat = confidence_stratification(edges, nodes, base, codings)
    strat.to_csv(out / "robustness_confidence_stratification.csv", index=False)
    ev = evidence_type_sensitivity(edges, nodes, base); ev.to_csv(out / "robustness_evidence_type.csv", index=False)
    att, curves = attack_tolerance(G, base, args.seed)
    att.to_csv(out / "robustness_attack_tolerance.csv", index=False); curves.to_csv(out / "robustness_attack_curves.csv")

    rows = [dict(analysis="Edge perturbation (leave one edge out), mean", **loeo[MEASURES].mean().to_dict()),
            dict(analysis="Edge perturbation (leave one edge out), minimum", **loeo[MEASURES].min().to_dict())]
    for c, g in mc.groupby("coding", sort=False):
        rows.append(dict(analysis=f"Monte Carlo weight noise, mean ({c})", **g[MEASURES].mean().to_dict()))
    for r in strat.itertuples(index=False):
        rows.append(dict(analysis=f"Confidence stratification: {r.subnetwork} vs full ({r.coding})", **{m: getattr(r, m) for m in MEASURES}))
    for r in ev.itertuples(index=False):
        rows.append(dict(analysis=f"Evidence type only: {r.evidence_type} vs full", **{m: getattr(r, m) for m in MEASURES}))
    t5 = pd.DataFrame(rows); t5["mean_over_measures"] = t5[MEASURES].mean(axis=1)
    t5.to_csv(out / "table5_robustness_spearman.csv", index=False)

    info = dict(run_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), seed=args.seed,
                louvain_seed=LOUVAIN_SEED, mc_iterations=args.mc_iterations, python=platform.python_version(),
                networkx=nx.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                scikit_learn=sklearn.__version__, edges=len(edges), nodes=len(nodes))
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
