# Theory-driven psychological symptom network for social rehabilitation: data, evidence table and code

This repository accompanies the article "A Theory-Driven Psychological Symptom Network for Social Rehabilitation" (Social Network Analysis and Mining, revised version). It holds everything needed to reproduce every table and every value reported in the article.

## Contents

| Path | What it is |
|---|---|
| `data/nodes.csv` | The 21 constructs and their theoretical clusters |
| `data/edges.csv` | The 39 edges with weight (1–3), confidence level (A/B/C) and evidence type, as analysed; the `*_submitted` columns give the coding of the first submission, for comparison |
| `evidence/Table_S1_edge_evidence.csv` | Supplementary Table S1: for each edge, the supporting sources with DOIs, the association they report, the weight and its basis (`threshold` or `judgment`), the confidence level and notes |
| `snam_analysis.py` | The analysis: centrality, community detection, small-world coefficient, link prediction and the five robustness analyses |
| `outputs/` | The tables written by `snam_analysis.py`; `run_info.json` records the software versions and seeds |

## Running the analysis

Requires Python 3.10 or later with networkx, numpy, pandas, scipy and scikit-learn. The reported results were produced with Python 3.13, NetworkX 3.7, NumPy 2.5, pandas 3.0, SciPy 1.18 and scikit-learn 1.9.

```
python snam_analysis.py --data data --out outputs --seed 2026 --mc-iterations 1000
```

The run takes well under a minute and writes the tables to `outputs/`.

## Analytic conventions

- Betweenness and closeness use the distance d(u,v) = 1/w(u,v), so that stronger associations are shorter paths. Weighted degree, eigenvector centrality and PageRank use the weights directly.
- Community detection: Louvain (resolution 1, seed 42) and greedy modularity on the weights; semi-synchronous label propagation and Girvan–Newman on the unweighted graph, with the Girvan–Newman level of highest weighted modularity reported. Agreement with the theoretical clusters is normalized mutual information.
- Small-world coefficient σ: clustering and path length of the unweighted graph against the means of 100 connected Erdős–Rényi G(n, p) graphs with p equal to the observed density.
- Link prediction: five indices (common neighbours, Jaccard, Adamic–Adar, preferential attachment, resource allocation) on the unweighted graph for all 171 non-adjacent pairs; each index is divided by its maximum over those pairs and the five are averaged.
- Robustness: leave-one-edge-out; Monte Carlo weight noise (each weight changes by −1, 0 or +1 with probabilities 0.10/0.80/0.10 for Level A, 0.25/0.50/0.25 for Level B and 0.35/0.30/0.35 for Level C edges, kept within 1–3; 1,000 iterations); subnetworks of Level A and B, or Level A, edges only; targeted and random node removal; subnetworks of a single evidence type. Agreement is the Spearman correlation of each centrality measure with the full network.
- Every random procedure uses seed 2026 (Louvain: 42).

## Weights and confidence levels

Where the best available source reported a bivariate correlation or odds ratio for the pair, or a pooled meta-analytic estimate of one, the weight follows fixed thresholds: 3 for |r| ≥ 0.40 or OR ≥ 2.0, 2 for |r| = 0.20–0.39 or OR = 1.5–1.9, and 1 below these. Other weights were set by author consensus. Confidence levels: A, a meta-analysis or several independent longitudinal studies; B, a single longitudinal study or several cross-sectional replications; C, a single cross-sectional study or theoretical justification. Table S1 gives the basis of each edge's weight and level.

## Citation

If you use these materials, please cite the accompanying article in Social Network Analysis and Mining.
