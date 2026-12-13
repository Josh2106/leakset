"""Split-conformal prediction sets over candidate leak nodes.

Scores (lower = more conforming):
  LAC  (Sadinle et al. 2019):  s(x, y) = 1 - p_y
  APS  (Romano et al. 2020):   randomised cumulative mass up to and including y
  RAPS (Angelopoulos et al. 2021): APS + lam * max(0, rank(y) - k_reg)
Graph diffusion (DAPS-style, Zargarbashi et al. 2023): smooth each sample's score
vector over the junction graph, s' = (1 - lam) s + lam * D^-1 A s, so that nodes
near high-probability nodes are also considered likely. Calibration and test use
the same transformation, so the marginal coverage guarantee is preserved.

Guarantee: for exchangeable calibration/test data, P(y_test in C(x_test)) >= 1 - alpha.
"""
import networkx as nx
import numpy as np


def _qhat(cal_scores, alpha):
    n = len(cal_scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(cal_scores, level, method="higher"))


def lac_all(P):
    return 1.0 - P


def aps_all(P, rng, lam=0.0, k_reg=0):
    """Score of every candidate label for every sample (randomised APS / RAPS)."""
    order = np.argsort(-P, axis=1)
    Ps = np.take_along_axis(P, order, 1)
    cum = np.cumsum(Ps, 1)
    u = rng.uniform(size=(P.shape[0], 1))
    ranks = np.arange(1, P.shape[1] + 1)[None, :]
    pen = lam * np.maximum(0, ranks - k_reg)
    s_sorted = cum - u * Ps + pen
    S = np.empty_like(P)
    np.put_along_axis(S, order, s_sorted, 1)
    return S


def diffuse(S, A_row, lam):
    """Row-stochastic diffusion of score matrix S (B, NJ) over the junction graph."""
    if lam <= 0:
        return S
    return (1 - lam) * S + lam * S @ A_row.T


def junction_row_adj(net):
    A = net.A_bin[: net.nj, : net.nj].copy()
    d = A.sum(1, keepdims=True)
    d[d == 0] = 1
    return A / d


def calibrate_and_predict(S_cal, y_cal, S_test, alpha):
    q = _qhat(S_cal[np.arange(len(y_cal)), y_cal], alpha)
    return S_test <= q, q


def set_metrics(sets, y, net):
    cover = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    length = sets @ net.own_len
    conn = []
    for row in sets:
        nodes = np.flatnonzero(row)
        conn.append(len(nodes) > 0 and nx.is_connected(net.Gj.subgraph(nodes)))
    return {
        "coverage": float(cover.mean()),
        "size": float(size.mean()),
        "size_median": float(np.median(size)),
        "size_frac": float(size.mean() / net.nj),
        "length_m": float(length.mean()),
        "length_frac": float(length.mean() / net.own_len.sum()),
        "connected": float(np.mean(conn)),
        "empty": float((size == 0).mean()),
    }


def score_fn(method, P, rng, lam_raps=0.01, k_reg=2):
    if method == "lac":
        return lac_all(P)
    if method == "aps":
        return aps_all(P, rng)
    if method == "raps":
        return aps_all(P, rng, lam=lam_raps, k_reg=k_reg)
    raise ValueError(method)


def run_conformal(P_cal, y_cal, P_test, y_test, net, alpha, method, lam_diff=0.0, seed=0):
    rng = np.random.default_rng(seed)
    S_cal = score_fn(method, P_cal, rng)
    S_test = score_fn(method, P_test, rng)
    if lam_diff > 0:
        A = junction_row_adj(net)
        S_cal, S_test = diffuse(S_cal, A, lam_diff), diffuse(S_test, A, lam_diff)
    sets, q = calibrate_and_predict(S_cal, y_cal, S_test, alpha)
    m = set_metrics(sets, y_test, net)
    m["qhat"] = q
    return m, sets


def tune_diffusion(P_val, y_val, net, alpha, method, grid=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7), seed=0):
    """Pick the diffusion weight minimising mean set size, using a val-internal split
    (first half calibrates, second half evaluates) so test data is never touched."""
    h = len(y_val) // 2
    best = None
    for lam in grid:
        m, _ = run_conformal(P_val[:h], y_val[:h], P_val[h:], y_val[h:], net, alpha, method, lam, seed)
        if best is None or m["size"] < best[1]:
            best = (lam, m["size"])
    return best[0]
