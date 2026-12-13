"""Shared utilities: network graph, dataset loading, sensor placement, metrics."""
import warnings

import networkx as nx
import numpy as np
import wntr

from simulate import NETWORKS, load, nominal

warnings.filterwarnings("ignore")


class Net:
    """Static description of a water network as a graph over all nodes.

    Node order: junctions first (these are the leak candidates / class labels),
    then reservoirs and tanks.
    """

    def __init__(self, name):
        self.name = name
        hours = NETWORKS[name]["hours"]
        wn = load(name, max(hours) * 3600)
        self.wn = wn
        self.junctions = list(wn.junction_name_list)
        self.nodes = self.junctions + list(wn.reservoir_name_list) + list(wn.tank_name_list)
        self.nj, self.n = len(self.junctions), len(self.nodes)
        ix = {v: i for i, v in enumerate(self.nodes)}

        # Weighted undirected graph. Pipe weight = Hazen-Williams conductance
        # C * D^2.63 / L^0.54 (relative ease of flow); pumps/valves get the median pipe weight.
        G = nx.Graph()
        G.add_nodes_from(range(self.n))
        w_pipes = []
        for name_, link in wn.links():
            a, b = ix[link.start_node_name], ix[link.end_node_name]
            if link.link_type == "Pipe":
                w = link.roughness * link.diameter ** 2.63 / max(link.length, 1.0) ** 0.54
                w_pipes.append(w)
                G.add_edge(a, b, w=w, length=link.length, kind="pipe")
            else:
                G.add_edge(a, b, w=None, length=0.0, kind=link.link_type)
        med = float(np.median(w_pipes))
        for a, b, d in G.edges(data=True):
            if d["w"] is None:
                d["w"] = med
        self.G = G

        W = np.zeros((self.n, self.n))
        for a, b, d in G.edges(data=True):
            W[a, b] = W[b, a] = d["w"] / med
        self.A_bin = (W > 0).astype(np.float64)
        self.W = W

        # Static node features: elevation (reservoir head / tank elevation for non-junctions).
        elev = []
        for v in self.nodes:
            nd = wn.get_node(v)
            elev.append(getattr(nd, "elevation", None) if nd.node_type != "Reservoir" else nd.base_head)
        elev = np.array(elev, np.float64)
        self.elev = (elev - elev.mean()) / (elev.std() + 1e-9)
        self.nom = nominal(name)  # hour -> nominal junction pressure

        # Junction-only shortest paths: hops and metres (for ATD metrics).
        Gj = G.subgraph(range(self.n)).copy()
        self.hops = np.full((self.nj, self.nj), np.inf)
        self.metres = np.full((self.nj, self.nj), np.inf)
        for s, d in nx.all_pairs_shortest_path_length(Gj):
            if s < self.nj:
                for t, h in d.items():
                    if t < self.nj:
                        self.hops[s, t] = h
        for s, d in nx.all_pairs_dijkstra_path_length(Gj, weight="length"):
            if s < self.nj:
                for t, m in d.items():
                    if t < self.nj:
                        self.metres[s, t] = m

        # "Inspection length" owned by each junction: half of every incident pipe.
        self.own_len = np.zeros(self.nj)
        for a, b, d in G.edges(data=True):
            if d["kind"] == "pipe":
                if a < self.nj:
                    self.own_len[a] += d["length"] / 2
                if b < self.nj:
                    self.own_len[b] += d["length"] / 2
        self.Gj = G.subgraph(range(self.nj)).copy()

    def norm_adj(self, weighted=True, self_loops=True):
        A = (self.W if weighted else self.A_bin).copy()
        if self_loops:
            A = A + np.eye(self.n)
        d = A.sum(1)
        Dm = np.diag(1.0 / np.sqrt(d))
        return Dm @ A @ Dm


def load_data(name, seed=1, jitter=0.05, root="data"):
    z = np.load(f"{root}/{name}_s{seed}_j{jitter}.npz")
    return {k: z[k] for k in z.files}


def split_indices(n, seed, frac=(0.6, 0.1, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    c = np.cumsum([int(f * n) for f in frac[:-1]])
    return {"train": p[:c[0]], "val": p[c[0]:c[1]], "cal": p[c[1]:c[2]], "test": p[c[2]:]}


def place_sensors(X_train, y_train, nj, k, noise=0.1):
    """Greedy max-coverage sensor placement on the empirical leak-sensitivity matrix.

    S[j, i] = median residual at junction i over training leaks at junction j.
    A sensor at i 'covers' leak node j if S[j, i] > 2 * noise. Greedily add the sensor
    covering the most uncovered leak nodes; ties broken by total sensitivity.
    """
    S = np.zeros((nj, nj))
    for j in range(nj):
        m = y_train == j
        if m.any():
            S[j] = np.median(X_train[m], axis=0)
    cover = S > 2 * noise
    chosen, covered = [], np.zeros(nj, bool)
    for _ in range(k):
        gain = [(-1, -1) if i in chosen else ((cover[:, i] & ~covered).sum(), S[:, i].sum()) for i in range(nj)]
        i = max(range(nj), key=lambda t: gain[t])
        chosen.append(i)
        covered |= cover[:, i]
    return sorted(chosen), float(covered.mean())


def topk_acc(P, y, k):
    top = np.argsort(-P, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def point_metrics(P, y, net):
    pred = P.argmax(1)
    return {
        "top1": float((pred == y).mean()),
        "top5": topk_acc(P, y, 5),
        "atd_hops": float(net.hops[pred, y].mean()),
        "atd_m": float(net.metres[pred, y].mean()),
    }
