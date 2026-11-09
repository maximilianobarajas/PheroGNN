from __future__ import annotations
from pathlib import Path
from typing import Optional
import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Amazon, Coauthor, Planetoid, WebKB
import torch_geometric.transforms as T
from torch_geometric.utils import to_undirected, coalesce


def two_hop_edge_index(edge_index: torch.Tensor, num_nodes: int,
                        dtype: torch.dtype = torch.long) -> torch.Tensor:
    """Strict 2-hop edges: pairs reachable in exactly 2 steps, excluding any
    pair that is already a 1-hop edge or a self-loop. Used by PheroH2 to give
    heterophilic graphs ("my neighbor's neighbor is more likely my class"
    -- the H2GCN / monophily observation) an explicit, separate channel
    rather than folding 2-hop information into a 1-hop-only aggregator.

    `dtype` defaults to int64 (every existing caller needs it, to concatenate
    with other int64 edge_index tensors) but ogbn-arxiv's exact pool
    (~590M pairs) passes int32 to halve its RAM footprint (~9.4GB -> ~4.7GB)
    -- material when it is cached _and_ cloned (build_model /
    _PheroRewireBase) simultaneously in system RAM at once; scipy's own
    `A2.row`/`A2.col` are already int32 under the hood for a graph this
    size, so this also skips a wasteful int64 upcast rather than adding one."""
    src, dst = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    A.data[:] = 1
    A2 = (A @ A).tocsr()
    A2.data[:] = 1
    A2 = A2 - A2.multiply(A)
    A2.setdiag(0)
    A2.eliminate_zeros()
    A2 = A2.tocoo()
    torch_dtype = {torch.long: np.int64, torch.int32: np.int32}.get(dtype, np.int64)
    return torch.tensor(np.stack([A2.row, A2.col]).astype(torch_dtype), dtype=dtype)


def two_hop_edge_index_sampled(edge_index: torch.Tensor, num_nodes: int,
                                samples_per_node: int = 20, seed: int = 0) -> torch.Tensor:
    """Randomly-sampled approximation of `two_hop_edge_index` for graphs
    where the exact strict 2-hop set is too large to materialize (ogbn-arxiv:
    ~590M strict pairs, ~9.4GB just for the index tensor, from average degree
    ~14 squared over 169k nodes). Does two random single-hop walks per sample
    (uniform over each node's neighbors, via CSR row slicing) instead of the
    full sparse matrix product -- a standard neighbor-sampling approximation,
    not an exact strict-2-hop set (may include a few pairs that are also
    1-hop edges; PheroRewire's promotion logic tolerates redundant candidates
    fine, it just wastes a slot, not correctness)."""
    rng = np.random.default_rng(seed)
    src, dst = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    indptr, indices = A.indptr, A.indices
    degree = np.diff(indptr)

    nodes = np.repeat(np.arange(num_nodes), samples_per_node)
    valid = degree[nodes] > 0
    nodes = nodes[valid]
    offset1 = (rng.random(len(nodes)) * degree[nodes]).astype(np.int64)
    mid = indices[indptr[nodes] + offset1]

    valid2 = degree[mid] > 0
    nodes, mid = nodes[valid2], mid[valid2]
    offset2 = (rng.random(len(nodes)) * degree[mid]).astype(np.int64)
    end = indices[indptr[mid] + offset2]

    keep = end != nodes
    pairs = np.unique(np.stack([nodes[keep], end[keep]]), axis=1)
    return torch.tensor(pairs, dtype=torch.long)


def n_hop_edge_index(edge_index: torch.Tensor, num_nodes: int, hops: int) -> torch.Tensor:
    """Strict n-hop candidate pairs: reachable via a walk of exactly `hops`
    steps that is not already reachable in any shorter number of steps (or
    a self-loop). Generalizes two_hop_edge_index (hops=2) to deeper
    candidate pools for PheroRewire -- unlike feature-similarity candidates
    (which proved harmful: they connect nodes that merely look alike, not
    nodes reachable via a meaningful structural path), this stays purely
    graph-topological, just reaching further than 2 hops."""
    if hops < 2:
        raise ValueError("n_hop_edge_index is only meaningful for hops >= 2")
    src, dst = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    A.data[:] = 1
    power = A.copy()
    union = A.copy()
    for k in range(2, hops + 1):
        power = (power @ A).tocsr()
        power.data[:] = 1
        if k < hops:
            union = (union + power).tocsr()
            union.data[:] = 1
    strict = power - power.multiply(union)
    strict.setdiag(0)
    strict.eliminate_zeros()
    strict = strict.tocoo()
    return torch.tensor(np.stack([strict.row, strict.col]), dtype=torch.long)


def feature_similarity_edge_index(x: torch.Tensor, edge_index: torch.Tensor,
                                   num_nodes: int, k: int = 10,
                                   chunk_size: int = 2000) -> torch.Tensor:
    """Top-k feature-cosine-similarity candidate pairs, excluding existing
    1-hop edges and self-loops. A second, non-structural candidate pool for
    PheroRewire: unlike the strict 2-hop pool (two_hop_edge_index), which
    can only ever propose a pair that is already structurally nearby, this
    can propose a shortcut between two nodes that look alike in feature
    space but are far apart in the graph -- the kind of edge ACO-style
    pheromone reinforcement should be positioned to discover if a genuine
    long-range shortcut is what a dataset actually needs (tested after
    strict 2-hop rewiring alone proved dataset-narrow: significant only on
    Amazon Photo)."""
    x = x.float()
    x_norm = torch.nn.functional.normalize(x, p=2, dim=1, eps=1e-8)
    existing = set(map(tuple, edge_index.t().tolist()))
    k = min(k, num_nodes - 1)
    rows, cols = [], []
    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        sims = x_norm[start:end] @ x_norm.t()
        for i in range(end - start):
            sims[i, start + i] = -1.0
        topk = sims.topk(k, dim=1).indices
        for i in range(end - start):
            u = start + i
            for v in topk[i].tolist():
                if (u, v) in existing or (v, u) in existing:
                    continue
                rows.append(u)
                cols.append(v)
    if not rows:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor([rows, cols], dtype=torch.long)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_masks(y, seed, train_ratio=.6, val_ratio=.2, ignore_label: Optional[int] = None):
    rng = np.random.default_rng(seed)
    n = y.numel()
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)
    y_cpu = y.cpu().numpy()
    for c in np.unique(y_cpu):
        if ignore_label is not None and int(c) == ignore_label:
            continue
        idx = np.where(y_cpu == c)[0]
        rng.shuffle(idx)
        nt = int(len(idx) * train_ratio)
        nv = int(len(idx) * val_ratio)
        train[idx[:nt]] = True
        val[idx[nt:nt + nv]] = True
        test[idx[nt + nv:]] = True
    return train, val, test


def synthetic_fraud(seed=0, num_legit=420, num_fraud=80, num_features=16) -> Data:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n = num_legit + num_fraud
    x0 = rng.normal(0, 1, (num_legit, num_features))
    x1 = rng.normal(.35, 1.15, (num_fraud, num_features))
    x1[:, :min(4, num_features)] += .65
    x = torch.tensor(np.vstack([x0, x1]), dtype=torch.float)
    y = torch.zeros(n, dtype=torch.long)
    y[num_legit:] = 1

    edges = []
    communities = np.array_split(np.arange(num_legit), 4)
    for com in communities:
        for u in com:
            candidates = rng.choice(com, size=min(5, len(com) - 1), replace=False)
            edges.extend((int(u), int(v)) for v in candidates if u != v)
    fraud_nodes = np.arange(num_legit, n)
    for k, u in enumerate(fraud_nodes):
        edges.append((int(u), int(fraud_nodes[(k + 1) % num_fraud])))
        edges.append((int(u), int(fraud_nodes[(k + 3) % num_fraud])))
    for _ in range(120):
        u, v = rng.choice(fraud_nodes, 2, replace=False)
        edges.append((int(u), int(v)))
    for _ in range(85):
        u = int(rng.choice(fraud_nodes))
        v = int(rng.integers(0, num_legit))
        edges.append((u, v))

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_index = coalesce(to_undirected(edge_index), num_nodes=n)
    train, val, test = stratified_masks(y, seed)
    data = Data(x=x, y=y, edge_index=edge_index, train_mask=train, val_mask=val, test_mask=test)
    data.dataset_name = "synthetic"
    data.num_classes = 2
    return data


def planetoid(name, root="data/planetoid", seed=0, use_public_split=True) -> Data:
    ds = Planetoid(root=root, name=name, transform=T.NormalizeFeatures())
    data = ds[0]
    if not use_public_split:
        data.train_mask, data.val_mask, data.test_mask = stratified_masks(data.y, seed)
    data.dataset_name = name.lower()
    data.num_classes = ds.num_classes
    return data


def webkb(name, root="data/webkb", seed=0) -> Data:
    """Small, strongly heterophilic web-page graphs (Texas/Wisconsin/Cornell,
    geom-gcn splits) — a natural stress test for the heterophily-aware
    pheromone mechanisms, which target exactly this regime. Ships with 10
    standard random splits; seed selects one (wrapping past 10) so repeated
    seeds still vary the split like every other dataset here."""
    ds = WebKB(root=root, name=name, transform=T.NormalizeFeatures())
    data = ds[0]
    # PyG's raw WebKB graphs are DIRECTED hyperlink graphs (only ~13-23% of
    # edges are mutual, confirmed empirically) -- every symmetric-normalized
    # aggregator in this project (GCN/FAGCN/APPNP/GPR-style) silently ran on
    # this directed graph until now. Standard heterophily-benchmark practice
    # (Geom-GCN and everything built on its splits) treats these as
    # undirected; same convention already used for `elliptic()` below.
    data.edge_index = coalesce(to_undirected(data.edge_index), num_nodes=data.num_nodes)
    split = seed % data.train_mask.size(1)
    data.train_mask = data.train_mask[:, split]
    data.val_mask = data.val_mask[:, split]
    data.test_mask = data.test_mask[:, split]
    data.dataset_name = name.lower()
    data.num_classes = ds.num_classes
    return data


def ogbn_arxiv(root="data/ogb") -> Data:
    """ogbn-arxiv (Hu et al., OGB, NeurIPS 2020): 169,343 CS-arXiv papers,
    128-dim word2vec-averaged title/abstract embeddings, 40 subject-area
    classes, standard OGB train/valid/test split by publication year (not
    random -- a real distribution shift, unlike every other dataset here).
    Two orders of magnitude bigger than any other graph in this project,
    included to test whether the validated pheromone-rewiring mechanism
    (section 6/7 of the README) generalizes past small citation/web graphs.
    The raw graph is a DIRECTED citation edge (paper -> cited paper); made
    undirected here from the start, for the same reason the WebKB loader
    above was fixed to do this -- every symmetric-normalized aggregator in
    this project assumes bidirectional message flow."""
    import torch.serialization
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage
    from ogb.nodeproppred import PygNodePropPredDataset
    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])

    ds = PygNodePropPredDataset(name="ogbn-arxiv", root=root)
    data = ds[0]
    data.y = data.y.view(-1)
    data.edge_index = coalesce(to_undirected(data.edge_index), num_nodes=data.num_nodes)

    split = ds.get_idx_split()
    num_nodes = data.num_nodes
    data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.train_mask[split["train"]] = True
    data.val_mask[split["valid"]] = True
    data.test_mask[split["test"]] = True

    data.dataset_name = "ogbn_arxiv"
    data.num_classes = ds.num_classes
    return data


def amazon(name, root="data/amazon", seed=0) -> Data:
    """Amazon co-purchase graphs (Photo/Computers) — larger homophilic
    benchmarks with no official split, so we stratify like the synthetic
    fraud graph. Unlike Planetoid's binary bag-of-words, these are sparse
    count features; L1 row-normalization squashes them into a range our
    fixed learning rate cannot escape (GCN macro-F1 0.16 vs 0.92 raw), so
    features are used as-is here."""
    ds = Amazon(root=root, name=name)
    data = ds[0]
    data.train_mask, data.val_mask, data.test_mask = stratified_masks(data.y, seed)
    data.dataset_name = f"amazon_{name.lower()}"
    data.num_classes = ds.num_classes
    return data


def coauthor(name, root="data/coauthor", seed=0) -> Data:
    """Microsoft Academic co-authorship graphs (CS/Physics) — larger
    homophilic benchmarks with no official split, stratified like synthetic.
    Same raw-feature rationale as `amazon()` (row-normalization stalls
    training: GCN macro-F1 0.72 normalized vs 0.92 raw)."""
    ds = Coauthor(root=root, name=name)
    data = ds[0]
    data.train_mask, data.val_mask, data.test_mask = stratified_masks(data.y, seed)
    data.dataset_name = f"coauthor_{name.lower()}"
    data.num_classes = ds.num_classes
    return data


def elliptic(directory, seed=0, make_undirected=True, temporal_split=True) -> Data:
    directory = Path(directory)
    fpath = directory / "elliptic_txs_features.csv"
    cpath = directory / "elliptic_txs_classes.csv"
    epath = directory / "elliptic_txs_edgelist.csv"
    missing = [str(p) for p in (fpath, cpath, epath) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing Elliptic files:\n" + "\n".join(missing))

    features = pd.read_csv(fpath, header=None)
    classes = pd.read_csv(cpath)
    edges = pd.read_csv(epath)

    ids = features.iloc[:, 0].astype(str).tolist()
    id_to_idx = {v: i for i, v in enumerate(ids)}
    timestep = features.iloc[:, 1].to_numpy(dtype=int)
    x_np = features.iloc[:, 1:].to_numpy(dtype=np.float32)
    x_np = (x_np - x_np.mean(0, keepdims=True)) / (x_np.std(0, keepdims=True) + 1e-8)

    y_np = np.full(len(ids), -1, dtype=np.int64)
    label_map = {"2": 0, "1": 1, "unknown": -1}
    for _, row in classes.iterrows():
        k = str(row["txId"])
        if k in id_to_idx:
            y_np[id_to_idx[k]] = label_map.get(str(row["class"]), -1)

    src, dst = [], []
    for s, d in zip(edges["txId1"].astype(str), edges["txId2"].astype(str)):
        if s in id_to_idx and d in id_to_idx:
            src.append(id_to_idx[s]); dst.append(id_to_idx[d])
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    if make_undirected:
        edge_index = to_undirected(edge_index)
    edge_index = coalesce(edge_index, num_nodes=len(ids))

    y = torch.tensor(y_np, dtype=torch.long)
    train = torch.zeros(len(ids), dtype=torch.bool)
    val = torch.zeros(len(ids), dtype=torch.bool)
    test = torch.zeros(len(ids), dtype=torch.bool)

    if temporal_split:
        train |= torch.tensor((timestep <= 34) & (y_np >= 0))
        val |= torch.tensor((timestep >= 35) & (timestep <= 41) & (y_np >= 0))
        test |= torch.tensor((timestep >= 42) & (y_np >= 0))
    else:
        train, val, test = stratified_masks(y, seed, ignore_label=-1)

    data = Data(x=torch.tensor(x_np), y=y, edge_index=edge_index, train_mask=train, val_mask=val, test_mask=test)
    data.dataset_name = "elliptic"
    data.num_classes = 2
    data.timestep = torch.tensor(timestep)
    return data


def load_dataset(name: str, cfg: dict, seed: int) -> Data:
    name = name.lower()
    if name == "synthetic":
        c = cfg["synthetic"]
        data = synthetic_fraud(seed, c["num_legit"], c["num_fraud"], c["num_features"])
    elif name in {"cora", "citeseer", "pubmed"}:
        c = cfg["planetoid"]
        canonical = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[name]
        data = planetoid(canonical, c["root"], seed, c["use_public_split"])
    elif name in {"texas", "wisconsin", "cornell"}:
        c = cfg.get("webkb", {"root": "data/webkb"})
        canonical = {"texas": "Texas", "wisconsin": "Wisconsin", "cornell": "Cornell"}[name]
        data = webkb(canonical, c.get("root", "data/webkb"), seed)
    elif name in {"amazon_photo", "amazon_computers"}:
        c = cfg.get("amazon", {"root": "data/amazon"})
        canonical = {"amazon_photo": "Photo", "amazon_computers": "Computers"}[name]
        data = amazon(canonical, c.get("root", "data/amazon"), seed)
    elif name in {"coauthor_cs", "coauthor_physics"}:
        c = cfg.get("coauthor", {"root": "data/coauthor"})
        canonical = {"coauthor_cs": "CS", "coauthor_physics": "Physics"}[name]
        data = coauthor(canonical, c.get("root", "data/coauthor"), seed)
    elif name == "elliptic":
        c = cfg["elliptic"]
        data = elliptic(c["directory"], seed, c["make_undirected"], c["temporal_split"])
    elif name == "ogbn_arxiv":
        c = cfg.get("ogb", {"root": "data/ogb"})
        data = ogbn_arxiv(c.get("root", "data/ogb"))
    else:
        raise ValueError(f"Unknown dataset: {name}")

    rewire_cfg = cfg.get("pheromone_rewire", {})

    # ogbn-arxiv's strict 2-hop pool is ~590M pairs (its average degree
    # squared, over 169k nodes) -- ~9.4GB just for the index tensor, and
    # >1 minute to compute every single run. Every rewiring-family model
    # needs this, but no non-rewiring model (gcn/graphsage/appnp_plain/
    # pherognn_appnp reweight-only/etc.) ever touches `edge_index_2hop`, so
    # skip it by default here and only pay the cost for datasets that fit
    # comfortably (every other one in this project); ogbn-arxiv rewiring
    # must opt in via `pheromone_rewire.use_sampled_candidates` to get the
    # randomly-sampled approximation instead.
    if name != "ogbn_arxiv":
        data.edge_index_2hop = two_hop_edge_index(data.edge_index, data.num_nodes)
    elif rewire_cfg.get("use_sampled_candidates", False):
        samples = rewire_cfg.get("candidate_samples_per_node", 20)
        data.edge_index_2hop = two_hop_edge_index_sampled(
            data.edge_index, data.num_nodes, samples_per_node=samples, seed=seed)

    if rewire_cfg.get("use_feature_candidates", False):
        feat_k = int(rewire_cfg.get("feature_candidate_k", 10))
        data.edge_index_feat_sim = feature_similarity_edge_index(
            data.x, data.edge_index, data.num_nodes, k=feat_k)
    max_hop = int(rewire_cfg.get("max_candidate_hop", 2))
    if max_hop > 2:
        extra = [n_hop_edge_index(data.edge_index, data.num_nodes, h)
                 for h in range(3, max_hop + 1)]
        data.edge_index_nhop = torch.cat(extra, dim=1) if extra else torch.zeros((2, 0), dtype=torch.long)

    return data
