from __future__ import annotations
from typing import Dict
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP, GATConv, GCNConv, MessagePassing, SAGEConv
from torch_geometric.utils import add_remaining_self_loops, scatter
from torch_geometric.utils import softmax as scatter_softmax


class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.c1 = GCNConv(in_dim, hidden, cached=False)
        self.c2 = GCNConv(hidden, out_dim, cached=False)
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        x = self.c1(x, edge_index).relu()
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index)


class GAT(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, heads=8):
        super().__init__()
        per_head = max(1, hidden // heads)
        self.c1 = GATConv(in_dim, per_head, heads=heads, dropout=dropout)
        self.c2 = GATConv(per_head * heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        x = F.elu(self.c1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index)


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hidden)
        self.c2 = SAGEConv(hidden, out_dim)
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        x = self.c1(x, edge_index).relu()
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index)


class PheroConv(MessagePassing):
    def __init__(self, in_dim, out_dim, tau_eps=1e-8):
        super().__init__(aggr="add", node_dim=0)
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.tau_eps = float(tau_eps)

    def forward(self, x, edge_index, tau):
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)

        edge_index_loop, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        added = edge_index_loop.size(1) - num_edges
        if added:
            loop_tau = torch.ones(added, device=tau.device, dtype=tau.dtype)
            tau_loop = torch.cat([tau, loop_tau], dim=0)
        else:
            tau_loop = tau

        src, dst = edge_index_loop

        incoming_sum = scatter(tau_loop, dst, dim=0, dim_size=num_nodes, reduce="sum")
        incoming_count = scatter(
            torch.ones_like(tau_loop), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        incoming_mean = (incoming_sum / incoming_count).clamp_min(self.tau_eps)
        relative_tau = tau_loop / incoming_mean[dst]

        degree = scatter(
            torch.ones_like(relative_tau), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        degree_inv_sqrt = degree.pow(-0.5)
        gcn_norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
        edge_weight = gcn_norm * relative_tau

        out = self.propagate(edge_index_loop, x=self.lin(x), edge_weight=edge_weight)
        return out + self.bias

    def message(self, x_j, edge_weight):
        return x_j * edge_weight.view(-1, 1)


class PheroGNN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5):
        super().__init__()
        self.c1 = PheroConv(in_dim, hidden)
        self.c2 = PheroConv(hidden, out_dim)
        self.dropout = float(dropout)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def forward(self, x, edge_index):
        x = self.c1(x, edge_index, self.tau).relu()
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index, self.tau)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


class PheroConvV2(MessagePassing):
    """Extends PheroConv with an optional learned ACO-style heuristic term and
    optional structure-aware DropEdge, combined with the persistent pheromone trail."""

    def __init__(self, in_dim, out_dim, use_heuristic=False, alpha=1.0, beta=1.0,
                 learn_beta=False, tau_eps=1e-8):
        super().__init__(aggr="add", node_dim=0)
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.tau_eps = float(tau_eps)
        self.use_heuristic = bool(use_heuristic)
        self.alpha = float(alpha)
        self.learn_beta = bool(learn_beta)
        if self.learn_beta:
            # Softplus-parameterized so the model can shrink the learned heuristic's
            # influence toward 0 (falling back to pure pheromone routing) when the
            # extra attention parameters would only overfit a label-scarce dataset.
            self.beta_raw = nn.Parameter(torch.tensor(float(beta)))
        else:
            self.beta = float(beta)
        if self.use_heuristic:
            self.att_src = nn.Linear(in_dim, 1, bias=False)
            self.att_dst = nn.Linear(in_dim, 1, bias=False)

    def effective_beta(self):
        return F.softplus(self.beta_raw) if self.learn_beta else self.beta

    def forward(self, x, edge_index, tau, dropedge_p=0.0):
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)

        edge_index_loop, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        added = edge_index_loop.size(1) - num_edges
        if added:
            loop_tau = torch.ones(added, device=tau.device, dtype=tau.dtype)
            tau_loop = torch.cat([tau, loop_tau], dim=0)
        else:
            tau_loop = tau

        if self.training and dropedge_p > 0:
            keep = torch.rand(edge_index_loop.size(1), device=x.device) >= dropedge_p
            keep[num_edges:] = True  # never drop self-loops
            edge_index_loop = edge_index_loop[:, keep]
            tau_loop = tau_loop[keep]

        src, dst = edge_index_loop
        h = self.lin(x)

        if self.use_heuristic:
            # Classic ACO transition rule p_ij ~ tau_ij^alpha * eta_ij^beta, with a
            # learned GAT-style heuristic eta guiding exploration jointly with the
            # persistent pheromone trail (inspired by graph-transformer-guided ACO).
            att_logit = self.att_src(x)[src].squeeze(-1) + self.att_dst(x)[dst].squeeze(-1)
            att_logit = F.leaky_relu(att_logit, 0.2)
            log_tau = torch.log(tau_loop.clamp_min(self.tau_eps))
            combined_logit = self.alpha * log_tau + self.effective_beta() * att_logit
            edge_weight = scatter_softmax(combined_logit, dst, num_nodes=num_nodes)
        else:
            incoming_sum = scatter(tau_loop, dst, dim=0, dim_size=num_nodes, reduce="sum")
            incoming_count = scatter(
                torch.ones_like(tau_loop), dst, dim=0, dim_size=num_nodes, reduce="sum"
            ).clamp_min(1.0)
            incoming_mean = (incoming_sum / incoming_count).clamp_min(self.tau_eps)
            relative_tau = tau_loop / incoming_mean[dst]

            degree = scatter(
                torch.ones_like(relative_tau), dst, dim=0, dim_size=num_nodes, reduce="sum"
            ).clamp_min(1.0)
            degree_inv_sqrt = degree.pow(-0.5)
            gcn_norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
            edge_weight = gcn_norm * relative_tau

        out = self.propagate(edge_index_loop, x=h, edge_weight=edge_weight)
        return out + self.bias

    def message(self, x_j, edge_weight):
        return x_j * edge_weight.view(-1, 1)


class PheroGNNv7(nn.Module):
    """PheroGNN extended with mechanisms inspired by recent GNN/ACO literature:
    - use_heuristic: learned per-edge heuristic combined with pheromone via the
      classical ACO transition rule tau^alpha * eta^beta (graph-transformer-guided
      ACO / DeepACO style neural guidance).
    - dual_pheromone: separate positive (attractive) and negative (repellent)
      pheromone trails, the effective edge weight being their ratio (negative
      pheromones / dual-colony ACO).
    - heterophily_weight: unsupervised structural signal that reinforces the
      negative trail on edges whose endpoints currently disagree in predicted
      class, independent of the train mask (graph-rewiring / heterophily-pruning
      literature), pushing the model to suppress likely-heterophilic edges.
    - use_gate: a per-node learned gate mixing the 1-hop and 2-hop
      representations (node-wise prioritized/personalized propagation).
    - use_dropedge: layer-dependent structure-aware DropEdge regularization.
    """

    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 use_heuristic=False, alpha=1.0, beta=1.0, learn_beta=False,
                 dual_pheromone=False, heterophily_weight=0.0,
                 use_gate=False, gate_hidden=16,
                 use_dropedge=False, dropedge_base_p=0.15, dropedge_layer_growth=0.5,
                 tau_eps=1e-8):
        super().__init__()
        self.c1 = PheroConvV2(in_dim, hidden, use_heuristic, alpha, beta, learn_beta, tau_eps)
        self.c2 = PheroConvV2(hidden, out_dim, use_heuristic, alpha, beta, learn_beta, tau_eps)
        self.dropout = float(dropout)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        self.tau_eps = float(tau_eps)

        self.dual_pheromone = bool(dual_pheromone)
        self.heterophily_weight = float(heterophily_weight)
        self.use_gate = bool(use_gate)
        self.use_dropedge = bool(use_dropedge)
        self.dropedge_base_p = float(dropedge_base_p)
        self.dropedge_layer_growth = float(dropedge_layer_growth)

        if self.dual_pheromone:
            self.register_buffer("tau_pos", torch.full((num_edges,), self.tau0))
            self.register_buffer("tau_neg", torch.full((num_edges,), self.tau_min))
        else:
            self.register_buffer("tau", torch.full((num_edges,), self.tau0))

        if self.use_gate:
            self.skip_proj = nn.Linear(hidden, out_dim)
            self.gate_mlp = nn.Sequential(
                nn.Linear(hidden + out_dim, gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, 1)
            )

    def effective_tau(self):
        if self.dual_pheromone:
            return (self.tau_pos / (self.tau_neg + self.tau_eps)).clamp(self.tau_min, self.tau_max)
        return self.tau

    def forward(self, x, edge_index):
        tau = self.effective_tau()
        p1 = self.dropedge_base_p if self.use_dropedge else 0.0
        p2 = self.dropedge_base_p * (1.0 + self.dropedge_layer_growth) if self.use_dropedge else 0.0

        h1 = self.c1(x, edge_index, tau, dropedge_p=p1).relu()
        h1_drop = F.dropout(h1, self.dropout, self.training)
        h2 = self.c2(h1_drop, edge_index, tau, dropedge_p=p2)

        if self.use_gate:
            gate = torch.sigmoid(self.gate_mlp(torch.cat([h1, h2], dim=-1)))
            out = gate * h2 + (1.0 - gate) * self.skip_proj(h1)
            return out
        return h2

    def _credit_edge_reward(self, reward_node, edge_index, like):
        src, dst = edge_index[0], edge_index[1]
        num_nodes = reward_node.size(0)
        current = reward_node
        total_edge_reward = torch.zeros_like(like)
        for hop in range(max(1, self.credit_hops)):
            # hop 0 credits the edge by its destination's own correctness;
            # hop>=1 switches to the SOURCE's accumulated reward so edges
            # sharing a destination are no longer forced identical -- without
            # this, every incoming edge to a node gets exactly the same credit
            # (reward depends only on dst), so the trail could never actually
            # discriminate between a node's different neighbors.
            lookup = dst if hop == 0 else src
            total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
            if hop + 1 < self.credit_hops:
                current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
        return total_edge_reward

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        probs = torch.softmax(logits, dim=-1)
        safe_y = y.clamp_min(0)
        true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
        reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.effective_tau().dtype)
        reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

        src, dst = edge_index[0], edge_index[1]
        pred = logits.argmax(dim=-1)
        disagree_edge = (pred[src] != pred[dst]).to(dtype=probs.dtype)

        if self.dual_pheromone:
            if self.evaporation_rate > 0:
                self.tau_pos.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)
                self.tau_neg.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau_min)

            if self.reinforcement_rate > 0:
                pos_reward_node = reward_node.clamp_min(0.0)
                neg_reward_node = (-reward_node).clamp_min(0.0)
                pos_edge_reward = self._credit_edge_reward(pos_reward_node, edge_index, self.tau_pos)
                neg_edge_reward = self._credit_edge_reward(neg_reward_node, edge_index, self.tau_neg)
                self.tau_pos.add_(self.reinforcement_rate * pos_edge_reward)
                self.tau_neg.add_(self.reinforcement_rate * neg_edge_reward)

            if self.heterophily_weight > 0:
                self.tau_neg.add_(self.heterophily_weight * disagree_edge)

            self.tau_pos.clamp_(self.tau_min, self.tau_max)
            self.tau_neg.clamp_(self.tau_min, self.tau_max)
        else:
            if self.evaporation_rate > 0:
                self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)
            if self.reinforcement_rate > 0:
                edge_reward = self._credit_edge_reward(reward_node, edge_index, self.tau)
                self.tau.add_(self.reinforcement_rate * edge_reward)
            self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        if self.dual_pheromone:
            tau_eff = self.effective_tau().detach()
            stats = {
                "tau_mean": tau_eff.mean().item(),
                "tau_std": tau_eff.std(unbiased=False).item(),
                "tau_min": tau_eff.min().item(),
                "tau_max": tau_eff.max().item(),
                "tau_pos_mean": self.tau_pos.mean().item(),
                "tau_neg_mean": self.tau_neg.mean().item(),
            }
            return stats
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


class PheroConvSAGE(MessagePassing):
    """GraphSAGE-style layer (separate self/neighbor transforms, mean
    aggregation) with neighbor messages weighted by relative pheromone,
    instead of PheroConv's GCN-style symmetric-normalized sum aggregation.
    Motivated by an empirical finding: on strongly heterophilic graphs
    (Texas/Wisconsin/Cornell) and on larger co-purchase/co-authorship graphs
    (Amazon Photo, Coauthor CS), plain GraphSAGE significantly outperforms
    every PheroGNN variant built on PheroConv's GCN-style backbone -- the
    persistent pheromone memory does not, by itself, fix the structural
    disadvantage of symmetric-normalized aggregation on those graphs."""

    def __init__(self, in_dim, out_dim, use_heuristic=False, beta=0.5, tau_eps=1e-8):
        super().__init__(aggr="mean", node_dim=0)
        self.lin_self = nn.Linear(in_dim, out_dim, bias=True)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.tau_eps = float(tau_eps)
        self.use_heuristic = bool(use_heuristic)
        self.beta = float(beta)
        if self.use_heuristic:
            self.att_src = nn.Linear(in_dim, 1, bias=False)
            self.att_dst = nn.Linear(in_dim, 1, bias=False)

    def forward(self, x, edge_index, tau):
        num_nodes = x.size(0)
        src, dst = edge_index

        # NOTE: normalizing against the PER-DESTINATION incoming mean is a
        # mathematical no-op here -- under the default credit_hops=1, every
        # edge sharing a destination is forced to an identical tau (see
        # update_pheromones' credit-assignment loop), so incoming_mean[dst]
        # equals that shared value exactly and relative_tau collapses to 1.0
        # for every edge, always, regardless of training (verified: a model
        # whose tau has genuinely diverged after an update still produces a
        # bit-identical forward pass). PheroConv avoids this because its
        # GCN-style aggregation adds a self-loop fixed at tau=1, which breaks
        # the cancellation; mean-aggregation here has no such anchor. Fix:
        # normalize against the GLOBAL mean of tau instead, which stays
        # non-degenerate as long as different nodes' tau values diverge from
        # each other (confirmed empirically after a single update).
        incoming_count = scatter(
            torch.ones_like(tau), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        relative_tau = tau / tau.mean().clamp_min(self.tau_eps)

        if self.use_heuristic:
            # ACO-style tau^1 * eta^beta combination (as in PheroConvV2's
            # use_heuristic path) but kept on SAGE's mean-aggregation scale
            # (normalized to mean ~1 per neighborhood) instead of a softmax,
            # so it still composes with separate self/neighbor transforms.
            att_logit = self.att_src(x)[src].squeeze(-1) + self.att_dst(x)[dst].squeeze(-1)
            eta = F.softplus(F.leaky_relu(att_logit, 0.2)) + self.tau_eps
            incoming_eta_sum = scatter(eta, dst, dim=0, dim_size=num_nodes, reduce="sum")
            incoming_eta_mean = (incoming_eta_sum / incoming_count).clamp_min(self.tau_eps)
            relative_eta = eta / incoming_eta_mean[dst]
            edge_weight = relative_tau * relative_eta.pow(self.beta)
        else:
            edge_weight = relative_tau

        neigh = self.propagate(edge_index, x=self.lin_neigh(x), edge_weight=edge_weight)
        return self.lin_self(x) + neigh

    def message(self, x_j, edge_weight):
        return x_j * edge_weight.view(-1, 1)


class PheroSAGE(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 use_heuristic=False, beta=0.5, use_pheromone=True):
        super().__init__()
        self.c1 = PheroConvSAGE(in_dim, hidden, use_heuristic, beta)
        self.c2 = PheroConvSAGE(hidden, out_dim, use_heuristic, beta)
        self.dropout = float(dropout)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        # When False, tau stays frozen at tau0 (=1.0) forever: the model
        # degenerates exactly to the plain literature architecture (SAGE),
        # giving a same-protocol, pheromone-free control for the ablation
        # "does persistent pheromone help this backbone, all else equal?"
        self.use_pheromone = bool(use_pheromone)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def forward(self, x, edge_index):
        x = self.c1(x, edge_index, self.tau).relu()
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index, self.tau)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


class PheroAPPNP(nn.Module):
    """Decouples feature transformation from propagation (Predict-then-Propagate
    / APPNP): a shallow 2-layer MLP produces an initial prediction, which is
    then diffused K hops through the persistent-pheromone-weighted graph with
    a teleport back to the initial prediction at every hop. This lets the
    model use a much larger receptive field than plain 2-layer PheroGNN
    without adding learnable graph layers (and therefore without the
    oversmoothing/overfitting risk of stacking more message-passing layers),
    while the pheromone trail governing that diffusion is still updated by
    the same evaporate/reinforce ant-colony dynamics as PheroGNN v6.
    """

    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 K=10, appnp_alpha=0.1, tau_eps=1e-8, use_pheromone=True):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)
        self.prop = APPNP(K=int(K), alpha=float(appnp_alpha), cached=False,
                           add_self_loops=True, normalize=True)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        # see PheroSAGE: False freezes tau at 1.0, degenerating to plain APPNP.
        self.use_pheromone = bool(use_pheromone)
        self.tau_eps = float(tau_eps)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def forward(self, x, edge_index):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, self.dropout, self.training)
        h = self.lin2(h)
        h = F.dropout(h, self.dropout, self.training)
        return self.prop(h, edge_index, edge_weight=self.tau)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


class PheroEnsemble(nn.Module):
    """Uniform probability-space ensemble over a small set of already-trained
    PheroGNN-family candidates. Ablation showed hard "pick one winner by
    validation" beats averaging on CiteSeer (because one candidate,
    PheroAPPNP, is uniquely strong there and dilution hurts) but averaging
    beats picking a single winner on Cora and PubMed (decorrelated errors
    across mechanisms). `train_select` resolves this by treating this
    ensemble as one more validation-scored candidate alongside each
    individual member, so the choice between "one winner" and "average of
    all" is itself made on the validation partition only."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x, edge_index):
        probs = torch.stack(
            [F.softmax(m(x, edge_index), dim=-1) for m in self.members], dim=0
        ).mean(dim=0)
        return torch.log(probs.clamp_min(1e-12))


class PheroSAGEAPPNP(nn.Module):
    """Hybrid of PheroAPPNP and PheroSAGE: a shallow 2-layer MLP produces an
    initial prediction, which is then diffused K hops with a teleport back to
    it at every hop (as in PheroAPPNP) -- but through a row-stochastic
    (mean-aggregation, GraphSAGE-style) pheromone-weighted propagation
    instead of PheroAPPNP's GCN-style symmetric-normalized one. The idea is
    to combine APPNP's larger receptive field (helps CiteSeer/PubMed) with
    mean-aggregation's robustness to heterophily (helps Texas/Wisconsin/
    Cornell, where PheroAPPNP's GCN-style propagation underperforms
    GraphSAGE).
    """

    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 K=10, appnp_alpha=0.1, tau_eps=1e-8):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)
        self.K = int(K)
        self.appnp_alpha = float(appnp_alpha)
        self.tau_eps = float(tau_eps)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def _mean_propagate(self, z, edge_index, tau):
        num_nodes = z.size(0)
        num_edges = edge_index.size(1)
        edge_index_loop, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        added = edge_index_loop.size(1) - num_edges
        if added:
            loop_tau = torch.ones(added, device=tau.device, dtype=tau.dtype)
            tau_loop = torch.cat([tau, loop_tau], dim=0)
        else:
            tau_loop = tau

        src, dst = edge_index_loop
        incoming_sum = scatter(tau_loop, dst, dim=0, dim_size=num_nodes, reduce="sum")
        incoming_count = scatter(
            torch.ones_like(tau_loop), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        incoming_mean = (incoming_sum / incoming_count).clamp_min(self.tau_eps)
        relative_tau = tau_loop / incoming_mean[dst]

        msg = z[src] * relative_tau.view(-1, 1)
        return scatter(msg, dst, dim=0, dim_size=num_nodes, reduce="mean")

    def forward(self, x, edge_index):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, self.dropout, self.training)
        h0 = self.lin2(h)
        h0 = F.dropout(h0, self.dropout, self.training)

        z = h0
        for _ in range(self.K):
            z = self._mean_propagate(z, edge_index, self.tau)
            z = (1.0 - self.appnp_alpha) * z + self.appnp_alpha * h0
        return z

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


class PheroGCNIIConv(MessagePassing):
    """One GCNII layer (Chen et al., ICML 2020): initial-residual connection
    to the first-layer representation plus an identity-mapping-biased linear
    transform, which together let GNNs go much deeper (8+ layers) without
    oversmoothing -- unlike plain stacked GCNConv/PheroConv layers. The
    propagation step uses the same pheromone-weighted GCN-style
    normalization as PheroConv."""

    def __init__(self, dim, alpha, beta, tau_eps=1e-8):
        super().__init__(aggr="add", node_dim=0)
        self.weight = nn.Linear(dim, dim, bias=False)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tau_eps = float(tau_eps)

    def forward(self, x, x0, edge_index, tau):
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)
        edge_index_loop, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        added = edge_index_loop.size(1) - num_edges
        if added:
            loop_tau = torch.ones(added, device=tau.device, dtype=tau.dtype)
            tau_loop = torch.cat([tau, loop_tau], dim=0)
        else:
            tau_loop = tau

        src, dst = edge_index_loop
        incoming_sum = scatter(tau_loop, dst, dim=0, dim_size=num_nodes, reduce="sum")
        incoming_count = scatter(
            torch.ones_like(tau_loop), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        incoming_mean = (incoming_sum / incoming_count).clamp_min(self.tau_eps)
        relative_tau = tau_loop / incoming_mean[dst]

        degree = scatter(
            torch.ones_like(relative_tau), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        degree_inv_sqrt = degree.pow(-0.5)
        gcn_norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
        edge_weight = gcn_norm * relative_tau

        propagated = self.propagate(edge_index_loop, x=x, edge_weight=edge_weight)
        h = (1.0 - self.alpha) * propagated + self.alpha * x0
        return (1.0 - self.beta) * h + self.beta * self.weight(h)

    def message(self, x_j, edge_weight):
        return x_j * edge_weight.view(-1, 1)


class PheroGCNII(nn.Module):
    """Deep PheroGNN using GCNII's initial-residual + identity-mapping trick
    to go to `num_layers` (default 16) layers without oversmoothing, with
    every layer's propagation weighted by the same persistent, evaporating/
    reinforcing pheromone trail as the rest of the PheroGNN family. Tests
    whether depth -- orthogonal to every mechanism tried so far, all of
    which kept PheroConv's original 2-layer depth -- is itself a lever the
    pheromone mechanism can exploit."""

    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 num_layers=16, gcnii_alpha=0.1, gcnii_lambda=0.5, tau_eps=1e-8,
                 use_pheromone=True):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)
        self.convs = nn.ModuleList([
            PheroGCNIIConv(hidden, gcnii_alpha, min(1.0, gcnii_lambda / (layer + 1)), tau_eps)
            for layer in range(int(num_layers))
        ])

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        # see PheroSAGE: False freezes tau at 1.0, degenerating to plain GCNII.
        self.use_pheromone = bool(use_pheromone)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x0 = F.relu(self.lin_in(x))
        x0 = F.dropout(x0, self.dropout, self.training)
        h = x0
        for conv in self.convs:
            h = conv(h, x0, edge_index, self.tau).relu()
            h = F.dropout(h, self.dropout, self.training)
        return self.lin_out(h)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


def _mean_aggregate(x, edge_index, tau, num_nodes, tau_eps=1e-8):
    """Shared mean-aggregation-with-relative-pheromone-weight helper (same
    normalization PheroConvSAGE uses), factored out so PheroH2 can apply it
    identically to the 1-hop and 2-hop channels."""
    if edge_index.size(1) == 0:
        return torch.zeros(num_nodes, x.size(-1), device=x.device, dtype=x.dtype)
    src, dst = edge_index
    # See PheroConvSAGE.forward: per-destination normalization is a no-op
    # under credit_hops=1 for a self-loop-free mean aggregator (verified
    # empirically for PheroH2 the same way). Normalize against the global
    # mean of tau instead, which stays non-degenerate across nodes.
    relative_tau = tau / tau.mean().clamp_min(tau_eps)
    msg = x[src] * relative_tau.view(-1, 1)
    return scatter(msg, dst, dim=0, dim_size=num_nodes, reduce="mean")


def _gcn_aggregate(x, edge_index, tau, num_nodes, tau_eps=1e-8):
    """GCN-style (symmetric-normalized sum) pheromone-weighted aggregation,
    with self-loops -- the same propagation operator PheroConv/PheroAPPNP
    use, factored out so PheroGPR can apply it repeatedly without a fresh
    linear transform at every hop."""
    num_edges = edge_index.size(1)
    edge_index_loop, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
    added = edge_index_loop.size(1) - num_edges
    if added:
        loop_tau = torch.ones(added, device=tau.device, dtype=tau.dtype)
        tau_loop = torch.cat([tau, loop_tau], dim=0)
    else:
        tau_loop = tau

    src, dst = edge_index_loop
    incoming_sum = scatter(tau_loop, dst, dim=0, dim_size=num_nodes, reduce="sum")
    incoming_count = scatter(
        torch.ones_like(tau_loop), dst, dim=0, dim_size=num_nodes, reduce="sum"
    ).clamp_min(1.0)
    incoming_mean = (incoming_sum / incoming_count).clamp_min(tau_eps)
    relative_tau = tau_loop / incoming_mean[dst]

    degree = scatter(
        torch.ones_like(relative_tau), dst, dim=0, dim_size=num_nodes, reduce="sum"
    ).clamp_min(1.0)
    degree_inv_sqrt = degree.pow(-0.5)
    gcn_norm_w = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
    edge_weight = gcn_norm_w * relative_tau

    msg = x[src] * edge_weight.view(-1, 1)
    return scatter(msg, dst, dim=0, dim_size=num_nodes, reduce="sum")


class FAGConv(MessagePassing):
    """One FAGCN layer (Bo et al., AAAI 2021, "Beyond Low-frequency
    Information in Graph Convolutional Networks"): a learned, *signed*
    edge coefficient alpha_ij = tanh(g^T [h_i || h_j]) lets the layer act as
    a high-pass filter (negative alpha) where that helps -- e.g. on
    heterophilic graphs -- without changing which edges exist. Self
    information is carried by a fixed-epsilon residual to the layer's own
    input rather than a self-loop. No pheromone: this is the literature
    baseline, trained under the exact same protocol as every other model
    here, so it is directly (not just by-citation) comparable."""

    def __init__(self, dim, eps=0.3):
        super().__init__(aggr="add", node_dim=0)
        self.att = nn.Linear(2 * dim, 1, bias=False)
        self.eps = float(eps)

    def forward(self, x, x0, edge_index):
        num_nodes = x.size(0)
        src, dst = edge_index
        degree = scatter(
            torch.ones(src.size(0), device=x.device, dtype=x.dtype), dst,
            dim=0, dim_size=num_nodes, reduce="sum",
        ).clamp_min(1.0)
        degree_inv_sqrt = degree.pow(-0.5)
        norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
        alpha = torch.tanh(self.att(torch.cat([x[src], x[dst]], dim=-1)).squeeze(-1))
        edge_weight = alpha * norm
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        return self.eps * x0 + out

    def message(self, x_j, edge_weight):
        return edge_weight.view(-1, 1) * x_j


class FAGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, num_layers=2, eps=0.3):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)
        self.convs = nn.ModuleList([FAGConv(hidden, eps) for _ in range(int(num_layers))])

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin_in(x))
        x = F.dropout(x, self.dropout, self.training)
        x0 = x
        for conv in self.convs:
            x = conv(x, x0, edge_index)
        return self.lin_out(x)


class PheroFAGConv(MessagePassing):
    """FAGConv's learned signed attention, multiplied by the relative
    persistent pheromone trail. FAGCN's alpha is recomputed fresh from
    features on every forward call (no memory across epochs); the pheromone
    factor is the thing that persists and evaporates/reinforces across
    training, so this tests whether *persistent memory* adds anything on
    top of an already-adaptive, sign-capable, per-epoch-recomputed edge
    coefficient -- the most direct possible test of the pheromone
    mechanism's marginal value, since FAGCN is already explicitly designed
    to handle heterophily (unlike the GCN/SAGE/APPNP/GPR backbones)."""

    def __init__(self, dim, eps=0.3, tau_eps=1e-8):
        super().__init__(aggr="add", node_dim=0)
        self.att = nn.Linear(2 * dim, 1, bias=False)
        self.eps = float(eps)
        self.tau_eps = float(tau_eps)

    def forward(self, x, x0, edge_index, tau):
        num_nodes = x.size(0)
        src, dst = edge_index
        degree = scatter(
            torch.ones_like(tau), dst, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp_min(1.0)
        degree_inv_sqrt = degree.pow(-0.5)
        norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
        alpha = torch.tanh(self.att(torch.cat([x[src], x[dst]], dim=-1)).squeeze(-1))

        # See PheroConvSAGE.forward: FAGConv has no self-loop to anchor
        # against, so per-destination normalization collapses to 1.0 exactly
        # under credit_hops=1 (verified empirically: pherognn_fagcn was
        # bit-identical to fagcn_plain on every seed). Global-mean
        # normalization keeps it non-degenerate.
        relative_tau = tau / tau.mean().clamp_min(self.tau_eps)

        edge_weight = alpha * norm * relative_tau
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        return self.eps * x0 + out

    def message(self, x_j, edge_weight):
        return edge_weight.view(-1, 1) * x_j


class PheroFAGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 num_layers=2, fagcn_eps=0.3, tau_eps=1e-8, use_pheromone=True):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)
        self.convs = nn.ModuleList([
            PheroFAGConv(hidden, fagcn_eps, tau_eps) for _ in range(int(num_layers))
        ])

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        self.use_pheromone = bool(use_pheromone)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin_in(x))
        x = F.dropout(x, self.dropout, self.training)
        x0 = x
        for conv in self.convs:
            x = conv(x, x0, edge_index, self.tau)
        return self.lin_out(x)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


class PheroGPR(nn.Module):
    """Generalized-PageRank GNN (Chien et al., ICLR 2021, "GPR-GNN"),
    adapted to propagate through the persistent-pheromone-weighted graph.
    Unlike PheroAPPNP (fixed positive teleport weight at every hop, which
    assumes homophily -- more hops always means "smooth more towards my
    neighbors"), GPR-GNN learns one *unconstrained, possibly negative*
    combination weight gamma_k per hop k=0..K and sums gamma_k * P^k H0.
    Signed gammas let the model represent difference-of-propagations
    (high-pass-filter-like) behavior, which the GPR-GNN paper shows helps
    on heterophilic graphs *without* changing the propagation operator
    itself -- a different, more flexible lever than anything tried so far
    in this project (which either fixed the combination weights, as in
    PheroAPPNP, or changed the aggregation operator, as in PheroSAGE)."""

    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5,
                 K=10, gpr_alpha=0.1, gamma_lr_mult=1.0, tau_eps=1e-8,
                 use_pheromone=True):
        super().__init__()
        self.gamma_lr_mult = float(gamma_lr_mult)
        # see PheroSAGE: False freezes tau at 1.0, degenerating to plain GPR-GNN.
        self.use_pheromone = bool(use_pheromone)
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)
        self.K = int(K)
        self.tau_eps = float(tau_eps)
        # Personalized-PageRank initialization (gamma_k = alpha*(1-alpha)^k,
        # last term (1-alpha)^K): matches APPNP's fixed point as the
        # starting guess, but every gamma remains a free, signed parameter.
        init_gammas = [gpr_alpha * (1 - gpr_alpha) ** k for k in range(self.K)]
        init_gammas.append((1 - gpr_alpha) ** self.K)
        self.gammas = nn.Parameter(torch.tensor(init_gammas, dtype=torch.float))

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)

        self.register_buffer("tau", torch.full((num_edges,), self.tau0))

    def effective_tau(self):
        return self.tau

    def param_groups(self, base_lr):
        gamma_ids = {id(self.gammas)}
        other = [p for p in self.parameters() if id(p) not in gamma_ids]
        return [
            {"params": other, "lr": base_lr},
            {"params": [self.gammas], "lr": base_lr * self.gamma_lr_mult},
        ]

    def forward(self, x, edge_index):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, self.dropout, self.training)
        h0 = self.lin2(h)
        h0 = F.dropout(h0, self.dropout, self.training)

        num_nodes = h0.size(0)
        current = h0
        z = self.gammas[0] * h0
        for k in range(1, self.K + 1):
            current = _gcn_aggregate(current, edge_index, self.tau, num_nodes, self.tau_eps)
            z = z + self.gammas[k] * current
        return z

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)

        if self.reinforcement_rate > 0:
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.clamp_min(0)
            true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau.dtype)
            reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

            src, dst = edge_index[0], edge_index[1]
            num_nodes = logits.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)

        self.tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
            "gpr_gamma_sum": self.gammas.detach().sum().item(),
        }


class PheroH2(nn.Module):
    """H2GCN-inspired (Zhu et al., NeurIPS 2020) architecture, adapted to
    carry two *separate* persistent, evaporating/reinforcing pheromone
    trails -- one for 1-hop edges, one for strict 2-hop edges (pairs
    reachable in exactly two steps that are not already 1-hop neighbors).
    The key difference from every other PheroGNN variant: the ego (self)
    representation is never mixed into the aggregated neighbor
    representations at all -- not even via a per-layer self-transform like
    PheroSAGE -- they are computed independently and only combined by
    concatenation right before the classifier. This directly targets
    "monophily": on heterophilic graphs, a node's 2-hop neighbors are often
    more likely to share its class than its 1-hop neighbors are, so giving
    the model an explicit, separate 2-hop channel -- rather than relying on
    a 1-hop-only aggregator, however it is weighted -- is a structurally
    different lever than anything else tried in this project (which all
    kept a single aggregated neighborhood, 1-hop for PheroConv/PheroSAGE or
    many-hop-diffused for PheroAPPNP).
    """

    def __init__(self, in_dim, hidden, out_dim, dropout, num_edges, num_edges_2hop,
                 edge_index_2hop,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5, tau_eps=1e-8, use_pheromone=True):
        super().__init__()
        self.lin_ego = nn.Linear(in_dim, hidden)
        self.lin_1hop = nn.Linear(in_dim, hidden)
        self.lin_2hop = nn.Linear(in_dim, hidden)
        self.classifier = nn.Linear(hidden * 3, out_dim)
        self.dropout = float(dropout)
        self.tau_eps = float(tau_eps)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        # see PheroSAGE: False freezes both trails at 1.0, degenerating to
        # plain H2GCN-lite (unweighted mean aggregation on each channel).
        self.use_pheromone = bool(use_pheromone)

        self.register_buffer("edge_index_2hop", edge_index_2hop)
        self.register_buffer("tau_1hop", torch.full((num_edges,), self.tau0))
        self.register_buffer("tau_2hop", torch.full((num_edges_2hop,), self.tau0))

    def effective_tau(self):
        return self.tau_1hop

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        ego = F.relu(self.lin_ego(x))
        h1 = F.relu(_mean_aggregate(self.lin_1hop(x), edge_index, self.tau_1hop, num_nodes, self.tau_eps))
        h2 = F.relu(_mean_aggregate(self.lin_2hop(x), self.edge_index_2hop, self.tau_2hop, num_nodes, self.tau_eps))
        combined = torch.cat([ego, h1, h2], dim=-1)
        combined = F.dropout(combined, self.dropout, self.training)
        return self.classifier(combined)

    def _update_one(self, tau, edge_index, reward_node, evap_target):
        if self.evaporation_rate > 0:
            tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * evap_target)
        if self.reinforcement_rate > 0 and edge_index.size(1) > 0:
            src, dst = edge_index[0], edge_index[1]
            num_nodes = reward_node.size(0)
            current = reward_node
            total_edge_reward = torch.zeros_like(tau)
            for hop in range(max(1, self.credit_hops)):
                # hop 0 credits the edge by its destination's own correctness;
                # hop>=1 switches to the SOURCE's accumulated reward so edges
                # sharing a destination are no longer forced identical -- without
                # this, every incoming edge to a node gets exactly the same credit
                # (reward depends only on dst), so the trail could never actually
                # discriminate between a node's different neighbors.
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            tau.add_(self.reinforcement_rate * total_edge_reward)
        tau.clamp_(self.tau_min, self.tau_max)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        probs = torch.softmax(logits, dim=-1)
        safe_y = y.clamp_min(0)
        true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
        reward_node = torch.zeros(logits.size(0), device=logits.device, dtype=self.tau_1hop.dtype)
        reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

        self._update_one(self.tau_1hop, edge_index, reward_node, self.tau0)
        self._update_one(self.tau_2hop, self.edge_index_2hop, reward_node, self.tau0)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau_1hop.detach()
        tau2 = self.tau_2hop.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
            "tau_2hop_mean": tau2.mean().item(),
        }


class _PheroRewireBase(nn.Module):
    """ACO-guided dynamic graph rewiring. Every other PheroGNN variant only
    re-weights edges that already exist in the input graph -- a capability
    a plain ensemble of fixed-structure literature architectures can partly
    emulate (confirmed this session: PheroGNN-Select's advantage over a
    pheromone-free validation-selected ensemble of the same backbones was
    only significant on 3/8 datasets). This mechanism instead maintains a
    second "scout" pheromone trail over a candidate pool of not-yet-active
    pairs (by default the strict 2-hop pool PheroH2 uses; optionally
    extended with deeper strict-n-hop pools or feature-similarity pairs --
    see `pherognn/data.py`) and reinforces it with a train-label-derived
    reliability signal propagated a few hops through the *active* graph
    (never touching val/test labels, only the model's own predictions plus
    the same train-only reward_node every other variant already uses). A
    candidate edge accumulates pheromone when it would connect two regions
    of the graph the model is already confident and class-consistent about.
    Periodically the strongest scouted candidates are PROMOTED into the
    active edge set and begin participating in real message passing -- the
    actual ACO phenomenon of ants converging on and physically reinforcing
    a shortcut path, not just re-weighting the one they started on. No
    literature backbone here (GCN/GAT/SAGE/APPNP/GCNII/GPR-GNN/FAGCN all
    only ever see the original edge_index) and no validation-only ensemble
    over them can synthesize a new edge, so a genuine gain here cannot be
    explained away the way part of the rest of the family's gains were.

    This base class holds everything that does not depend on the per-layer
    message-passing operator (the scout trail, promotion, bookkeeping).
    Subclasses set `self.c1`/`self.c2` to a PheroConv-compatible layer
    (signature `forward(x, edge_index, tau)`) -- see `PheroRewire`
    (PheroConv/GCN-style backbone) and `PheroRewireSAGE` (PheroConvSAGE/
    mean-aggregation backbone, for datasets where SAGE's architecture
    already dominates GCN-style aggregation on its own).
    """

    # train_one() checkpoints by deep-copying the whole module instead of
    # state_dict() for any model carrying this flag: active_edge_index/tau
    # change SIZE across epochs as candidates get promoted, so restoring the
    # best epoch via load_state_dict would fail on a shape mismatch between
    # that epoch's edge count and the final one's.
    dynamic_structure = True

    def __init__(self, dropout, edge_index, edge_index_2hop,
                 tau0=1.0, tau_min=0.05, tau_max=5.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 credit_hops=1, credit_decay=0.5, tau_eps=1e-8,
                 candidate_tau0=0.05, candidate_evaporation_rate=0.15,
                 candidate_reinforcement_rate=0.5, candidate_propagation_hops=2,
                 promote_every=25, promote_warmup=30, promote_cap_fraction=0.02,
                 promote_threshold_margin=0.3,
                 demote_cap_fraction=0.0, demote_threshold_margin=0.1,
                 reweight_active_edges=True, use_pheromone=True,
                 random_promotion=False, candidate_pool_on_cpu=False):
        super().__init__()
        # True: candidate_edge_index/tau_candidate stay plain CPU tensors
        # (never nn.Module buffers, so model.to(device) does not try to move
        # them to the GPU) instead of being moved onto the GPU like every
        # other dataset's modest candidate pool. Exists for ogbn-arxiv's
        # exact strict-2-hop pool (~590M pairs, ~9.4GB) which does not fit
        # in this project's 8GB GPU but fits comfortably in system RAM --
        # the scout-trail scoring in update_pheromones() runs on CPU in
        # this mode (only the num_nodes-sized reward field needs moving,
        # not the giant candidate pool), and only the small per-cycle
        # promoted slice ever crosses back onto the GPU's active graph.
        self.candidate_pool_on_cpu = bool(candidate_pool_on_cpu)
        # True: ablates the ACO *selection* mechanism itself, holding the
        # promotion schedule/cap and candidate pool identical -- every
        # `promote_every` epochs, promote a uniformly random sample of the
        # remaining candidate pool (same cap size as pheromone-guided
        # promotion would use) instead of the highest-tau_candidate ones.
        # Isolates "does adding ANY new 2-hop structure help" from "does
        # adding PHEROMONE-SELECTED 2-hop structure help" -- the control a
        # genuine ACO claim needs and that no other variant in this project
        # tests. Always paired with reweight_active_edges=False so the only
        # difference from the "pure" variant is which candidates get added.
        self.random_promotion = bool(random_promotion)
        self.dropout = float(dropout)
        self.tau_eps = float(tau_eps)
        # False: every active edge (original 1-hop or promoted alike) is
        # message-passed with uniform weight, regardless of what the
        # active trail's tau says -- isolating "does the graph structure
        # itself growing help" from "does reweighting edges by pheromone
        # help", since on mean-aggregation backbones (PheroConvSAGE) the
        # latter was found to be actively harmful (see README "Honest
        # audit" section 3) while structural growth alone was never
        # tested in isolation there.
        self.reweight_active_edges = bool(reweight_active_edges)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.credit_hops = int(credit_hops)
        self.credit_decay = float(credit_decay)
        # False: tau stays frozen at 1.0 and update_pheromones returns before
        # ever touching the candidate trail, so no promotion ever happens --
        # degenerates exactly to a plain, static-graph PheroConv network.
        self.use_pheromone = bool(use_pheromone)

        self.candidate_tau0 = float(candidate_tau0)
        self.candidate_evaporation_rate = float(candidate_evaporation_rate)
        self.candidate_reinforcement_rate = float(candidate_reinforcement_rate)
        self.candidate_propagation_hops = int(candidate_propagation_hops)
        self.promote_every = int(promote_every)
        self.promote_warmup = int(promote_warmup)
        self.promote_cap_fraction = float(promote_cap_fraction)
        self.promote_threshold = self.candidate_tau0 + float(promote_threshold_margin)
        # Pruning (demotion): the mirror image of promotion, and the one
        # thing never tried across every other mechanism in this project --
        # every GCN-backbone variant so far could only ever REWEIGHT or ADD
        # edges, never remove a harmful one. demote_cap_fraction=0.0 (the
        # default) disables this entirely, keeping PheroRewire's validated
        # Amazon Photo result byte-for-byte unchanged; a nonzero value
        # removes the weakest-tau active edges (original 1-hop or
        # previously-promoted alike) every promotion cycle, each below
        # `tau_min + demote_threshold_margin`, capped the same way
        # promotion is.
        self.demote_cap_fraction = float(demote_cap_fraction)
        self.demote_threshold = self.tau_min + float(demote_threshold_margin)

        self.register_buffer("active_edge_index", edge_index.clone())
        self.register_buffer("tau", torch.full((edge_index.size(1),), self.tau0))
        if self.candidate_pool_on_cpu:
            self.candidate_edge_index = edge_index_2hop.clone().cpu()
            self.tau_candidate = torch.full(
                (edge_index_2hop.size(1),), self.candidate_tau0, device="cpu")
        else:
            self.register_buffer("candidate_edge_index", edge_index_2hop.clone())
            self.register_buffer("tau_candidate", torch.full((edge_index_2hop.size(1),), self.candidate_tau0))
        self._epoch = 0
        self._num_promoted = 0
        self._num_demoted = 0

    def effective_tau(self):
        return self.tau

    def forward(self, x, edge_index):
        # `edge_index` (the dataset's static 1-hop graph) is accepted only
        # for interface compatibility with train_one; this model routes
        # through its OWN active_edge_index, which may since have grown
        # past it via promotion. `self.c1`/`self.c2` are set by the
        # subclass to a PheroConv-compatible layer.
        tau_for_message = self.tau if self.reweight_active_edges else torch.ones_like(self.tau)
        h = self.c1(x, self.active_edge_index, tau_for_message).relu()
        h = F.dropout(h, self.dropout, self.training)
        return self.c2(h, self.active_edge_index, tau_for_message)

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        self._epoch += 1
        num_nodes = logits.size(0)
        probs = torch.softmax(logits, dim=-1)
        safe_y = y.clamp_min(0)
        true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
        reward_node = torch.zeros(num_nodes, device=logits.device, dtype=self.tau.dtype)
        reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

        # 1) active trail: identical evaporate/reinforce rule to PheroConv.
        if self.evaporation_rate > 0:
            self.tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)
        if self.reinforcement_rate > 0:
            src, dst = self.active_edge_index[0], self.active_edge_index[1]
            current = reward_node
            total_edge_reward = torch.zeros_like(self.tau)
            for hop in range(max(1, self.credit_hops)):
                lookup = dst if hop == 0 else src
                total_edge_reward = total_edge_reward + (self.credit_decay ** hop) * current[lookup]
                if hop + 1 < self.credit_hops:
                    current = scatter(current[dst], src, dim=0, dim_size=num_nodes, reduce="mean")
            self.tau.add_(self.reinforcement_rate * total_edge_reward)
        self.tau.clamp_(self.tau_min, self.tau_max)

        if self.candidate_edge_index.size(1) == 0:
            return  # candidate pool fully promoted/exhausted

        # 2) scout trail: reinforced by a train-reliability field propagated
        # a few hops through the ACTIVE graph (never touches val/test
        # labels), scoring each candidate by whether it would connect two
        # regions the model is confident AND class-consistent about.
        # Skipped entirely under random_promotion: _promote() ignores
        # tau_candidate there, so this scoring would be unused compute.
        if not self.random_promotion:
            field = reward_node.clone()
            cur = reward_node
            active_src, active_dst = self.active_edge_index[0], self.active_edge_index[1]
            for hop in range(1, self.candidate_propagation_hops + 1):
                cur = scatter(cur[active_src], active_dst, dim=0, dim_size=num_nodes, reduce="mean")
                field = field + (self.credit_decay ** hop) * cur
            pred = logits.argmax(dim=-1)

            # The candidate pool itself may be CPU-resident and far too
            # large to ever move onto the GPU (see candidate_pool_on_cpu
            # above) -- only the num_nodes-sized field/pred ever cross
            # devices, never the candidate pool.
            if self.candidate_pool_on_cpu:
                field = field.detach().cpu()
                pred = pred.detach().cpu()

            csrc, cdst = self.candidate_edge_index[0], self.candidate_edge_index[1]
            agree = torch.where(
                pred[csrc] == pred[cdst],
                torch.ones_like(field[csrc]), -torch.ones_like(field[csrc]),
            )
            candidate_reward = field[csrc] * field[cdst] * agree

            if self.candidate_evaporation_rate > 0:
                self.tau_candidate.mul_(1.0 - self.candidate_evaporation_rate).add_(
                    self.candidate_evaporation_rate * self.candidate_tau0)
            if self.candidate_reinforcement_rate > 0:
                self.tau_candidate.add_(self.candidate_reinforcement_rate * candidate_reward)
            self.tau_candidate.clamp_(self.tau_min, self.tau_max)

        # 3) promotion: the scouts have converged -- make the strongest
        # shortcuts part of the real message-passing graph.
        if self._epoch >= self.promote_warmup and self._epoch % self.promote_every == 0:
            self._promote()
            if self.demote_cap_fraction > 0:
                self._demote()

    def _demote(self):
        # Mirror of _promote: remove the weakest-tau active edges (original
        # 1-hop or previously-promoted alike). A node never ends up fully
        # isolated even if every one of its real edges is demoted --
        # PheroConv/PheroConvSAGE each add their own self-loop/self-transform
        # independently of active_edge_index every forward call.
        weak = (self.tau < self.demote_threshold).nonzero(as_tuple=True)[0]
        if weak.numel() == 0:
            return
        cap = max(1, int(self.demote_cap_fraction * self.active_edge_index.size(1)))
        if weak.numel() > cap:
            bottom = self.tau[weak].topk(cap, largest=False).indices
            weak = weak[bottom]

        keep = torch.ones(self.active_edge_index.size(1), dtype=torch.bool, device=self.tau.device)
        keep[weak] = False
        self.active_edge_index = self.active_edge_index[:, keep]
        self.tau = self.tau[keep]
        self._num_demoted += int(weak.numel())

    def _promote(self):
        # Candidate pool/eligible-index bookkeeping always happens on
        # candidate_edge_index's own device (CPU when candidate_pool_on_cpu),
        # never self.tau's -- only the small promoted slice is moved onto
        # the GPU's active graph, right before concatenation below.
        pool_device = self.candidate_edge_index.device
        cap = max(1, int(self.promote_cap_fraction * self.active_edge_index.size(1)))
        if self.random_promotion:
            pool = self.candidate_edge_index.size(1)
            if pool == 0:
                return
            eligible = torch.randperm(pool, device=pool_device)[:cap]
        else:
            eligible = (self.tau_candidate > self.promote_threshold).nonzero(as_tuple=True)[0]
            if eligible.numel() == 0:
                return
            if eligible.numel() > cap:
                top = self.tau_candidate[eligible].topk(cap).indices
                eligible = eligible[top]

        # candidate_edge_index may be int32 (the exact-CPU-pool path) to
        # halve its RAM footprint; active_edge_index is always int64 (from
        # the dataset's own edge_index), so torch.cat below needs matching
        # dtypes -- cheap to cast here since only the small promoted slice
        # (not the whole pool) is ever touched.
        promoted_edges = self.candidate_edge_index[:, eligible].to(
            device=self.active_edge_index.device, dtype=self.active_edge_index.dtype)
        promoted_tau = torch.full(
            (eligible.numel(),), self.tau0, device=self.tau.device, dtype=self.tau.dtype)
        self.active_edge_index = torch.cat([self.active_edge_index, promoted_edges], dim=1)
        self.tau = torch.cat([self.tau, promoted_tau])
        self._num_promoted += int(eligible.numel())

        keep = torch.ones(self.candidate_edge_index.size(1), dtype=torch.bool, device=pool_device)
        keep[eligible] = False
        self.candidate_edge_index = self.candidate_edge_index[:, keep]
        self.tau_candidate = self.tau_candidate[keep]

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
            "num_promoted_edges": float(self._num_promoted),
            "num_demoted_edges": float(self._num_demoted),
            "num_active_edges": float(self.active_edge_index.size(1)),
        }


class PheroRewire(_PheroRewireBase):
    """Dynamic rewiring on PheroConv's GCN-style (symmetric-normalized,
    self-loop-anchored) backbone -- see `_PheroRewireBase`. Validated
    15-seed finding: significantly beats plain PheroGNN on Amazon Photo
    ($+0.0028$ Macro-F1, $p_{holm}=0.0137$), never significantly worse
    anywhere else."""

    def __init__(self, in_dim, hidden, out_dim, dropout, edge_index, edge_index_2hop,
                 **kwargs):
        super().__init__(dropout, edge_index, edge_index_2hop, **kwargs)
        self.c1 = PheroConv(in_dim, hidden)
        self.c2 = PheroConv(hidden, out_dim)


class PheroRewireSAGE(_PheroRewireBase):
    """Dynamic rewiring on PheroConvSAGE's mean-aggregation (separate
    self/neighbor transform) backbone instead of PheroConv's GCN-style one
    -- see `_PheroRewireBase`. Tests whether rewiring's one validated gain
    (Amazon Photo, on the GCN backbone) generalizes to the backbone that
    already dominates GCN-style aggregation on heterophilic and large
    graphs on its own (Texas/Wisconsin/Cornell/Amazon Photo/Coauthor CS),
    i.e. whether rewiring adds something on top of architecture choice
    rather than being specific to the one backbone it was first tried on."""

    def __init__(self, in_dim, hidden, out_dim, dropout, edge_index, edge_index_2hop,
                 **kwargs):
        super().__init__(dropout, edge_index, edge_index_2hop, **kwargs)
        self.c1 = PheroConvSAGE(in_dim, hidden)
        self.c2 = PheroConvSAGE(hidden, out_dim)


class PheroRewireAPPNP(_PheroRewireBase):
    """Dynamic rewiring applied to PheroAPPNP's decoupled
    feature-transform-then-K-hop-diffusion backbone instead of PheroConv's
    2-layer GCN-style one -- see `_PheroRewireBase`. Motivated by building
    on what already works rather than trying to rescue what does not:
    PheroAPPNP's reweighting-only mechanism is one of only two backbones
    (with PheroGPR) that showed a genuine, Holm-significant, non-harmful
    pheromone gain on its own (Coauthor CS), unlike PheroConv/PheroSAGE
    where rewiring's only win (Amazon Photo) sits on a backbone whose
    reweighting alone is neutral, and unlike the heterophilic graphs where
    three separate rewiring variants (plain, pruning, SAGE-backbone) all
    failed to close the gap to GraphSAGE. Overrides `forward` entirely
    (APPNP's architecture does not fit the two-PheroConv-layer pattern
    `_PheroRewireBase.forward` assumes)."""

    def __init__(self, in_dim, hidden, out_dim, dropout, edge_index, edge_index_2hop,
                 K=10, appnp_alpha=0.1, **kwargs):
        super().__init__(dropout, edge_index, edge_index_2hop, **kwargs)
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.prop = APPNP(K=int(K), alpha=float(appnp_alpha), cached=False,
                           add_self_loops=True, normalize=True)

    def forward(self, x, edge_index):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, self.dropout, self.training)
        h = self.lin2(h)
        h = F.dropout(h, self.dropout, self.training)
        # Bug fixed: this previously ignored `reweight_active_edges` and
        # always reweighted by self.tau regardless of the flag, unlike
        # _PheroRewireBase.forward and PheroRewireFAGCN.forward (both
        # correctly gate on it). Never affected any already-reported result
        # ("pherognn_rewire_appnp" always has the flag True by construction,
        # so self.tau was always the right value for it either way) -- only
        # affects the "_pure" variant, added and used for the first time in
        # the ogbn-arxiv experiments, whose "pure" reading must be redone.
        tau_for_message = self.tau if self.reweight_active_edges else torch.ones_like(self.tau)
        return self.prop(h, self.active_edge_index, edge_weight=tau_for_message)


class PheroRewireGPR(_PheroRewireBase):
    """Dynamic rewiring applied to PheroGPR's learned-signed-combination
    K-hop diffusion backbone instead of PheroConv's 2-layer GCN-style one
    -- see `_PheroRewireBase` and `PheroRewireAPPNP`. The same
    "build on what already works" logic: PheroGPR's reweighting-only
    mechanism is the other backbone (besides PheroAPPNP) that showed a
    genuine, non-harmful pheromone gain on its own (Amazon Photo), so
    testing whether structural rewiring compounds with it too, rather than
    retrying rewiring on a backbone already shown unsuited to it."""

    def __init__(self, in_dim, hidden, out_dim, dropout, edge_index, edge_index_2hop,
                 K=10, gpr_alpha=0.1, gamma_lr_mult=1.0, **kwargs):
        super().__init__(dropout, edge_index, edge_index_2hop, **kwargs)
        self.gamma_lr_mult = float(gamma_lr_mult)
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.K = int(K)
        init_gammas = [gpr_alpha * (1 - gpr_alpha) ** k for k in range(self.K)]
        init_gammas.append((1 - gpr_alpha) ** self.K)
        self.gammas = nn.Parameter(torch.tensor(init_gammas, dtype=torch.float))

    def param_groups(self, base_lr):
        gamma_ids = {id(self.gammas)}
        other = [p for p in self.parameters() if id(p) not in gamma_ids]
        return [
            {"params": other, "lr": base_lr},
            {"params": [self.gammas], "lr": base_lr * self.gamma_lr_mult},
        ]

    def forward(self, x, edge_index):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, self.dropout, self.training)
        h0 = self.lin2(h)
        h0 = F.dropout(h0, self.dropout, self.training)

        num_nodes = h0.size(0)
        # Same fix as PheroRewireAPPNP.forward just above: gate on
        # reweight_active_edges instead of always using self.tau. Latent
        # until now -- no "_pure" name variant for GPR has ever been wired
        # into build_model, so this never affected any reported result.
        tau_for_message = self.tau if self.reweight_active_edges else torch.ones_like(self.tau)
        current = h0
        z = self.gammas[0] * h0
        for k in range(1, self.K + 1):
            current = _gcn_aggregate(current, self.active_edge_index, tau_for_message, num_nodes, self.tau_eps)
            z = z + self.gammas[k] * current
        return z


class PheroRewireFAGCN(_PheroRewireBase):
    """Dynamic rewiring applied to FAGCN's signed-attention backbone --
    unlike PheroAPPNP (fixed positive teleport, homophily-biased by
    construction) and PheroGPR (learned but never-actually-negative
    gammas, see README), FAGCN is the *only* backbone in this family
    explicitly designed for heterophily: its per-edge coefficient
    alpha_ij = tanh(...) can take either sign, letting a layer act as a
    high-pass filter on edges that need it. Testing whether genuinely new
    structure (added via the scout trail) compounds with an
    already-heterophily-aware backbone, rather than a homophily-neutral
    one, is the most direct remaining attempt at closing more of the gap
    to GraphSAGE/real heterophily SOTA with a pheromone-containing
    mechanism. Overrides forward entirely since PheroFAGConv's layer
    signature carries the x0 residual that PheroConv/PheroConvSAGE don't."""

    def __init__(self, in_dim, hidden, out_dim, dropout, edge_index, edge_index_2hop,
                 num_layers=2, fagcn_eps=0.3, **kwargs):
        super().__init__(dropout, edge_index, edge_index_2hop, **kwargs)
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, out_dim)
        self.convs = nn.ModuleList([
            PheroFAGConv(hidden, fagcn_eps, self.tau_eps) for _ in range(int(num_layers))
        ])

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin_in(x))
        x = F.dropout(x, self.dropout, self.training)
        x0 = x
        tau_for_message = self.tau if self.reweight_active_edges else torch.ones_like(self.tau)
        for conv in self.convs:
            x = conv(x, x0, self.active_edge_index, tau_for_message)
        return self.lin_out(x)


class PheroACMConv(MessagePassing):
    """One ACM-GCN layer (Luan et al., NeurIPS 2022, "Revisiting
    Heterophily for Graph Neural Networks" -- the strongest, most
    consistent heterophily method found in the literature review behind
    this section, reporting +2 to +27.5 points over baseline GNNs on
    Texas/Wisconsin/Cornell). Combines three node representations per
    layer: a low-pass channel (GCN-style symmetric-normalized
    aggregation, the signal that helps under homophily), a high-pass
    channel ((I - normalized adjacency) applied to the features --
    amplifies disagreement with neighbors, the signal that helps under
    heterophily), and an identity channel (the node's own features
    alone, untouched by any neighbor). A per-node, per-channel gate
    (a small MLP) decides how much each channel counts for that
    specific node. Unlike every other Phero* variant in this project,
    which bolts pheromone onto a SINGLE fixed aggregation operator (and
    was repeatedly found to be neutral-to-harmful there, see README
    "Honest audit" section 3), this feeds the persistent, propagated,
    evaporating/reinforcing per-node reliability trail directly into the
    GATE as an extra input -- the pheromone's job is to remember, across
    the whole training trajectory, whether a node's history has favored
    trusting neighbors (low-pass), resisting them (high-pass), or
    neither (identity), rather than reweighting individual edges."""

    def __init__(self, in_dim, out_dim, tau_eps=1e-8):
        super().__init__(aggr="add", node_dim=0)
        self.lin_low = nn.Linear(in_dim, out_dim, bias=True)
        self.lin_high = nn.Linear(in_dim, out_dim, bias=True)
        self.lin_identity = nn.Linear(in_dim, out_dim, bias=True)
        # Each channel is LayerNorm'd before gating/combining: raw channel
        # scales (especially the high-pass difference, which starts as a
        # near-cancelling residual of two correlated terms) otherwise
        # differ enough to make the softmax gate's job degenerate --
        # confirmed empirically (channel stds ~1e-3, gate stuck uniform,
        # loss dropping while val/test macro-F1 stayed near chance).
        self.norm_low = nn.LayerNorm(out_dim)
        self.norm_high = nn.LayerNorm(out_dim)
        self.norm_identity = nn.LayerNorm(out_dim)
        self.gate = nn.Linear(out_dim * 3 + 1, 3)
        # Initialize the gate strongly favoring the low-pass channel (the
        # safe, homophily-matching default): with all three channels
        # LayerNorm'd to equal variance, an uninitialized gate's softmax
        # competition is free to collapse onto any one channel by chance
        # early in training and then self-reinforce (classic
        # mixture-of-experts mode collapse) -- confirmed empirically on
        # Cora, where the gate collapsed to 91% high-pass (exactly the
        # wrong channel for a strongly homophilic graph), giving perfect
        # train accuracy but near-chance test accuracy. A low-pass-biased
        # init breaks the race before it starts; training can still move
        # away from it wherever heterophily genuinely calls for it.
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([2.0, -1.0, -1.0]))
        # Even with that init, a learned (not just biased) collapse
        # re-emerged on CiteSeer (78.75% high-pass, train acc 1.0, test
        # macro-F1 stuck ~0.30): the gate's *weights* can still learn to
        # exploit the high-pass channel's extra memorization capacity
        # regardless of the bias nudge. A temperature > 1 softens the
        # softmax competition throughout training, directly damping how
        # confidently -- not just where from -- the gate can collapse.
        self.gate_temperature = 1.0
        self.tau_eps = float(tau_eps)

    def forward(self, x, edge_index, node_tau):
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)
        # Low-pass uses the standard GCN self-loop renormalization (A + I);
        # the high-pass channel deliberately does NOT add self-loops, so
        # "I - normalized adjacency" is computed against the real
        # neighborhood only, not diluted by an artificial self-connection.
        edge_index_loop, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        degree_loop = scatter(
            torch.ones(edge_index_loop.size(1), device=x.device, dtype=x.dtype), edge_index_loop[1],
            dim=0, dim_size=num_nodes, reduce="sum",
        ).clamp_min(1.0)
        d_inv_sqrt_loop = degree_loop.pow(-0.5)
        norm_loop = d_inv_sqrt_loop[edge_index_loop[0]] * d_inv_sqrt_loop[edge_index_loop[1]]

        src, dst = edge_index
        degree = scatter(
            torch.ones(num_edges, device=x.device, dtype=x.dtype), dst,
            dim=0, dim_size=num_nodes, reduce="sum",
        ).clamp_min(1.0)
        degree_inv_sqrt = degree.pow(-0.5)
        norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]

        h_low = self.lin_low(x)
        low = self.norm_low(self.propagate(edge_index_loop, x=h_low, edge_weight=norm_loop))

        h_high = self.lin_high(x)
        agg_high = self.propagate(edge_index, x=h_high, edge_weight=norm)
        high = self.norm_high(h_high - agg_high)

        identity = self.norm_identity(self.lin_identity(x))

        gate_in = torch.cat([low, high, identity, node_tau.unsqueeze(-1)], dim=-1)
        gates = torch.softmax(self.gate(gate_in) / self.gate_temperature, dim=-1)
        # Stashed for PheroACM.auxiliary_loss() to read an entropy penalty
        # from -- dataset-specific hand-tuned damping (degree-based
        # features, fixed temperature) each fixed one dataset's gate
        # collapse while reintroducing it on another; an explicit entropy
        # regularizer in the training loss is the principled,
        # dataset-agnostic fix (confirmed: see README for the per-fix
        # trade-offs this went through).
        self._last_gates = gates
        return gates[:, 0:1] * low + gates[:, 1:2] * high + gates[:, 2:3] * identity

    def message(self, x_j, edge_weight):
        return edge_weight.view(-1, 1) * x_j


class PheroACM(nn.Module):
    """Two-layer PheroACMConv network with a persistent, propagated,
    evaporating/reinforcing per-NODE reliability trail (not per-edge --
    this mechanism's pheromone informs a channel-mixing gate, which is
    inherently a per-node decision). `use_pheromone=False` freezes
    `node_tau` at `tau0` (=0.0, a neutral gate input) forever, degenerating
    exactly to plain ACM-GCN -- the same same-protocol ablation pattern
    used by every other Phero* variant."""

    def __init__(self, in_dim, hidden, out_dim, dropout, num_nodes,
                 tau0=0.0, tau_min=-2.0, tau_max=2.0,
                 evaporation_rate=0.08, reinforcement_rate=0.35,
                 propagation_hops=2, credit_decay=0.5, tau_eps=1e-8,
                 entropy_weight=0.05, use_pheromone=True):
        super().__init__()
        self.entropy_weight = float(entropy_weight)
        # A shared encoder projects the raw (often high-dimensional,
        # sparse bag-of-words) input features into `hidden` once, same as
        # every other Phero* variant; both PheroACMConv layers then
        # operate purely in that fixed hidden width. Branching all three
        # channels directly off the raw features (in_dim -> hidden, x3,
        # x2 layers) was tried first and badly overfit Cora's 140 labeled
        # train nodes (train loss -> 0, val/test macro-F1 stuck near
        # chance) -- this cuts the first layer's parameter count by
        # roughly in_dim/hidden (~22x on Cora).
        self.lin_in = nn.Linear(in_dim, hidden)
        self.c1 = PheroACMConv(hidden, hidden, tau_eps)
        self.c2 = PheroACMConv(hidden, out_dim, tau_eps)
        self.dropout = float(dropout)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.evaporation_rate = float(evaporation_rate)
        self.reinforcement_rate = float(reinforcement_rate)
        self.propagation_hops = int(propagation_hops)
        self.credit_decay = float(credit_decay)
        self.use_pheromone = bool(use_pheromone)

        self.register_buffer("node_tau", torch.full((num_nodes,), self.tau0))

    def effective_tau(self):
        return self.node_tau

    def forward(self, x, edge_index):
        # Dropout on the RAW input features (before lin_in), matching
        # every other Phero* variant (PheroGCNII, PheroFAGCN) -- missing
        # here originally. With high-dimensional sparse bag-of-words
        # inputs (CiteSeer: 3703 features, Cora: 1433) and only ~120-140
        # labeled train nodes, lin_in alone has enough capacity that the
        # gate can route around the graph-smoothing channels entirely via
        # the high-pass/identity paths and memorize through lin_in
        # directly (confirmed: failure severity tracked input
        # dimensionality almost exactly -- CiteSeer catastrophic, Cora
        # bad, PubMed [500 features] only mildly reduced, Amazon
        # Photo/Coauthor CS/Texas/Wisconsin/Cornell, all with far fewer
        # or denser features, unaffected).
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin_in(x))
        x = F.dropout(x, self.dropout, self.training)
        h = self.c1(x, edge_index, self.node_tau).relu()
        h = F.dropout(h, self.dropout, self.training)
        return self.c2(h, edge_index, self.node_tau)

    def auxiliary_loss(self):
        """Entropy regularizer on both layers' channel-mixing gates,
        read from the SAME forward pass that produced the logits this
        gets added alongside. Discourages the gate collapsing onto one
        channel (confirmed to otherwise happen, differently per dataset:
        91% high-pass on Cora, 79% high-pass on CiteSeer -- in both cases
        with perfect train accuracy and near-chance test accuracy, i.e.
        pure memorization through whichever channel won the race, not
        genuine use of the graph). Maximizing entropy is a strictly
        dataset-agnostic fix, unlike the hand-tuned bias/temperature/
        degree-feature attempts that each fixed one dataset while
        reintroducing collapse on another."""
        entropies = []
        for conv in (self.c1, self.c2):
            g = conv._last_gates.clamp_min(1e-8)
            entropies.append(-(g * g.log()).sum(dim=-1).mean())
        mean_entropy = torch.stack(entropies).mean()
        return -self.entropy_weight * mean_entropy

    @torch.no_grad()
    def update_pheromones(self, logits, y, train_mask, edge_index):
        if not self.use_pheromone:
            return
        num_nodes = logits.size(0)
        probs = torch.softmax(logits, dim=-1)
        safe_y = y.clamp_min(0)
        true_prob = probs.gather(1, safe_y.unsqueeze(1)).squeeze(1)
        reward_node = torch.zeros(num_nodes, device=logits.device, dtype=self.node_tau.dtype)
        reward_node[train_mask] = 2.0 * true_prob[train_mask] - 1.0

        # Propagate the train-only reward through the graph (same pattern
        # validated in PheroRewire's scout trail) so every node -- not
        # just train nodes -- gets a reliability signal to feed its gate.
        src, dst = edge_index[0], edge_index[1]
        field = reward_node.clone()
        cur = reward_node
        for hop in range(1, self.propagation_hops + 1):
            cur = scatter(cur[src], dst, dim=0, dim_size=num_nodes, reduce="mean")
            field = field + (self.credit_decay ** hop) * cur

        if self.evaporation_rate > 0:
            self.node_tau.mul_(1.0 - self.evaporation_rate).add_(self.evaporation_rate * self.tau0)
        if self.reinforcement_rate > 0:
            self.node_tau.add_(self.reinforcement_rate * field)
        self.node_tau.clamp_(self.tau_min, self.tau_max)

    def pheromone_statistics(self) -> Dict[str, float]:
        tau = self.node_tau.detach()
        return {
            "tau_mean": tau.mean().item(),
            "tau_std": tau.std(unbiased=False).item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
        }


PHEROGNN_V7_VARIANTS = {
    "pherognn_v7_heuristic": dict(use_heuristic=True),
    "pherognn_v7_dual": dict(dual_pheromone=True),
    "pherognn_v7_hetero": dict(dual_pheromone=True, heterophily_weight=0.02),
    "pherognn_v7_gate": dict(use_gate=True),
    "pherognn_v7_dropedge": dict(use_dropedge=True),
    "pherognn_v7_full": dict(
        use_heuristic=True, dual_pheromone=True, heterophily_weight=0.02, use_gate=True
    ),
    "pherognn_v7_heuristic_dropedge": dict(use_heuristic=True, use_dropedge=True),
    "pherognn_v7_heuristic_hetero": dict(
        use_heuristic=True, dual_pheromone=True, heterophily_weight=0.02
    ),
    "pherognn_v7_heuristic_dropedge_hetero": dict(
        use_heuristic=True, use_dropedge=True, dual_pheromone=True, heterophily_weight=0.02
    ),
    "pherognn_v7_heuristic_adaptive": dict(use_heuristic=True, learn_beta=True, beta=0.1),
}


def build_model(name, data, cfg):
    model_cfg = cfg["model"]
    pheromone_cfg = cfg.get("pheromone", {})
    common = (data.num_node_features, model_cfg["hidden_channels"], data.num_classes, model_cfg["dropout"])

    if name == "gcn":
        return GCN(*common)
    if name == "gat":
        return GAT(*common)
    if name == "graphsage":
        return GraphSAGE(*common)
    if name == "fagcn":
        return FAGCN(*common)

    if name == "pherognn":
        return PheroGNN(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=pheromone_cfg.get("tau0", 1.0),
            tau_min=pheromone_cfg.get("tau_min", 0.05),
            tau_max=pheromone_cfg.get("tau_max", 5.0),
            evaporation_rate=pheromone_cfg.get("evaporation_rate", 0.08),
            reinforcement_rate=pheromone_cfg.get("reinforcement_rate", 0.35),
            credit_hops=pheromone_cfg.get("credit_hops", 1),
            credit_decay=pheromone_cfg.get("credit_decay", 0.5),
        )

    if name in {"pherognn_sage", "pherognn_sage_heuristic", "sage_plain"}:
        return PheroSAGE(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=pheromone_cfg.get("tau0", 1.0),
            tau_min=pheromone_cfg.get("tau_min", 0.05),
            tau_max=pheromone_cfg.get("tau_max", 5.0),
            evaporation_rate=pheromone_cfg.get("evaporation_rate", 0.08),
            reinforcement_rate=pheromone_cfg.get("reinforcement_rate", 0.35),
            credit_hops=pheromone_cfg.get("credit_hops", 1),
            credit_decay=pheromone_cfg.get("credit_decay", 0.5),
            use_heuristic=(name == "pherognn_sage_heuristic"),
            beta=cfg.get("pheromone_v7", {}).get("beta", 0.5),
            use_pheromone=(name != "sage_plain"),
        )

    if name == "pherognn_sage_appnp":
        appnp_cfg = cfg.get("pheromone_appnp", {})
        return PheroSAGEAPPNP(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=appnp_cfg.get("tau0", pheromone_cfg.get("tau0", 1.0)),
            tau_min=appnp_cfg.get("tau_min", pheromone_cfg.get("tau_min", 0.05)),
            tau_max=appnp_cfg.get("tau_max", pheromone_cfg.get("tau_max", 5.0)),
            evaporation_rate=appnp_cfg.get("evaporation_rate", pheromone_cfg.get("evaporation_rate", 0.08)),
            reinforcement_rate=appnp_cfg.get("reinforcement_rate", pheromone_cfg.get("reinforcement_rate", 0.35)),
            credit_hops=appnp_cfg.get("credit_hops", pheromone_cfg.get("credit_hops", 1)),
            credit_decay=appnp_cfg.get("credit_decay", pheromone_cfg.get("credit_decay", 0.5)),
            K=appnp_cfg.get("K", 10),
            appnp_alpha=appnp_cfg.get("appnp_alpha", 0.1),
        )

    if name in {"pherognn_gcnii", "gcnii_plain"}:
        gcnii_cfg = cfg.get("pheromone_gcnii", {})
        return PheroGCNII(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=gcnii_cfg.get("tau0", pheromone_cfg.get("tau0", 1.0)),
            tau_min=gcnii_cfg.get("tau_min", pheromone_cfg.get("tau_min", 0.05)),
            tau_max=gcnii_cfg.get("tau_max", pheromone_cfg.get("tau_max", 5.0)),
            evaporation_rate=gcnii_cfg.get("evaporation_rate", pheromone_cfg.get("evaporation_rate", 0.08)),
            reinforcement_rate=gcnii_cfg.get("reinforcement_rate", pheromone_cfg.get("reinforcement_rate", 0.35)),
            credit_hops=gcnii_cfg.get("credit_hops", pheromone_cfg.get("credit_hops", 1)),
            credit_decay=gcnii_cfg.get("credit_decay", pheromone_cfg.get("credit_decay", 0.5)),
            num_layers=gcnii_cfg.get("num_layers", 16),
            gcnii_alpha=gcnii_cfg.get("gcnii_alpha", 0.1),
            gcnii_lambda=gcnii_cfg.get("gcnii_lambda", 0.5),
            use_pheromone=(name != "gcnii_plain"),
        )

    if name in {"pherognn_h2", "h2_plain"}:
        return PheroH2(
            *common,
            num_edges=data.edge_index.size(1),
            num_edges_2hop=data.edge_index_2hop.size(1),
            edge_index_2hop=data.edge_index_2hop,
            tau0=pheromone_cfg.get("tau0", 1.0),
            tau_min=pheromone_cfg.get("tau_min", 0.05),
            tau_max=pheromone_cfg.get("tau_max", 5.0),
            evaporation_rate=pheromone_cfg.get("evaporation_rate", 0.08),
            reinforcement_rate=pheromone_cfg.get("reinforcement_rate", 0.35),
            credit_hops=pheromone_cfg.get("credit_hops", 1),
            credit_decay=pheromone_cfg.get("credit_decay", 0.5),
            use_pheromone=(name != "h2_plain"),
        )

    if name in {"pherognn_fagcn", "fagcn_plain"}:
        return PheroFAGCN(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=pheromone_cfg.get("tau0", 1.0),
            tau_min=pheromone_cfg.get("tau_min", 0.05),
            tau_max=pheromone_cfg.get("tau_max", 5.0),
            evaporation_rate=pheromone_cfg.get("evaporation_rate", 0.08),
            reinforcement_rate=pheromone_cfg.get("reinforcement_rate", 0.35),
            credit_hops=pheromone_cfg.get("credit_hops", 1),
            credit_decay=pheromone_cfg.get("credit_decay", 0.5),
            use_pheromone=(name != "fagcn_plain"),
        )

    if name in {"pherognn_rewire", "pherognn_rewire_sage", "pherognn_rewire_sage_pure",
                "pherognn_rewire_prune", "pherognn_rewire_appnp", "pherognn_rewire_appnp_aggressive",
                "pherognn_rewire_appnp_pure", "pherognn_rewire_appnp_random", "pherognn_rewire_gpr",
                "pherognn_rewire_fagcn", "pherognn_rewire_fagcn_pure"}:
        # "_aggressive" reads a separate promotion-hyperparameter block (same
        # pheromone/tau0 etc. as the validated recipe, just a faster-growing
        # candidate pool) to directly test whether more aggressive rewiring
        # widens the already-significant CiteSeer/Amazon Photo/Coauthor
        # CS/PubMed margin, without touching the validated config's own block.
        rewire_cfg = cfg.get(
            "pheromone_rewire_aggressive" if name == "pherognn_rewire_appnp_aggressive" else "pheromone_rewire",
            {},
        )
        candidate_pool_on_cpu = bool(rewire_cfg.get("use_exact_candidates_cpu", False))
        if candidate_pool_on_cpu:
            # Exact strict 2-hop pool, computed on CPU and kept there --
            # for graphs where it is too large for this project's 8GB GPU
            # (ogbn-arxiv: ~590M pairs, ~9.4GB) but fits in system RAM.
            # Cached on `data` (a plain extra attribute, not a registered
            # PyG field) so every model built against the same already-
            # `.to(device)`-moved `data` object within one seed's run
            # reuses it instead of recomputing the ~78s scipy product.
            cache_attr = "_exact_2hop_cpu_cache"
            if not hasattr(data, cache_attr):
                from .data import two_hop_edge_index
                setattr(data, cache_attr, two_hop_edge_index(
                    data.edge_index.detach().cpu(), data.num_nodes, dtype=torch.int32))
            candidate_pool = getattr(data, cache_attr)
        else:
            candidate_pool = data.edge_index_2hop
            feat_sim = getattr(data, "edge_index_feat_sim", None)
            if feat_sim is not None and feat_sim.size(1) > 0:
                candidate_pool = torch.cat([candidate_pool, feat_sim], dim=1)
            nhop = getattr(data, "edge_index_nhop", None)
            if nhop is not None and nhop.size(1) > 0:
                candidate_pool = torch.cat([candidate_pool, nhop], dim=1)
        rewire_kwargs = dict(
            edge_index=data.edge_index,
            edge_index_2hop=candidate_pool,
            candidate_pool_on_cpu=candidate_pool_on_cpu,
            tau0=pheromone_cfg.get("tau0", 1.0),
            tau_min=pheromone_cfg.get("tau_min", 0.05),
            tau_max=pheromone_cfg.get("tau_max", 5.0),
            evaporation_rate=pheromone_cfg.get("evaporation_rate", 0.08),
            reinforcement_rate=pheromone_cfg.get("reinforcement_rate", 0.35),
            credit_hops=pheromone_cfg.get("credit_hops", 1),
            credit_decay=pheromone_cfg.get("credit_decay", 0.5),
            candidate_tau0=rewire_cfg.get("candidate_tau0", 0.05),
            candidate_evaporation_rate=rewire_cfg.get("candidate_evaporation_rate", 0.15),
            candidate_reinforcement_rate=rewire_cfg.get("candidate_reinforcement_rate", 0.5),
            candidate_propagation_hops=rewire_cfg.get("candidate_propagation_hops", 2),
            promote_every=rewire_cfg.get("promote_every", 25),
            promote_warmup=rewire_cfg.get("promote_warmup", 30),
            promote_cap_fraction=rewire_cfg.get("promote_cap_fraction", 0.02),
            promote_threshold_margin=rewire_cfg.get("promote_threshold_margin", 0.3),
            # "pherognn_rewire"/"pherognn_rewire_sage" ignore any
            # demote_cap_fraction in cfg entirely (hardcoded 0.0) so they
            # stay byte-identical to the already-validated promote-only
            # mechanism regardless of what an experiment's YAML sets for
            # "pherognn_rewire_prune" sharing the same pheromone_rewire block.
            demote_cap_fraction=(
                rewire_cfg.get("demote_cap_fraction", 0.02) if name == "pherognn_rewire_prune"
                else 0.0
            ),
            demote_threshold_margin=rewire_cfg.get("demote_threshold_margin", 0.1),
            reweight_active_edges=(name not in {
                "pherognn_rewire_sage_pure", "pherognn_rewire_fagcn_pure", "pherognn_rewire_appnp_pure",
                "pherognn_rewire_appnp_random",
            }),
            random_promotion=(name == "pherognn_rewire_appnp_random"),
        )
        if name in {"pherognn_rewire_sage", "pherognn_rewire_sage_pure"}:
            return PheroRewireSAGE(*common, **rewire_kwargs)
        if name in {"pherognn_rewire_appnp", "pherognn_rewire_appnp_aggressive", "pherognn_rewire_appnp_pure",
                    "pherognn_rewire_appnp_random"}:
            return PheroRewireAPPNP(
                *common, K=rewire_cfg.get("K", 10),
                appnp_alpha=rewire_cfg.get("appnp_alpha", 0.1), **rewire_kwargs)
        if name == "pherognn_rewire_gpr":
            return PheroRewireGPR(
                *common, K=rewire_cfg.get("K", 10),
                gpr_alpha=rewire_cfg.get("gpr_alpha", 0.1),
                gamma_lr_mult=rewire_cfg.get("gamma_lr_mult", 1.0), **rewire_kwargs)
        if name in {"pherognn_rewire_fagcn", "pherognn_rewire_fagcn_pure"}:
            return PheroRewireFAGCN(
                *common, num_layers=rewire_cfg.get("num_layers", 2),
                fagcn_eps=rewire_cfg.get("fagcn_eps", 0.3), **rewire_kwargs)
        return PheroRewire(*common, **rewire_kwargs)

    if name in {"pherognn_gpr", "pherognn_gpr_fastgamma", "gpr_plain"}:
        gpr_cfg = cfg.get("pheromone_gpr", {})
        return PheroGPR(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=gpr_cfg.get("tau0", pheromone_cfg.get("tau0", 1.0)),
            tau_min=gpr_cfg.get("tau_min", pheromone_cfg.get("tau_min", 0.05)),
            tau_max=gpr_cfg.get("tau_max", pheromone_cfg.get("tau_max", 5.0)),
            evaporation_rate=gpr_cfg.get("evaporation_rate", pheromone_cfg.get("evaporation_rate", 0.08)),
            reinforcement_rate=gpr_cfg.get("reinforcement_rate", pheromone_cfg.get("reinforcement_rate", 0.35)),
            credit_hops=gpr_cfg.get("credit_hops", pheromone_cfg.get("credit_hops", 1)),
            credit_decay=gpr_cfg.get("credit_decay", pheromone_cfg.get("credit_decay", 0.5)),
            K=gpr_cfg.get("K", 10),
            gpr_alpha=gpr_cfg.get("gpr_alpha", 0.1),
            gamma_lr_mult=(10.0 if name == "pherognn_gpr_fastgamma" else 1.0),
            use_pheromone=(name != "gpr_plain"),
        )

    if name in {"pherognn_acm", "acm_plain"}:
        acm_cfg = cfg.get("pheromone_acm", {})
        return PheroACM(
            *common,
            num_nodes=data.num_nodes,
            tau0=acm_cfg.get("tau0", 0.0),
            tau_min=acm_cfg.get("tau_min", -2.0),
            tau_max=acm_cfg.get("tau_max", 2.0),
            evaporation_rate=acm_cfg.get("evaporation_rate", 0.08),
            reinforcement_rate=acm_cfg.get("reinforcement_rate", 0.35),
            propagation_hops=acm_cfg.get("propagation_hops", 2),
            credit_decay=acm_cfg.get("credit_decay", 0.5),
            entropy_weight=acm_cfg.get("entropy_weight", 0.05),
            use_pheromone=(name != "acm_plain"),
        )

    if name in PHEROGNN_V7_VARIANTS:
        v7_cfg = cfg.get("pheromone_v7", {})
        kwargs = dict(
            tau0=v7_cfg.get("tau0", pheromone_cfg.get("tau0", 1.0)),
            tau_min=v7_cfg.get("tau_min", pheromone_cfg.get("tau_min", 0.05)),
            tau_max=v7_cfg.get("tau_max", pheromone_cfg.get("tau_max", 5.0)),
            evaporation_rate=v7_cfg.get("evaporation_rate", pheromone_cfg.get("evaporation_rate", 0.08)),
            reinforcement_rate=v7_cfg.get("reinforcement_rate", pheromone_cfg.get("reinforcement_rate", 0.35)),
            credit_hops=v7_cfg.get("credit_hops", pheromone_cfg.get("credit_hops", 1)),
            credit_decay=v7_cfg.get("credit_decay", pheromone_cfg.get("credit_decay", 0.5)),
            alpha=v7_cfg.get("alpha", 1.0),
            beta=v7_cfg.get("beta", 1.0),
            gate_hidden=v7_cfg.get("gate_hidden", 16),
            dropedge_base_p=v7_cfg.get("dropedge_base_p", 0.15),
            dropedge_layer_growth=v7_cfg.get("dropedge_layer_growth", 0.5),
        )
        kwargs.update(PHEROGNN_V7_VARIANTS[name])
        return PheroGNNv7(*common, num_edges=data.edge_index.size(1), **kwargs)

    if name.startswith("pherognn_appnp") or name == "appnp_plain":
        appnp_cfg = cfg.get("pheromone_appnp", {})
        K = appnp_cfg.get("K", 10)
        appnp_alpha = appnp_cfg.get("appnp_alpha", 0.1)
        # allows dataset-dependent K to be exposed as separate named
        # candidates (e.g. "pherognn_appnp_k20") for PheroGNN-Select to
        # choose between via validation, without a config file per variant.
        if name.startswith("pherognn_appnp_"):
            suffix = name[len("pherognn_appnp_"):]
            if suffix.startswith("k"):
                K = int(suffix[1:])
        return PheroAPPNP(
            *common,
            num_edges=data.edge_index.size(1),
            tau0=appnp_cfg.get("tau0", pheromone_cfg.get("tau0", 1.0)),
            tau_min=appnp_cfg.get("tau_min", pheromone_cfg.get("tau_min", 0.05)),
            tau_max=appnp_cfg.get("tau_max", pheromone_cfg.get("tau_max", 5.0)),
            evaporation_rate=appnp_cfg.get("evaporation_rate", pheromone_cfg.get("evaporation_rate", 0.08)),
            reinforcement_rate=appnp_cfg.get("reinforcement_rate", pheromone_cfg.get("reinforcement_rate", 0.35)),
            credit_hops=appnp_cfg.get("credit_hops", pheromone_cfg.get("credit_hops", 1)),
            credit_decay=appnp_cfg.get("credit_decay", pheromone_cfg.get("credit_decay", 0.5)),
            use_pheromone=(name != "appnp_plain"),
            K=K,
            appnp_alpha=appnp_alpha,
        )

    raise ValueError(f"Unknown model: {name}")
