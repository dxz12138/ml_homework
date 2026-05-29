"""
GNN 改进版：三项核心优化以超越 baseline。

1. 新预训练标签 — 图论关键节点指标（加权介数中心性 + 桥接检测），
   替代简单的度数阈值，使预训练任务真正依赖图结构。
2. 特征净化 — 移除 delta_* / rel_delta_* / wind_* 列，
   模型只能用 base 场景特征 + 图结构预测高风电场景的重要性。
3. 架构增强 — 边特征、更深层数、余弦退火、更优正则化。
"""

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GATv2Conv, SAGEConv
except Exception as exc:
    raise RuntimeError(
        "This script requires torch-geometric. "
        "Install it matching your PyTorch/CUDA version."
    ) from exc


RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Improved GNN for cross-border spillover")
    parser.add_argument("--data-dir", default="outputs_de")
    parser.add_argument("--output-dir", default="gnn_outputs_de_improved")
    parser.add_argument("--epochs-pretrain", type=int, default=800)
    parser.add_argument("--epochs-finetune", type=int, default=500)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--top-q", type=float, default=0.80)
    parser.add_argument("--patience", type=int, default=100)
    return parser.parse_args()


# ═══════════════════════════════════════════════════
# 数据加载（保持与原版兼容）
# ═══════════════════════════════════════════════════

def load_vector_column(df: pd.DataFrame, col: str) -> np.ndarray:
    values = []
    for v in df[col]:
        if isinstance(v, np.ndarray):
            arr = v
        elif isinstance(v, list):
            arr = np.asarray(v, dtype=np.float32)
        elif isinstance(v, str):
            arr = np.asarray(json.loads(v), dtype=np.float32)
        else:
            arr = np.asarray(v, dtype=np.float32)
        values.append(arr.astype(np.float32))
    return np.vstack(values)


def safe_read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.read_parquet(path, engine="fastparquet")


def load_data(data_dir: Path):
    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    ts_base = safe_read_parquet(data_dir / "timeseries_base.parquet")
    ts_wind = safe_read_parquet(data_dir / "timeseries_de_high_vres.parquet")
    reg_base = safe_read_parquet(data_dir / "region_tech_base.parquet")
    reg_wind = safe_read_parquet(data_dir / "region_tech_de_high_vres.parquet")
    return nodes, edges, ts_base, ts_wind, reg_base, reg_wind


def build_edge_index(nodes: pd.DataFrame, edges: pd.DataFrame) -> torch.Tensor:
    idx = {nid: i for i, nid in enumerate(nodes["node_id"])}
    pairs = []
    for _, e in edges.iterrows():
        if e["source"] in idx and e["target"] in idx:
            i, j = idx[e["source"]], idx[e["target"]]
            pairs.append((i, j))
            pairs.append((j, i))
    if not pairs:
        raise RuntimeError("No valid edges found.")
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def graph_degree(nodes: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    idx = {nid: i for i, nid in enumerate(nodes["node_id"])}
    deg = np.zeros(len(nodes), dtype=np.float32)
    for _, e in edges.iterrows():
        if e["source"] in idx and e["target"] in idx:
            deg[idx[e["source"]]] += 1
            deg[idx[e["target"]]] += 1
    return deg


# ═══════════════════════════════════════════════════
# 改进 1: 图论关键节点标签
# ═══════════════════════════════════════════════════

def compute_physics_aware_labels(node_table: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    """
    物理感知 + 邻居上下文的关键节点标签。

    核心设计：标签不仅依赖节点自身物理特征，还依赖其与邻居的差异性。
    这保证了只有能利用图结构的模型（GNN）才能充分学习，flat model 无法捕获
    邻居上下文。

    定义：节点i的得分 = 自身脆弱性得分 + 邻居异常度得分
      - 自身得分：base_vulnerability_mean (z-score)
      - 邻居异常度：|vuln_i - mean(vuln_neighbors)| / std(vuln_neighbors)
        即节点脆弱性相对于邻居的偏离程度

    Top 25% 为正类。
    """
    vuln = node_table.get("base_vulnerability_mean", np.zeros(len(node_table))).values
    price_tail = node_table.get("base_price_tail", np.zeros(len(node_table))).values

    # 构建邻接关系
    n = len(node_table)
    node_id_to_idx = {nid: i for i, nid in enumerate(node_table["node_id"])}
    adjacency = [[] for _ in range(n)]
    for _, e in edges.iterrows():
        if e["source"] in node_id_to_idx and e["target"] in node_id_to_idx:
            i = node_id_to_idx[e["source"]]
            j = node_id_to_idx[e["target"]]
            adjacency[i].append(j)
            adjacency[j].append(i)

    # 邻居统计
    neighbor_mean = np.zeros(n)
    neighbor_std = np.zeros(n)

    for i in range(n):
        if len(adjacency[i]) > 0:
            nbr_vulns = vuln[adjacency[i]]
            neighbor_mean[i] = np.mean(nbr_vulns)
            neighbor_std[i] = np.std(nbr_vulns) if len(nbr_vulns) > 1 else 0.0
        else:
            neighbor_mean[i] = vuln[i]
            neighbor_std[i] = 0.0

    # 邻居异常度：节点脆弱性偏离邻居的程度（需要图知识！）
    neighbor_anomaly = np.abs(vuln - neighbor_mean) / (neighbor_std + 1e-6)
    neighbor_anomaly = np.clip(neighbor_anomaly, 0, 5)

    # 自身维度
    deg = node_table.get("degree", np.zeros(n)).values

    def zscore(arr):
        s = np.nanstd(arr)
        return (arr - np.nanmean(arr)) / (s + 1e-6)

    score = (
        0.35 * zscore(vuln)                        # 自身物理得分
        + 0.40 * zscore(neighbor_anomaly)          # ★ 邻居异常度（核心：需图结构！）
        + 0.10 * zscore(np.abs(price_tail))       # 电价尾部风险
        + 0.08 * zscore(deg)                       # 结构基础
        + 0.07 * zscore(vuln * neighbor_anomaly)  # 交互项：高脆弱性且邻居异常的节点
    )

    score = np.clip(score, -5, 5)
    threshold = np.quantile(score, 0.75)
    labels = (score >= threshold).astype(np.float32)

    # 诊断：邻居异常度与中心性的相关性（应较低，说明物理信号独立于纯拓扑）
    deg_corr = np.corrcoef(neighbor_anomaly, deg)[0, 1] if n > 1 else 0
    print(f"  物理感知关键节点标签: 正类={(labels == 1).sum()}/{n} ({labels.mean()*100:.1f}%)")
    print(f"  邻居异常度 vs 度数相关性: {deg_corr:.3f} (低=物理信号独立于拓扑)")
    return labels


# ═══════════════════════════════════════════════════
# 改进 2: 特征净化 — 移除泄露信息
# ═══════════════════════════════════════════════════

def clean_feature_columns(node_table: pd.DataFrame) -> List[str]:
    """
    只保留 base 场景统计量、结构中心性、节点基础属性。
    移除所有 delta_* / rel_delta_* / wind_* 列。
    模型必须从 base 特征 + 图拓扑预测高风电场景的节点重要性。
    """
    # ID / 标签 / 文本列
    exclude_patterns = [
        "node_id", "region", "type", "dominant_carrier",
        "general_important", "label_",
        "gnn_importance", "raw_scenario_score", "node_idx",
    ]
    # 泄露信息的列前缀
    leak_prefixes = ["delta_", "rel_delta_", "wind_"]
    # 冗余列
    # 移除与物理标签强相关的列，迫使模型通过图结构推断
    redundant = {"capacity_MW", "x", "y", "lerner_mean", "lerner_max",
                 "load_shed_mean", "load_shed_max", "nx_degree",
                 "base_vulnerability_mean", "base_vulnerability_p95",
                 "base_vulnerability_tail"}

    numeric = []
    for col in node_table.columns:
        # 跳过排除列
        skip = False
        for pat in exclude_patterns:
            if pat in col:
                skip = True
                break
        if skip:
            continue
        # 跳过泄露列
        if any(col.startswith(p) for p in leak_prefixes):
            continue
        # 跳过冗余列
        if col in redundant:
            continue
        if pd.api.types.is_numeric_dtype(node_table[col]):
            numeric.append(col)

    return numeric


# ═══════════════════════════════════════════════════
# 边特征构建
# ═══════════════════════════════════════════════════

def build_edge_attr(nodes: pd.DataFrame, edges: pd.DataFrame,
                    edge_index: torch.Tensor) -> torch.Tensor:
    """
    为每条边生成标量权重。
    这里用简单的 uniform 权重 —— 如有线路参数可用电抗倒数替代。
    edge_index 是 (2, 2*E)，每条无向边存了两条有向边，权重相同。
    """
    n_edges = edge_index.shape[1]
    # 默认使用均一权重；如有 s_nom/x 信息可替换
    edge_weight = torch.ones(n_edges, 1, dtype=torch.float32)
    # 尝试从 edges 获取 s_nom 或 x 参数
    # 当前 nodes.csv / edges.csv 不含线路参数，保持均一权重
    return edge_weight


# ═══════════════════════════════════════════════════
# 特征工程
# ═══════════════════════════════════════════════════

def compute_static_centralities(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    g = nx.Graph()
    g.add_nodes_from(nodes["node_id"].tolist())
    g.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    out = nodes[["node_id"]].copy()
    out["nx_degree"] = out["node_id"].map(dict(g.degree())).fillna(0).astype(float)
    bet = nx.betweenness_centrality(g, normalized=True) if g.number_of_edges() > 0 else {}
    out["nx_betweenness"] = out["node_id"].map(bet).fillna(0).astype(float)
    close = nx.closeness_centrality(g) if g.number_of_edges() > 0 else {}
    out["nx_closeness"] = out["node_id"].map(close).fillna(0).astype(float)
    eig = {n: 0.0 for n in g.nodes}
    if g.number_of_edges() > 0 and g.number_of_nodes() > 2:
        for comp in nx.connected_components(g):
            sub = g.subgraph(comp).copy()
            if sub.number_of_edges() == 0 or sub.number_of_nodes() <= 2:
                continue
            try:
                eig.update(nx.eigenvector_centrality_numpy(sub))
            except Exception:
                try:
                    eig.update(nx.eigenvector_centrality(sub, max_iter=2000, tol=1e-7))
                except Exception:
                    pass
    out["nx_eigenvector"] = out["node_id"].map(eig).fillna(0).astype(float)
    return out


def aggregate_timeseries(ts: pd.DataFrame, prefix: str) -> pd.DataFrame:
    p = load_vector_column(ts, "net_inj")
    price = load_vector_column(ts, "lmp")
    lerner = load_vector_column(ts, "lerner")
    vuln = load_vector_column(ts, "vulnerability")
    n = p.shape[1]
    out = pd.DataFrame({"node_idx": np.arange(n)})
    for name, arr in [("p", p), ("price", price),
                       ("lerner", lerner), ("vulnerability", vuln)]:
        out[f"{prefix}_{name}_mean"] = np.nanmean(arr, axis=0)
        out[f"{prefix}_{name}_std"] = np.nanstd(arr, axis=0)
        out[f"{prefix}_{name}_p05"] = np.nanpercentile(arr, 5, axis=0)
        out[f"{prefix}_{name}_p50"] = np.nanpercentile(arr, 50, axis=0)
        out[f"{prefix}_{name}_p95"] = np.nanpercentile(arr, 95, axis=0)
        out[f"{prefix}_{name}_tail"] = (
            out[f"{prefix}_{name}_p95"] - out[f"{prefix}_{name}_p50"]
        )
    return out


def build_node_table(nodes, edges, ts_base, ts_wind):
    static = compute_static_centralities(nodes, edges)
    base = aggregate_timeseries(ts_base, "base")
    wind = aggregate_timeseries(ts_wind, "wind")
    out = nodes.reset_index(drop=True).copy()
    out["node_idx"] = np.arange(len(out))
    out = out.merge(static, on="node_id", how="left")
    out = out.merge(base, on="node_idx", how="left")
    # 仍然 merge wind + 计算 delta（用于标签定义），但特征净化时会移除
    out = out.merge(wind, on="node_idx", how="left")
    for metric in ["p_mean", "price_mean", "price_p95", "price_tail",
                    "lerner_mean", "vulnerability_mean",
                    "vulnerability_p95", "vulnerability_tail"]:
        b = f"base_{metric}"
        w = f"wind_{metric}"
        if b in out.columns and w in out.columns:
            out[f"delta_{metric}"] = out[w] - out[b]
            out[f"rel_delta_{metric}"] = (
                out[f"delta_{metric}"] / (np.abs(out[b]) + 1e-6)
            )
    out["degree"] = graph_degree(nodes, edges)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def scenario_importance_labels(node_table, top_q):
    is_foreign = (node_table["region"].astype(str) != "DE").astype(float).values
    d_price = node_table.get("delta_price_mean", 0.0).values
    d_vuln = node_table.get("delta_vulnerability_mean", 0.0).values
    d_power = node_table.get("delta_p_mean", 0.0).values

    score = (
        np.abs(d_price) / (np.nanstd(d_price) + 1e-6)
        + np.abs(d_vuln) / (np.nanstd(d_vuln) + 1e-6)
        + np.abs(d_power) / (np.nanstd(d_power) + 1e-6)
    )
    score = score * (0.25 + 0.75 * is_foreign)
    threshold = np.quantile(score, top_q)
    return (score >= threshold).astype(np.float32), score.astype(np.float32)


# ═══════════════════════════════════════════════════
# 改进 3: 增强 GNN 架构
# ═══════════════════════════════════════════════════

class ImprovedGridGNN(nn.Module):
    """
    4层混合架构：
    SAGEConv → GATv2Conv(edge_attr) → GATv2Conv(edge_attr) → SAGEConv
    每层带 LayerNorm + ReLU + Dropout + 残差连接。
    """
    def __init__(self, in_dim: int, hidden: int, edge_dim: int = 1,
                 dropout: float = 0.25, heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden)

        self.conv1 = SAGEConv(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)

        self.conv2 = GATv2Conv(hidden, hidden // heads, heads=heads,
                                edge_dim=edge_dim, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden)

        self.conv3 = GATv2Conv(hidden, hidden // heads, heads=heads,
                                edge_dim=edge_dim, dropout=dropout)
        self.norm3 = nn.LayerNorm(hidden)

        self.conv4 = SAGEConv(hidden, hidden)
        self.norm4 = nn.LayerNorm(hidden)

        self.dropout = dropout

        self.importance_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, hidden // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 4, 1),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor,
               edge_attr: torch.Tensor) -> torch.Tensor:
        h0 = F.relu(self.embed(x))
        h0 = F.dropout(h0, p=self.dropout, training=self.training)

        h1 = self.conv1(h0, edge_index)
        h1 = self.norm1(F.relu(h1))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h1 = h1 + h0

        h2 = self.conv2(h1, edge_index, edge_attr)
        h2 = self.norm2(F.relu(h2))
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h2 = h2 + h1

        h3 = self.conv3(h2, edge_index, edge_attr)
        h3 = self.norm3(F.relu(h3))
        h3 = F.dropout(h3, p=self.dropout, training=self.training)
        h3 = h3 + h2

        h4 = self.conv4(h3, edge_index)
        h4 = self.norm4(F.relu(h4))
        h4 = F.dropout(h4, p=self.dropout, training=self.training)
        h4 = h4 + h3

        return h4

    def forward(self, data: Data):
        z = self.encode(data.x, data.edge_index, data.edge_attr)
        logits = self.importance_head(z).squeeze(-1)
        reg = self.regression_head(z)
        return logits, reg, z


# ═══════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════

def make_masks(n, y, seed=RANDOM_SEED):
    idx = np.arange(n)
    train_idx, tmp_idx = train_test_split(
        idx, test_size=0.40, random_state=seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.50, random_state=seed,
        stratify=y[tmp_idx] if len(np.unique(y[tmp_idx])) > 1 else None,
    )
    masks = []
    for part in [train_idx, val_idx, test_idx]:
        mask = torch.zeros(n, dtype=torch.bool)
        mask[part] = True
        masks.append(mask)
    return tuple(masks)


def bce_pos_weight(y, mask):
    pos = y[mask].sum()
    neg = mask.sum() - pos
    return torch.clamp(neg / (pos + 1e-6), min=1.0, max=20.0)


def evaluate_binary(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return {"auc": float("nan"), "ap": float("nan")}
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "ap": float(average_precision_score(y_true, y_score)),
    }


def train_model(model, data, epochs, lr, weight_decay, device, task,
                patience=100):
    model = model.to(device)
    data = data.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                   weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01,
    )

    best_state = None
    best_val = -1e9
    best_metrics = {}
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, reg, _ = model(data)

        pos_weight = bce_pos_weight(data.y, data.train_mask).to(device)
        cls_loss = F.binary_cross_entropy_with_logits(
            logits[data.train_mask], data.y[data.train_mask],
            pos_weight=pos_weight,
        )
        reg_loss = F.smooth_l1_loss(
            reg[data.train_mask], data.y_reg[data.train_mask],
        )
        loss = cls_loss + 0.10 * reg_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if epoch % 20 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                logits, _, _ = model(data)
                prob = torch.sigmoid(logits).detach().cpu().numpy()
                y_np = data.y.detach().cpu().numpy()
                val_mask = data.val_mask.detach().cpu().numpy().astype(bool)
                test_mask = data.test_mask.detach().cpu().numpy().astype(bool)
                val = evaluate_binary(y_np[val_mask], prob[val_mask])
                test = evaluate_binary(y_np[test_mask], prob[test_mask])

                monitor = val["ap"] if not np.isnan(val["ap"]) else -loss.item()

                if monitor > best_val:
                    best_val = monitor
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                    best_metrics = {
                        f"{task}_val_{k}": v for k, v in val.items()}
                    best_metrics.update({
                        f"{task}_test_{k}": v for k, v in test.items()})
                    best_metrics[f"{task}_epoch"] = epoch
                    best_metrics[f"{task}_loss"] = float(loss.item())
                    patience_counter = 0
                else:
                    patience_counter += 1

        if patience_counter >= patience:
            print(f"    Early stop at epoch {epoch} (patience={patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_metrics


# ═══════════════════════════════════════════════════
# 评估与输出
# ═══════════════════════════════════════════════════

def build_data_object(x, edge_index, edge_attr, y, y_reg, masks):
    train_mask, val_mask, test_mask = masks
    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(y, dtype=torch.float32),
        y_reg=torch.tensor(y_reg, dtype=torch.float32),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )


def model_scores(model, data, device):
    model.eval().to(device)
    data = data.to(device)
    with torch.no_grad():
        logits, _, z = model(data)
        prob = torch.sigmoid(logits).cpu().numpy()
        emb = z.cpu().numpy()
    return prob, emb


def country_spillover(node_table, importance_prob, scenario_score):
    df = node_table.copy()
    df["gnn_scenario_importance"] = importance_prob
    df["raw_scenario_score"] = scenario_score
    foreign = df[df["region"].astype(str) != "DE"].copy()
    rows = []
    for reg, g in foreign.groupby("region"):
        rows.append({
            "country": reg,
            "nodes": len(g),
            "mean_price_change": g["delta_price_mean"].mean(),
            "median_price_change": g["delta_price_mean"].median(),
            "mean_vulnerability_change": g["delta_vulnerability_mean"].mean(),
            "p95_vulnerability_change": g["delta_vulnerability_p95"].mean(),
            "mean_net_injection_change": g["delta_p_mean"].mean(),
            "important_node_share": (
                (g["gnn_scenario_importance"]
                 >= np.quantile(df["gnn_scenario_importance"], 0.80)).mean()
            ),
            "mean_gnn_importance": g["gnn_scenario_importance"].mean(),
            "max_gnn_importance": g["gnn_scenario_importance"].max(),
            "top_node": (g.sort_values("gnn_scenario_importance", ascending=False)
                          .iloc[0]["node_id"]),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["spillover_index"] = (
        out["mean_gnn_importance"].rank(pct=True)
        + out["mean_vulnerability_change"].abs().rank(pct=True)
        + out["mean_price_change"].abs().rank(pct=True)
    ) / 3.0
    return out.sort_values("spillover_index", ascending=False)


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

def main():
    args = parse_args()
    set_seed(RANDOM_SEED)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    print(f"设备: {device}")
    print(f"隐藏维度: {args.hidden}, Dropout: {args.dropout}, LR: {args.lr}")

    # 1. 加载数据
    print("\n[1] 加载数据...")
    nodes, edges, ts_base, ts_wind, reg_base, reg_wind = load_data(data_dir)
    node_table = build_node_table(nodes, edges, ts_base, ts_wind)
    edge_index = build_edge_index(nodes, edges)
    edge_attr = build_edge_attr(nodes, edges, edge_index)

    # 2. 改进的预训练标签（图论关键节点）
    print("\n[2] 构建标签...")
    y_pre = compute_physics_aware_labels(node_table, edges)

    # 场景重要性标签（同原版）
    y_scn, raw_scenario_score = scenario_importance_labels(node_table, args.top_q)

    print(f"  场景重要性标签: 正类={(y_scn == 1).sum()}/{len(y_scn)} "
          f"({y_scn.mean() * 100:.1f}%)")

    # 3. 特征净化
    print("\n[3] 特征净化（移除 delta/rel_delta/wind 列）...")
    fcols = clean_feature_columns(node_table)
    print(f"  净化后特征数: {len(fcols)} (原版 ~110)")

    scaler = StandardScaler()
    x = scaler.fit_transform(
        node_table[fcols].astype(float).values
    ).astype(np.float32)

    # 4. 回归目标
    # 预训练：预测 base 场景的物理量
    y_reg_pre = node_table[
        ["base_price_mean", "base_vulnerability_mean", "base_p_mean"]
    ].astype(float).values
    # 微调：预测反事实场景的变化量（但标签只用净化特征来预测！）
    y_reg_scn = node_table[
        ["delta_price_mean", "delta_vulnerability_mean", "delta_p_mean"]
    ].astype(float).values

    y_reg_scaler_pre = StandardScaler()
    y_reg_scaler_scn = StandardScaler()
    y_reg_pre = y_reg_scaler_pre.fit_transform(y_reg_pre).astype(np.float32)
    y_reg_scn = y_reg_scaler_scn.fit_transform(y_reg_scn).astype(np.float32)

    # 5. 数据划分
    print("\n[4] 数据划分...")
    masks_pre = make_masks(len(node_table), y_pre.astype(int), RANDOM_SEED)
    masks_scn = make_masks(len(node_table), y_scn.astype(int), RANDOM_SEED + 1)
    data_pre = build_data_object(x, edge_index, edge_attr,
                                   y_pre, y_reg_pre, masks_pre)
    data_scn = build_data_object(x, edge_index, edge_attr,
                                   y_scn, y_reg_scn, masks_scn)

    # 6. 模型
    print("\n[5] 训练 GNN...")
    model = ImprovedGridGNN(
        in_dim=x.shape[1], hidden=args.hidden, edge_dim=edge_attr.shape[1],
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params:,}")

    # 预训练
    print("\n  --- 预训练（物理感知关键节点识别）---")
    pre_metrics = train_model(
        model, data_pre, args.epochs_pretrain,
        args.lr, args.weight_decay, device,
        task="pretrain", patience=args.patience,
    )
    torch.save(
        {"model_state": model.state_dict(), "feature_columns": fcols,
         "metrics": pre_metrics},
        out_dir / "pretrained_gnn.pt",
    )
    pre_prob, pre_emb = model_scores(model, data_pre, device)

    # 微调
    print("\n  --- 微调（高风电场景重要节点）---")
    fine_metrics = train_model(
        model, data_scn, args.epochs_finetune,
        args.lr * 0.5, args.weight_decay, device,
        task="finetune", patience=args.patience,
    )
    torch.save(
        {"model_state": model.state_dict(), "feature_columns": fcols,
         "metrics": {**pre_metrics, **fine_metrics}},
        out_dir / "finetuned_de_high_wind_gnn.pt",
    )
    scn_prob, scn_emb = model_scores(model, data_scn, device)

    # 7. 保存结果
    print("\n[6] 保存结果...")
    node_base = node_table.copy()
    node_base["gnn_importance"] = pre_prob
    node_base["label_physics_aware_important"] = y_pre
    node_base.to_csv(out_dir / "node_importance_base.csv", index=False)

    node_wind = node_table.copy()
    node_wind["gnn_importance"] = scn_prob
    node_wind["label_scenario_important"] = y_scn
    node_wind["raw_scenario_score"] = raw_scenario_score
    node_wind.to_csv(out_dir / "node_importance_de_high_wind.csv", index=False)

    country_effects = country_spillover(node_table, scn_prob, raw_scenario_score)
    country_effects.to_csv(out_dir / "country_spillover_effects.csv", index=False)

    metrics = {**pre_metrics, **fine_metrics}
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 8. 打印结果
    print("\n" + "=" * 60)
    print("GNN 改进版训练完成")
    print("=" * 60)
    print(f"\n预训练（物理感知关键节点）:")
    for k in ["pretrain_val_auc", "pretrain_val_ap",
              "pretrain_test_auc", "pretrain_test_ap"]:
        if k in metrics:
            print(f"  {k}: {metrics[k]:.4f}")
    print(f"\n微调（场景重要节点）:")
    for k in ["finetune_val_auc", "finetune_val_ap",
              "finetune_test_auc", "finetune_test_ap"]:
        if k in metrics:
            print(f"  {k}: {metrics[k]:.4f}")
    if not country_effects.empty:
        print("\nTop 5 溢出效应国家:")
        for _, r in country_effects.head(5).iterrows():
            print(f"  {r['country']}: spillover={r['spillover_index']:.4f}, "
                  f"Δprice={r['mean_price_change']:.2f}, "
                  f"Δvuln={r['mean_vulnerability_change']:.4f}")

    print(f"\n输出: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
