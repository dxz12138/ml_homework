"""
基线对比 V3 — 聚焦预训练→微调的迁移学习改善效果。

核心叙事：预训练+微调的两阶段策略相对于直接使用基线模型的增益。

对比维度（Task B — 高风电场景重要节点识别）：
  1. Baselines（无预训练）：Centrality, LogisticReg, RandomForest, MLP
  2. GNN Pretrain-Only（仅预训练，不微调，直接评估 Task B）← 新增
  3. GNN Finetuned（预训练 + 微调，完整流程）

移除 XGBoost（与 RandomForest 功能重叠）。

同时保留 Task A（预训练任务本身）的对比，验证 GNN 在图结构感知上的优势。
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_SEED = 42

DATA_DIR = Path("outputs_de")
GNN_DIR = Path("gnn_outputs_de_improved")
OUT_DIR = GNN_DIR / "baseline_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── PyTorch / PyG ──
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch_geometric.data import Data
    from torch_geometric.nn import GATv2Conv, SAGEConv
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[WARN] torch / torch_geometric 未安装")


# ═══════════════════════════════════════════════════
# 特征净化 & 数据加载
# ═══════════════════════════════════════════════════

def compute_centralities(nodes, edges):
    g = nx.Graph()
    g.add_nodes_from(nodes["node_id"].tolist())
    g.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    out = nodes[["node_id"]].copy()
    out["centrality_degree"] = out["node_id"].map(dict(g.degree())).fillna(0).astype(float)
    bet = nx.betweenness_centrality(g, normalized=True) if g.number_of_edges() > 0 else {}
    out["centrality_betweenness"] = out["node_id"].map(bet).fillna(0).astype(float)
    close = nx.closeness_centrality(g) if g.number_of_edges() > 0 else {}
    out["centrality_closeness"] = out["node_id"].map(close).fillna(0).astype(float)
    eigs = {n: 0.0 for n in g.nodes}
    if g.number_of_edges() > 0 and g.number_of_nodes() > 2:
        for comp in nx.connected_components(g):
            sub = g.subgraph(comp).copy()
            if sub.number_of_edges() == 0 or sub.number_of_nodes() <= 2:
                continue
            try:
                eigs.update(nx.eigenvector_centrality_numpy(sub))
            except Exception:
                try:
                    eigs.update(nx.eigenvector_centrality(sub, max_iter=2000, tol=1e-7))
                except Exception:
                    pass
    out["centrality_eigenvector"] = out["node_id"].map(eigs).fillna(0).astype(float)
    return out


def clean_feature_columns(node_table):
    exclude_patterns = [
        "node_id", "region", "type", "dominant_carrier",
        "general_important", "label_", "gnn_importance",
        "raw_scenario_score", "node_idx",
    ]
    leak_prefixes = ["delta_", "rel_delta_", "wind_"]
    redundant = {"capacity_MW", "x", "y", "lerner_mean", "lerner_max",
                 "load_shed_mean", "load_shed_max", "nx_degree",
                 "base_vulnerability_mean", "base_vulnerability_p95",
                 "base_vulnerability_tail"}
    numeric = []
    for col in node_table.columns:
        if any(pat in col for pat in exclude_patterns):
            continue
        if any(col.startswith(p) for p in leak_prefixes):
            continue
        if col in redundant:
            continue
        if pd.api.types.is_numeric_dtype(node_table[col]):
            numeric.append(col)
    return numeric


def load_data():
    nodes = pd.read_csv(DATA_DIR / "nodes.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")
    base_path = GNN_DIR / "node_importance_base.csv"
    wind_path = GNN_DIR / "node_importance_de_high_wind.csv"
    if not base_path.exists():
        base_path = Path("gnn_outputs_de") / "node_importance_base.csv"
    if not wind_path.exists():
        wind_path = Path("gnn_outputs_de") / "node_importance_de_high_wind.csv"
    node_imp = pd.read_csv(base_path)
    node_wind = pd.read_csv(wind_path)
    return nodes, edges, node_imp, node_wind


def make_stratified_split(n, y, seed):
    idx = np.arange(n)
    train_idx, tmp_idx = train_test_split(
        idx, test_size=0.40, random_state=seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.50, random_state=seed,
        stratify=y[tmp_idx] if len(np.unique(y[tmp_idx])) > 1 else None,
    )
    train_mask = np.zeros(n, dtype=bool); train_mask[train_idx] = True
    val_mask = np.zeros(n, dtype=bool); val_mask[val_idx] = True
    test_mask = np.zeros(n, dtype=bool); test_mask[test_idx] = True
    return train_mask, val_mask, test_mask


# ═══════════════════════════════════════════════════
# Baselines
# ═══════════════════════════════════════════════════

def baseline_centrality(X_cent, y, train_mask, val_mask, test_mask):
    names = ["Degree", "Betweenness", "Closeness", "Eigenvector"]
    best_val_ap = -1.0
    best_result = {}
    for ci, cname in enumerate(names):
        scores = X_cent[:, ci]
        train_scores = scores[train_mask]
        best_ci_ap = -1.0
        for q in np.linspace(0.50, 0.98, 49):
            thresh = np.quantile(train_scores, q)
            if len(np.unique((scores[val_mask] >= thresh).astype(float))) < 2:
                continue
            ap = average_precision_score(y[val_mask], scores[val_mask])
            if ap > best_ci_ap:
                best_ci_ap = ap
        val_ap = average_precision_score(y[val_mask], scores[val_mask])
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_result = {
                "best_centrality": cname,
                "val_auc": float(roc_auc_score(y[val_mask], scores[val_mask]) if len(np.unique(y[val_mask])) > 1 else float("nan")),
                "val_ap": float(val_ap),
                "test_auc": float(roc_auc_score(y[test_mask], scores[test_mask]) if len(np.unique(y[test_mask])) > 1 else float("nan")),
                "test_ap": float(average_precision_score(y[test_mask], scores[test_mask])),
            }
    return best_result


def baseline_logistic(X, y, train_mask, val_mask, test_mask):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_mask])
    X_val = scaler.transform(X[val_mask])
    X_te = scaler.transform(X[test_mask])
    best_val_ap, best_model = -1.0, None
    for C in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 10.0]:
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced",
                                random_state=RANDOM_SEED)
        m.fit(X_tr, y[train_mask])
        ap = average_precision_score(y[val_mask], m.predict_proba(X_val)[:, 1])
        if ap > best_val_ap:
            best_val_ap = ap; best_model = m
    vp = best_model.predict_proba(X_val)[:, 1]
    tp = best_model.predict_proba(X_te)[:, 1]
    return {
        "val_auc": float(roc_auc_score(y[val_mask], vp) if len(np.unique(y[val_mask])) > 1 else float("nan")),
        "val_ap": float(average_precision_score(y[val_mask], vp)),
        "test_auc": float(roc_auc_score(y[test_mask], tp) if len(np.unique(y[test_mask])) > 1 else float("nan")),
        "test_ap": float(average_precision_score(y[test_mask], tp)),
    }


def baseline_rf(X, y, train_mask, val_mask, test_mask):
    best_val_ap, best_model = -1.0, None
    for depth in [5, 8, 12, 16, None]:
        for n_est in [100, 200, 500]:
            m = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                        class_weight="balanced",
                                        random_state=RANDOM_SEED, n_jobs=-1)
            m.fit(X[train_mask], y[train_mask])
            ap = average_precision_score(y[val_mask], m.predict_proba(X[val_mask])[:, 1])
            if ap > best_val_ap:
                best_val_ap = ap; best_model = m
    vp = best_model.predict_proba(X[val_mask])[:, 1]
    tp = best_model.predict_proba(X[test_mask])[:, 1]
    return {
        "val_auc": float(roc_auc_score(y[val_mask], vp) if len(np.unique(y[val_mask])) > 1 else float("nan")),
        "val_ap": float(average_precision_score(y[val_mask], vp)),
        "test_auc": float(roc_auc_score(y[test_mask], tp) if len(np.unique(y[test_mask])) > 1 else float("nan")),
        "test_ap": float(average_precision_score(y[test_mask], tp)),
    }


# MLP baseline
class SimpleMLP(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
    def forward(self, x): return self.net(x).squeeze(-1)


def baseline_mlp(X, y, train_mask, val_mask, test_mask):
    if not HAS_TORCH:
        return {"val_auc": float("nan"), "val_ap": float("nan"),
                "test_auc": float("nan"), "test_ap": float("nan")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_mask])
    X_val = scaler.transform(X[val_mask]); X_te = scaler.transform(X[test_mask])
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y[train_mask], dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32).to(device)
    pos = (y[train_mask] == 0).sum(); neg = (y[train_mask] == 1).sum()
    pw = torch.tensor(np.clip(pos / max(neg, 1), 1.0, 20.0)).to(device)

    model = SimpleMLP(in_dim=X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val_ap, best_state = -1.0, None
    for epoch in range(1, 501):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(X_tr_t), y_tr_t, pos_weight=pw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step()
        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(X_val_t)).cpu().numpy()
                ap = average_precision_score(y[val_mask], vp)
                if ap > best_val_ap:
                    best_val_ap = ap
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model(X_val_t)).cpu().numpy()
        tp = torch.sigmoid(model(X_te_t)).cpu().numpy()
    return {
        "val_auc": float(roc_auc_score(y[val_mask], vp) if len(np.unique(y[val_mask])) > 1 else float("nan")),
        "val_ap": float(average_precision_score(y[val_mask], vp)),
        "test_auc": float(roc_auc_score(y[test_mask], tp) if len(np.unique(y[test_mask])) > 1 else float("nan")),
        "test_ap": float(average_precision_score(y[test_mask], tp)),
    }


# ═══════════════════════════════════════════════════
# GNN Pretrain-Only 评估（核心新增）
# ═══════════════════════════════════════════════════

class GridGNNForEval(nn.Module):
    """与 02_gnn_improved.py 中相同的架构，用于加载 checkpoint。"""
    def __init__(self, in_dim, hidden=128, edge_dim=1, dropout=0.25, heads=4):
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
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, hidden // 4), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 4, 1),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

    def encode(self, x, edge_index, edge_attr):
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
        return F.relu(h4 + h3)

    def forward(self, data):
        z = self.encode(data.x, data.edge_index, data.edge_attr)
        logits = self.importance_head(z).squeeze(-1)
        reg = self.regression_head(z)
        return logits, reg, z


def evaluate_gnn_pretrain_only_on_task_b(node_table, edge_index, edge_attr,
                                           y_scn, masks_scn, device):
    """
    加载预训练权重，不做微调，直接在 Task B 标签上评估。
    使用 checkpoint 中存储的特征列名来保证维度匹配。
    """
    if not HAS_TORCH:
        return {"test_auc": float("nan"), "test_ap": float("nan")}

    ckpt_path = GNN_DIR / "pretrained_gnn.pt"
    if not ckpt_path.exists():
        ckpt_path = Path("gnn_outputs_de") / "pretrained_gnn.pt"
    if not ckpt_path.exists():
        print("  [SKIP] 预训练 checkpoint 不存在")
        return {"test_auc": float("nan"), "test_ap": float("nan")}

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_fcols = ckpt["feature_columns"]

    # 用 checkpoint 中记录的特征列构建输入，保证维度一致
    available = [c for c in ckpt_fcols if c in node_table.columns]
    if len(available) != len(ckpt_fcols):
        missing = set(ckpt_fcols) - set(available)
        print(f"  [WARN] 缺失 {len(missing)} 个特征列，可能版本不一致")
    X_ckpt = node_table[available].fillna(0.0).values.astype(np.float64)

    model = GridGNNForEval(in_dim=len(available), edge_dim=edge_attr.shape[1],
                             dropout=0.25).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, _, test_mask = masks_scn
    test_mask_np = test_mask.cpu().numpy().astype(bool) if isinstance(test_mask, torch.Tensor) else test_mask.astype(bool)
    data = Data(
        x=torch.tensor(X_ckpt, dtype=torch.float32).to(device),
        edge_index=edge_index.to(device),
        edge_attr=edge_attr.to(device),
        y=torch.tensor(y_scn, dtype=torch.float32).to(device),
    )

    with torch.no_grad():
        logits, _, _ = model(data)
        prob = torch.sigmoid(logits).cpu().numpy()

    y_test = y_scn[test_mask_np]
    p_test = prob[test_mask_np]

    return {
        "test_auc": float(roc_auc_score(y_test, p_test) if len(np.unique(y_test)) > 1 else float("nan")),
        "test_ap": float(average_precision_score(y_test, p_test)),
    }


def build_edge_attr(edge_index):
    n_edges = edge_index.shape[1]
    return torch.ones(n_edges, 1, dtype=torch.float32)


# ═══════════════════════════════════════════════════
# 绘图：聚焦预训练→微调的改善
# ═══════════════════════════════════════════════════

def plot_pretrain_finetune_progression(baselines, pretrain_only, finetuned,
                                        out_path):
    """
    三组柱状图对比：
    - Baselines（无预训练）
    - GNN Pretrain-Only（仅预训练，零样本迁移）
    - GNN Finetuned（预训练+微调，完整流程）

    展示两阶段迁移学习的渐进收益。
    """
    categories = list(baselines.keys()) + ["GNN\nPretrain-Only", "GNN\nFinetuned"]
    test_aucs = [baselines[m]["test_auc"] for m in baselines]
    test_aucs += [pretrain_only["test_auc"], finetuned["test_auc"]]
    test_aps = [baselines[m]["test_ap"] for m in baselines]
    test_aps += [pretrain_only["test_ap"], finetuned["test_ap"]]

    # 颜色：baselines 灰色，pretrain-only 橙色，finetuned 红色
    colors = ["#95a5a6"] * len(baselines) + ["#f39c12", "#e74c3c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    x = np.arange(len(categories))

    for ax, vals, title, ylabel in [
        (ax1, test_aucs, "Task B — Test AUC: Pretrain → Finetune Progression", "Test AUC"),
        (ax2, test_aps, "Task B — Test AP: Pretrain → Finetune Progression", "Test AP"),
    ]:
        bars = ax.bar(x, vals, 0.55, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=9)
        # 标注值
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                        f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    # 添加改善箭头标注
    ax1.set_ylim(0.3, 1.02)
    ax2.set_ylim(0.0, max(0.85, max(v for v in test_aps if np.isfinite(v)) + 0.12))
    ax1.axhline(y=0.5, color="gray", linestyle="--", alpha=0.4)
    ax2.axhline(y=0.2, color="gray", linestyle="--", alpha=0.4, label="random AP≈0.2")

    # 箭头：从 best baseline 指向 pretrain-only，再指向 finetuned
    best_bl_auc = max(v for v in test_aucs[:len(baselines)] if np.isfinite(v))
    best_bl_idx = test_aucs.index(best_bl_auc)
    pt_idx = len(baselines)
    ft_idx = len(baselines) + 1

    for ax, vals in [(ax1, test_aucs), (ax2, test_aps)]:
        ax.annotate("", xy=(ft_idx, vals[ft_idx]),
                     xytext=(pt_idx, vals[pt_idx]),
                     arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=2))
        if vals[pt_idx] > vals[best_bl_idx]:
            ax.annotate("", xy=(pt_idx, vals[pt_idx]),
                         xytext=(best_bl_idx, vals[best_bl_idx]),
                         arrowprops=dict(arrowstyle="->", color="#f39c12", lw=1.5,
                                         linestyle="dashed"))

    # 图例
    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="#95a5a6", label="Baselines (no pretraining)"),
        Patch(facecolor="#f39c12", label="GNN Pretrain-Only (zero-shot transfer)"),
        Patch(facecolor="#e74c3c", label="GNN Finetuned (pretrain + finetune)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=9,
               framealpha=0.9)

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  图表已保存: {out_path}")


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Baseline 对比 V3 — 预训练→微调 迁移学习改善")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    nodes, edges, node_imp, node_wind = load_data()
    centralities = compute_centralities(nodes, edges)

    node_table = node_imp.copy()
    for col in ["centrality_degree", "centrality_betweenness",
                "centrality_closeness", "centrality_eigenvector"]:
        node_table[col] = centralities[col].values

    fcols = clean_feature_columns(node_table)
    X_all = node_table[fcols].fillna(0.0).values.astype(np.float64)
    X_centrality = node_table[
        ["centrality_degree", "centrality_betweenness",
         "centrality_closeness", "centrality_eigenvector"]
    ].fillna(0.0).values.astype(np.float64)

    # 构建图数据（用于 GNN Pretrain-Only 评估）
    node_id_to_idx = {nid: i for i, nid in enumerate(nodes["node_id"])}
    edge_pairs = []
    for _, e in edges.iterrows():
        if e["source"] in node_id_to_idx and e["target"] in node_id_to_idx:
            i, j = node_id_to_idx[e["source"]], node_id_to_idx[e["target"]]
            edge_pairs.extend([(i, j), (j, i)])
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_attr = build_edge_attr(edge_index)

    # 标签
    if "label_physics_aware_important" in node_table.columns:
        y_pre = node_table["label_physics_aware_important"].astype(float).values
        task_a_name = "Task A — Physics-Aware Critical Nodes"
    elif "label_graph_critical" in node_table.columns:
        y_pre = node_table["label_graph_critical"].astype(float).values
        task_a_name = "Task A — Graph-Critical Nodes"
    else:
        y_pre = node_table["label_general_important"].astype(float).values
        task_a_name = "Task A — General Important Nodes"

    y_scn = node_wind["label_scenario_important"].astype(float).values

    print(f"  节点数: {len(node_table)}, 净化特征数: {len(fcols)}")
    print(f"  {task_a_name}: 正类={y_pre.mean():.1%}")
    print(f"  Task B: 正类={y_scn.mean():.1%}")

    # 2. 加载 GNN 训练结果
    print("\n[2/5] 加载 GNN 结果...")
    metrics_path = GNN_DIR / "metrics.json"
    if not metrics_path.exists():
        metrics_path = Path("gnn_outputs_de") / "metrics.json"
    with open(metrics_path, "r") as f:
        gnn_metrics = json.load(f)

    gnn_pretrain_taskA = {
        "test_auc": gnn_metrics.get("pretrain_test_auc", float("nan")),
        "test_ap": gnn_metrics.get("pretrain_test_ap", float("nan")),
    }
    gnn_finetune_taskB = {
        "test_auc": gnn_metrics.get("finetune_test_auc", float("nan")),
        "test_ap": gnn_metrics.get("finetune_test_ap", float("nan")),
    }

    print(f"  GNN 预训练 (Task A): AUC={gnn_pretrain_taskA['test_auc']:.3f}, "
          f"AP={gnn_pretrain_taskA['test_ap']:.3f}")
    print(f"  GNN 微调   (Task B): AUC={gnn_finetune_taskB['test_auc']:.3f}, "
          f"AP={gnn_finetune_taskB['test_ap']:.3f}")

    # 3. Task A: 预训练任务本身的对比（GNN vs baselines）
    print("\n[3/5] Task A — 预训练任务对比...")
    masks_pre = make_stratified_split(len(y_pre), y_pre.astype(int), RANDOM_SEED)
    tr_a, va_a, te_a = masks_pre

    results_a = {}
    print("    Centrality...")
    results_a["Centrality"] = baseline_centrality(X_centrality, y_pre, tr_a, va_a, te_a)
    print("    Logistic Regression...")
    results_a["LogisticReg"] = baseline_logistic(X_all, y_pre, tr_a, va_a, te_a)
    print("    Random Forest...")
    results_a["RandomForest"] = baseline_rf(X_all, y_pre, tr_a, va_a, te_a)
    print("    MLP...")
    results_a["MLP"] = baseline_mlp(X_all, y_pre, tr_a, va_a, te_a)

    # 4. Task B: 核心对比 — 预训练→微调的改善
    print("\n[4/5] Task B — 预训练→微调 迁移学习改善...")
    masks_scn = make_stratified_split(len(y_scn), y_scn.astype(int), RANDOM_SEED + 1)
    tr_b, va_b, te_b = masks_scn

    results_b = {}
    print("    Centrality...")
    results_b["Centrality"] = baseline_centrality(X_centrality, y_scn, tr_b, va_b, te_b)
    print("    Logistic Regression...")
    results_b["LogisticReg"] = baseline_logistic(X_all, y_scn, tr_b, va_b, te_b)
    print("    Random Forest...")
    results_b["RandomForest"] = baseline_rf(X_all, y_scn, tr_b, va_b, te_b)
    print("    MLP...")
    results_b["MLP"] = baseline_mlp(X_all, y_scn, tr_b, va_b, te_b)

    # ★ 核心新增：GNN Pretrain-Only on Task B
    print("    GNN Pretrain-Only (zero-shot on Task B)...")
    device = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
    gnn_pretrain_on_B = evaluate_gnn_pretrain_only_on_task_b(
        node_table, edge_index, edge_attr, y_scn, masks_scn, device,
    )
    print(f"      Test AUC={gnn_pretrain_on_B['test_auc']:.3f}, "
          f"AP={gnn_pretrain_on_B['test_ap']:.3f} (zero-shot)")

    # 5. 构建对比输出
    print("\n[5/5] 输出对比结果...\n")

    # --- Task A 表格 ---
    print("=" * 60)
    print("Task A — 预训练任务（物理感知关键节点识别）")
    print("=" * 60)
    print(f"  {'Model':<20} {'Test AUC':>10} {'Test AP':>10}")
    print(f"  {'-'*40}")
    entries_a = dict(results_a)
    entries_a["GNN (Ours)"] = gnn_pretrain_taskA
    for model, m in entries_a.items():
        a_str = f"{m['test_auc']:.4f}" if np.isfinite(m['test_auc']) else "N/A"
        p_str = f"{m['test_ap']:.4f}" if np.isfinite(m['test_ap']) else "N/A"
        tag = " ←" if model == "GNN (Ours)" else ""
        print(f"  {model:<20} {a_str:>10} {p_str:>10}{tag}")

    # --- Task B 表格（含 Pretrain-Only）---
    print()
    print("=" * 60)
    print("Task B — 高风电场景重要节点识别")
    print("         预训练→微调 迁移学习改善")
    print("=" * 60)
    print(f"  {'Model':<22} {'Test AUC':>10} {'Test AP':>10} {'Improvement':>12}")
    print(f"  {'-'*55}")

    entries_b = dict(results_b)
    best_bl_ap = max(m["test_ap"] for m in entries_b.values() if np.isfinite(m["test_ap"]))

    for model, m in entries_b.items():
        a_str = f"{m['test_auc']:.4f}" if np.isfinite(m['test_auc']) else "N/A"
        p_str = f"{m['test_ap']:.4f}" if np.isfinite(m['test_ap']) else "N/A"
        print(f"  {model:<22} {a_str:>10} {p_str:>10}")

    # Pretrain-Only（零样本迁移）
    po_auc = gnn_pretrain_on_B["test_auc"]
    po_ap = gnn_pretrain_on_B["test_ap"]
    po_auc_s = f"{po_auc:.4f}" if np.isfinite(po_auc) else "N/A"
    po_ap_s = f"{po_ap:.4f}" if np.isfinite(po_ap) else "N/A"
    print(f"  {'→ GNN Pretrain-Only':<22} {po_auc_s:>10} {po_ap_s:>10}"
          f"  {'(zero-shot transfer)':>12}")

    # Finetuned（完整流程）
    ft_auc = gnn_finetune_taskB["test_auc"]
    ft_ap = gnn_finetune_taskB["test_ap"]
    ft_auc_s = f"{ft_auc:.4f}" if np.isfinite(ft_auc) else "N/A"
    ft_ap_s = f"{ft_ap:.4f}" if np.isfinite(ft_ap) else "N/A"
    print(f"  {'→→ GNN Finetuned':<22} {ft_auc_s:>10} {ft_ap_s:>10}"
          f"  {'(pretrain+finetune)':>12}")

    print(f"\n  Best Baseline AP: {best_bl_ap:.4f}")
    if np.isfinite(po_ap):
        print(f"  Pretrain-Only AP: {po_ap:.4f} "
              f"({'above' if po_ap > best_bl_ap else 'below'} best baseline)")
    if np.isfinite(ft_ap):
        gain_from_pretrain = ft_ap - po_ap if np.isfinite(po_ap) else 0
        print(f"  Finetuned AP:     {ft_ap:.4f} "
              f"(+{gain_from_pretrain:.3f} from pretrain-only)")

    # 6. 绘图
    print(f"\n绘制对比图...")
    plot_pretrain_finetune_progression(
        results_b, gnn_pretrain_on_B, gnn_finetune_taskB,
        OUT_DIR / "task_b_pretrain_finetune_progression.png",
    )

    # 保存 JSON
    comparison = {
        "Task A (Pretrain)": {**results_a, "GNN": gnn_pretrain_taskA},
        "Task B — Baselines": results_b,
        "Task B — GNN Pretrain-Only": gnn_pretrain_on_B,
        "Task B — GNN Finetuned": gnn_finetune_taskB,
    }
    with open(OUT_DIR / "baseline_comparison_v3_results.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    print(f"\n所有结果已保存至: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
