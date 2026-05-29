import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


# =============================
# Utilities
# =============================

def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def safe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def top_existing_columns(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    return [c for c in candidates if c in df.columns]


# =============================
# Load data
# =============================

def load_results(gnn_dir: Path, data_dir: Optional[Path] = None):
    node_base = read_csv_required(gnn_dir / "node_importance_base.csv")
    node_wind = read_csv_required(gnn_dir / "node_importance_de_high_wind.csv")
    country = read_csv_required(gnn_dir / "country_spillover_effects.csv")

    metrics = {}
    metrics_path = gnn_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    edges = None
    nodes = None
    if data_dir is not None:
        nodes_path = data_dir / "nodes.csv"
        edges_path = data_dir / "edges.csv"
        if nodes_path.exists():
            nodes = pd.read_csv(nodes_path)
        if edges_path.exists():
            edges = pd.read_csv(edges_path)

    return node_base, node_wind, country, metrics, nodes, edges


# =============================
# Plot functions
# =============================

def plot_metrics(metrics: dict, out_dir: Path) -> None:
    if not metrics:
        return

    rows = []
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and np.isfinite(v):
            rows.append((k, float(v)))
    if not rows:
        return

    df = pd.DataFrame(rows, columns=["metric", "value"])
    metric_order = [
        "pretrain_val_auc", "pretrain_test_auc", "pretrain_val_ap", "pretrain_test_ap",
        "finetune_val_auc", "finetune_test_auc", "finetune_val_ap", "finetune_test_ap",
    ]
    df = df[df["metric"].isin(metric_order)].copy()
    if df.empty:
        return
    df["metric"] = pd.Categorical(df["metric"], categories=metric_order, ordered=True)
    df = df.sort_values("metric")

    plt.figure(figsize=(10, 5))
    plt.bar(df["metric"].astype(str), df["value"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("GNN validation/test metrics")
    savefig(out_dir / "01_gnn_metrics.png")


def plot_country_spillover(country: pd.DataFrame, out_dir: Path) -> None:
    if country.empty:
        return

    country = safe_numeric(
        country,
        [
            "spillover_index", "mean_price_change", "mean_vulnerability_change",
            "mean_net_injection_change", "mean_gnn_importance", "important_node_share",
            "max_gnn_importance",
        ],
    )

    # 1. Spillover index ranking
    top = country.sort_values("spillover_index", ascending=False).head(15).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top["country"].astype(str), top["spillover_index"])
    plt.xlabel("Spillover index")
    plt.ylabel("Country")
    plt.title("Top countries affected by German high-VRES scenario")
    savefig(out_dir / "02_country_spillover_index_top15.png")

    # 2. Price-risk asymmetry
    if {"mean_price_change", "mean_vulnerability_change"}.issubset(country.columns):
        plt.figure(figsize=(8, 6))
        plt.scatter(country["mean_price_change"], country["mean_vulnerability_change"])
        for _, r in country.iterrows():
            plt.annotate(str(r["country"]), (r["mean_price_change"], r["mean_vulnerability_change"]), fontsize=8)
        plt.axvline(0, linewidth=1)
        plt.axhline(0, linewidth=1)
        plt.xlabel("Mean LMP change: high-VRES minus base")
        plt.ylabel("Mean vulnerability change: high-VRES minus base")
        plt.title("Price-risk asymmetry by country")
        savefig(out_dir / "03_country_price_risk_asymmetry.png")

    # 3. Country multi-metric heatmap-like image
    cols = top_existing_columns(
        country,
        ["mean_price_change", "mean_vulnerability_change", "mean_net_injection_change", "mean_gnn_importance", "important_node_share"],
    )
    if cols:
        heat = country.sort_values("spillover_index", ascending=False).head(15).set_index("country")[cols]
        normalized = heat.copy()
        for c in cols:
            s = normalized[c].astype(float)
            denom = s.std() if s.std() > 1e-12 else 1.0
            normalized[c] = (s - s.mean()) / denom

        plt.figure(figsize=(10, 7))
        im = plt.imshow(normalized.values, aspect="auto")
        plt.colorbar(im, label="z-score within selected countries")
        plt.yticks(np.arange(len(normalized.index)), normalized.index.astype(str))
        plt.xticks(np.arange(len(cols)), cols, rotation=45, ha="right")
        plt.title("Country spillover profile, normalized")
        savefig(out_dir / "04_country_spillover_profile_heatmap.png")


def prepare_node_shift(node_base: pd.DataFrame, node_wind: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["node_id", "gnn_importance"]
    for lbl in ["label_physics_aware_important", "label_graph_critical", "label_general_important"]:
        if lbl in node_base.columns:
            base_cols.append(lbl)
            break
    base = node_base[base_cols].copy().rename(columns={"gnn_importance": "base_gnn_importance"})

    wind = node_wind.copy().rename(columns={"gnn_importance": "scenario_gnn_importance"})
    merged = wind.merge(base, on="node_id", how="left")
    merged["importance_shift"] = merged["scenario_gnn_importance"] - merged["base_gnn_importance"]

    numeric_cols = [
        "scenario_gnn_importance", "base_gnn_importance", "importance_shift",
        "delta_price_mean", "delta_price_p95", "delta_price_tail",
        "delta_vulnerability_mean", "delta_vulnerability_p95", "delta_vulnerability_tail",
        "delta_p_mean", "raw_scenario_score", "x", "y",
    ]
    return safe_numeric(merged, numeric_cols)


def plot_node_importance(node_shift: pd.DataFrame, out_dir: Path) -> None:
    if node_shift.empty:
        return

    # 1. Base vs scenario importance
    plt.figure(figsize=(7, 7))
    plt.scatter(node_shift["base_gnn_importance"], node_shift["scenario_gnn_importance"], alpha=0.75)
    lo = float(np.nanmin([node_shift["base_gnn_importance"].min(), node_shift["scenario_gnn_importance"].min()]))
    hi = float(np.nanmax([node_shift["base_gnn_importance"].max(), node_shift["scenario_gnn_importance"].max()]))
    plt.plot([lo, hi], [lo, hi], linewidth=1)
    plt.xlabel("Base GNN importance")
    plt.ylabel("Scenario GNN importance")
    plt.title("Node importance shift after German high-VRES scenario")
    savefig(out_dir / "05_base_vs_scenario_node_importance.png")

    # 2. Distribution of importance shift
    plt.figure(figsize=(8, 5))
    plt.hist(node_shift["importance_shift"].dropna(), bins=40)
    plt.axvline(0, linewidth=1)
    plt.xlabel("Scenario importance - base importance")
    plt.ylabel("Node count")
    plt.title("Distribution of GNN importance shifts")
    savefig(out_dir / "06_importance_shift_distribution.png")

    # 3. Top importance shifts
    top = node_shift.sort_values("importance_shift", ascending=False).head(20).iloc[::-1]
    labels = top["node_id"].astype(str)
    if "region" in top.columns:
        labels = labels + " (" + top["region"].astype(str) + ")"

    plt.figure(figsize=(10, 8))
    plt.barh(labels, top["importance_shift"])
    plt.xlabel("Importance shift")
    plt.title("Top nodes becoming scenario-important")
    savefig(out_dir / "07_top_nodes_importance_shift.png")

    # 4. Delta price vs delta vulnerability, colored by scenario importance via colorbar
    if {"delta_price_mean", "delta_vulnerability_mean"}.issubset(node_shift.columns):
        plt.figure(figsize=(8, 6))
        sc = plt.scatter(
            node_shift["delta_price_mean"],
            node_shift["delta_vulnerability_mean"],
            c=node_shift["scenario_gnn_importance"],
            alpha=0.8,
        )
        plt.colorbar(sc, label="Scenario GNN importance")
        plt.axvline(0, linewidth=1)
        plt.axhline(0, linewidth=1)
        plt.xlabel("Node Δ price mean")
        plt.ylabel("Node Δ vulnerability mean")
        plt.title("Scenario-important nodes in price-risk space")
        savefig(out_dir / "08_node_price_risk_importance.png")


def plot_spatial_maps(node_shift: pd.DataFrame, out_dir: Path) -> None:
    required = {"x", "y"}
    if not required.issubset(node_shift.columns):
        return

    spatial_cols = [
        ("scenario_gnn_importance", "Scenario GNN importance", "09_spatial_scenario_gnn_importance.png", 300),
        ("importance_shift", "Importance shift", "10_spatial_importance_shift.png", 900),
        ("delta_price_mean", "Mean Δ LMP", "11_spatial_delta_lmp.png", 25),
        ("delta_vulnerability_mean", "Mean Δ vulnerability", "12_spatial_delta_vulnerability.png", 500),
    ]

    for col, title, fname, size_scale in spatial_cols:
        if col not in node_shift.columns:
            continue
        vals = pd.to_numeric(node_shift[col], errors="coerce").fillna(0.0)
        sizes = 20 + size_scale * np.abs(vals)
        sizes = np.clip(sizes, 20, 800)
        plt.figure(figsize=(8, 7))
        sc = plt.scatter(node_shift["x"], node_shift["y"], c=vals, s=sizes, alpha=0.82)
        plt.colorbar(sc, label=title)
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title(title)
        savefig(out_dir / fname)


def plot_network_graph(node_shift: pd.DataFrame, edges: Optional[pd.DataFrame], out_dir: Path) -> None:
    if edges is None or edges.empty:
        return
    if not {"source", "target"}.issubset(edges.columns):
        return

    has_xy = {"x", "y"}.issubset(node_shift.columns)
    g = nx.Graph()
    for _, r in node_shift.iterrows():
        g.add_node(r["node_id"])
    for _, e in edges.iterrows():
        if e["source"] in g and e["target"] in g:
            g.add_edge(e["source"], e["target"])

    if g.number_of_nodes() == 0 or g.number_of_edges() == 0:
        return

    if has_xy:
        pos = {r["node_id"]: (float(r["x"]), float(r["y"])) for _, r in node_shift.iterrows()}
    else:
        pos = nx.spring_layout(g, seed=42)

    imp = node_shift.set_index("node_id")["scenario_gnn_importance"].reindex(list(g.nodes())).fillna(0.0)
    sizes = 30 + 300 * imp.values

    plt.figure(figsize=(10, 8))
    nx.draw_networkx_edges(g, pos, alpha=0.18, width=0.6)
    nodes_draw = nx.draw_networkx_nodes(g, pos, node_size=sizes, node_color=imp.values, alpha=0.88)
    plt.colorbar(nodes_draw, label="Scenario GNN importance")
    plt.title("Grid graph colored by scenario importance")
    plt.axis("off")
    savefig(out_dir / "13_network_scenario_importance.png")


def plot_baseline_comparison(gnn_dir: Path, out_dir: Path) -> None:
    """如果存在 baseline 对比结果，则绘制补充图表。"""
    baseline_json = None
    for candidate in ["baseline_comparison_v3_results.json",
                       "baseline_comparison_v2_results.json"]:
        p = gnn_dir / "baseline_comparison" / candidate
        if p.exists():
            baseline_json = p
            break
    if baseline_json is None:
        return

    with open(baseline_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ── Task A ──
    # Key may be "Task A (Pretrain)" or similar
    task_a_key = None
    for k in data:
        if "Task A" in k or "Pretrain" in k:
            task_a_key = k
            break
    if task_a_key:
        task_a = data[task_a_key]
        models = list(task_a.keys())
        aps = [task_a[m]["test_ap"] for m in models]
        aucs = [task_a[m]["test_auc"] for m in models]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        colors = ["#e74c3c" if "GNN" in m else "#95a5a6" for m in models]

        x = np.arange(len(models))
        ax1.bar(x, aucs, 0.5, color=colors, edgecolor="white")
        ax1.set_xticks(x); ax1.set_xticklabels(models, rotation=30, ha="right")
        ax1.set_ylabel("Test AUC"); ax1.set_title("Task A — Test AUC")
        ax1.set_ylim(0.0, 1.1)
        for i, v in enumerate(aucs):
            if np.isfinite(v):
                ax1.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")

        ax2.bar(x, aps, 0.5, color=colors, edgecolor="white")
        ax2.set_xticks(x); ax2.set_xticklabels(models, rotation=30, ha="right")
        ax2.set_ylabel("Test AP"); ax2.set_title("Task A — Test AP")
        ax2.set_ylim(0.0, 1.1)
        for i, v in enumerate(aps):
            if np.isfinite(v):
                ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")

        plt.suptitle("Baseline Comparison — Task A (Pretrain)", fontsize=13, fontweight="bold")
        savefig(out_dir / "14_baseline_task_a.png")

    # ── Task B: baselines + pretrain-only + finetuned ──
    bl_key = None; po_key = None; ft_key = None
    for k in data:
        if "Baseline" in k and "Task B" in k:
            bl_key = k
        elif "Pretrain-Only" in k:
            po_key = k
        elif "Finetuned" in k:
            ft_key = k

    if bl_key and ft_key:
        bl_data = data[bl_key]
        po_data = data.get(po_key, {}) if po_key else {}
        ft_data = data[ft_key]

        categories = list(bl_data.keys()) + ["GNN\nPretrain-Only", "GNN\nFinetuned"]
        test_aucs = [bl_data[m]["test_auc"] for m in bl_data]
        test_aucs += [po_data.get("test_auc", float("nan")), ft_data.get("test_auc", float("nan"))]
        test_aps = [bl_data[m]["test_ap"] for m in bl_data]
        test_aps += [po_data.get("test_ap", float("nan")), ft_data.get("test_ap", float("nan"))]

        colors = ["#95a5a6"] * len(bl_data) + ["#f39c12", "#e74c3c"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
        x = np.arange(len(categories))

        ax1.bar(x, test_aucs, 0.55, color=colors, edgecolor="white")
        ax1.set_xticks(x); ax1.set_xticklabels(categories, fontsize=9)
        ax1.set_ylabel("Test AUC"); ax1.set_title("Task B — Test AUC")
        ax1.set_ylim(0.2, 1.02)
        for i, v in enumerate(test_aucs):
            if np.isfinite(v):
                ax1.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")

        ax2.bar(x, test_aps, 0.55, color=colors, edgecolor="white")
        ax2.set_xticks(x); ax2.set_xticklabels(categories, fontsize=9)
        ax2.set_ylabel("Test AP"); ax2.set_title("Task B — Test AP")
        ap_max = max(v for v in test_aps if np.isfinite(v))
        ax2.set_ylim(0.0, min(1.0, ap_max + 0.15))
        for i, v in enumerate(test_aps):
            if np.isfinite(v):
                ax2.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")

        from matplotlib.patches import Patch
        legend = [
            Patch(facecolor="#95a5a6", label="Baselines (no pretraining)"),
            Patch(facecolor="#f39c12", label="GNN Pretrain-Only (zero-shot)"),
            Patch(facecolor="#e74c3c", label="GNN Finetuned (ours)"),
        ]
        fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=9, framealpha=0.9)
        plt.suptitle("Baseline Comparison — Task B: Pretrain → Finetune Progression",
                     fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0.08, 1, 0.95])
        savefig(out_dir / "15_baseline_task_b_progression.png")


def write_tables_and_summary(node_shift: pd.DataFrame, country: pd.DataFrame, metrics: dict, out_dir: Path) -> None:
    top_shift_cols = top_existing_columns(
        node_shift,
        [
            "node_id", "region", "type", "base_gnn_importance", "scenario_gnn_importance",
            "importance_shift", "delta_price_mean", "delta_vulnerability_mean", "delta_p_mean",
            "raw_scenario_score",
        ],
    )
    if top_shift_cols:
        node_shift.sort_values("importance_shift", ascending=False).head(50)[top_shift_cols].to_csv(
            out_dir / "top_nodes_by_importance_shift.csv", index=False
        )

    foreign = node_shift[node_shift.get("region", "") != "DE"].copy() if "region" in node_shift.columns else node_shift.copy()
    top_foreign_cols = top_existing_columns(
        foreign,
        [
            "node_id", "region", "type", "scenario_gnn_importance", "importance_shift",
            "delta_price_mean", "delta_vulnerability_mean", "delta_p_mean", "raw_scenario_score",
        ],
    )
    if top_foreign_cols:
        foreign.sort_values("scenario_gnn_importance", ascending=False).head(50)[top_foreign_cols].to_csv(
            out_dir / "top_foreign_spillover_nodes.csv", index=False
        )

    lines = []
    lines.append("GNN visualization summary")
    lines.append("=========================")
    lines.append("")
    lines.append(f"Total nodes: {len(node_shift)}")
    if "region" in node_shift.columns:
        lines.append(f"Countries/regions: {node_shift['region'].nunique()}")
    if not country.empty and "country" in country.columns:
        top_country = country.sort_values("spillover_index", ascending=False).head(5)
        lines.append("")
        lines.append("Top spillover countries:")
        for _, r in top_country.iterrows():
            lines.append(
                f"- {r['country']}: spillover_index={r.get('spillover_index', np.nan):.4f}, "
                f"mean_price_change={r.get('mean_price_change', np.nan):.4f}, "
                f"mean_vulnerability_change={r.get('mean_vulnerability_change', np.nan):.6f}"
            )
    if metrics:
        lines.append("")
        lines.append("Model metrics:")
        for k, v in metrics.items():
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("Generated figures are saved in this folder as PNG files.")
    (out_dir / "visualization_summary.txt").write_text("\n".join(lines), encoding="utf-8")


# =============================
# Main
# =============================

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize GNN spillover and node-importance results.")
    parser.add_argument("--gnn-dir", default="gnn_outputs_de_improved", help="Directory produced by 02_gnn_improved.py")
    parser.add_argument("--data-dir", default="outputs_de", help="Original data directory containing nodes.csv and edges.csv; optional")
    parser.add_argument("--out-dir", default=None, help="Visualization output directory. Defaults to <gnn-dir>/visualizations")
    args = parser.parse_args()

    gnn_dir = Path(args.gnn_dir)
    data_dir = Path(args.data_dir) if args.data_dir else None
    out_dir = Path(args.out_dir) if args.out_dir else gnn_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    node_base, node_wind, country, metrics, nodes, edges = load_results(gnn_dir, data_dir)
    node_shift = prepare_node_shift(node_base, node_wind)

    # Prefer x/y from original nodes.csv if GNN output lacks them.
    if nodes is not None and {"node_id", "x", "y"}.issubset(nodes.columns):
        for col in ["x", "y"]:
            if col not in node_shift.columns or node_shift[col].isna().all():
                node_shift = node_shift.merge(nodes[["node_id", col]], on="node_id", how="left")

    plot_metrics(metrics, out_dir)
    plot_country_spillover(country, out_dir)
    plot_node_importance(node_shift, out_dir)
    plot_spatial_maps(node_shift, out_dir)
    plot_network_graph(node_shift, edges, out_dir)
    plot_baseline_comparison(gnn_dir, out_dir)
    write_tables_and_summary(node_shift, country, metrics, out_dir)

    print("Visualization complete.")
    print(f"Figures and tables written to: {out_dir.resolve()}")
    print("Key files:")
    print("  02_country_spillover_index_top15.png")
    print("  03_country_price_risk_asymmetry.png")
    print("  07_top_nodes_importance_shift.png")
    print("  09_spatial_scenario_gnn_importance.png")
    print("  14_baseline_task_a.png")
    print("  15_baseline_task_b_progression.png")
    print("  top_nodes_by_importance_shift.csv")
    print("  top_foreign_spillover_nodes.csv")


if __name__ == "__main__":
    main()
