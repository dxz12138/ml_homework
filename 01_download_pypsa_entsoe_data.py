# -*- coding: utf-8 -*-
"""
PyPSA 0.26.0 兼容版：PyPSA 网络 + ENTSO-E 数据构建 GNN 数据集


输出文件：
- nodes.csv
- edges.csv
- timeseries_base.parquet
- timeseries_de_high_vres.parquet
- timeseries_base_clean.parquet
- timeseries_de_high_vres_clean.parquet
- timeseries_base_bad.parquet
- timeseries_de_high_vres_bad.parquet
- region_tech_base.parquet
- region_tech_de_high_vres.parquet
- scenario_diagnostics.csv
- scenario_delta_diagnostics.csv
"""

import os
import pickle
import shutil
import tempfile
import uuid
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import skew, kurtosis

import pypsa
from entsoe import EntsoePandasClient


# =========================== 配置参数 ===========================
NETWORK_FILE = "/work/home/acbmuh8wys/GNN/elec_s_128.nc"
API_KEY = "api key"

START_DATE = pd.Timestamp(2023, 1, 1, tz="UTC")
END_DATE = pd.Timestamp(2024, 12, 31, 23, 59, 59, tz="UTC")
SAMPLE_HOURS = [0,3,6,9,12,15,18,21]

RENEWABLE_TECHS = {"wind", "solar"}

TECH_CATEGORIES = {
    "coal": ["B10", "B11"],
    "gas": ["B12"],
    "nuclear": ["B13"],
    "hydro": ["B14", "B15"],
    "wind": ["B16"],
    "solar": ["B18"],
    "biomass": ["B17"],
    "other": ["B19", "B20"],
}

CACHE_DIR = "entsoe_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

NUM_PROCESSES = 6
LOAD_SCALE = 0.4
SOLVER_NAME = "cbc"
SOLVER_OPTIONS = {"threads": 1}

# 高成本切负荷机组
LOAD_SHEDDING_COST = 5000.0
LOAD_SHEDDING_P_NOM = 1e6

# 风光可用性软化
RENEWABLE_CF_FLOOR = 0.30
RENEWABLE_CF_MULTIPLIER = 5.0

# 负荷映射模式：推荐 scaled_to_network_base
# absolute_entsoe：直接使用 ENTSO-E 绝对负荷 MW
# scaled_to_network_base：只用 ENTSO-E 负荷时间形状，乘以网络原始基准负荷
LOAD_MAPPING_MODE = "scaled_to_network_base"

# 场景质量控制
MAX_ALLOWED_LOAD_SHED_MW = 1e-3
MAX_ALLOWED_LOAD_SHED_RATIO = 1e-6
LMP_ABNORMAL_THRESHOLD = LOAD_SHEDDING_COST * 0.95
BUILD_NODE_FEATURES_FROM_CLEAN_SCENARIOS = True

# =========================== 双场景反事实设置 ===========================
SCENARIOS = ["base", "de_high_vres"]

# 德国高风光反事实：只对 DE 的 wind / solar 生效
DE_WIND_MULTIPLIER = 2.0
DE_SOLAR_MULTIPLIER = 2.0

# 高风光场景中给德国风光一个负边际成本，鼓励 OPF 优先消纳新增风光；
# 不使用 p_min_pu = p_max_pu，避免 must-run 导致 infeasible。
DE_VRES_PRIORITY_COST = -50.0

# 是否在高风光场景中记录反事实可用出力
ADD_COUNTERFACTUAL_COLUMNS = True


# =========================== 映射表 ===========================
CARRIER_MAP = {
    "lignite": "coal",
    "coal": "coal",
    "ccgt": "gas",
    "ocgt": "gas",
    "gas": "gas",
    "offwind-ac": "wind",
    "offwind-dc": "wind",
    "onwind": "wind",
    "wind": "wind",
    "ror": "hydro",
    "hydro": "hydro",
    "solar": "solar",
    "biomass": "biomass",
    "nuclear": "nuclear",
    "oil": "other",
    "waste": "other",
    "geothermal": "other",
}

REGION_MAPPING = {
    "Germany": "DE",
    "France": "FR",
    "Italy": "IT",
    "Spain": "ES",
    "United Kingdom": "GB",
    "Netherlands": "NL",
    "Poland": "PL",
    "Sweden": "SE",
    "Norway": "NO",
    "Finland": "FI",
    "Austria": "AT",
    "Belgium": "BE",
    "Czech Republic": "CZ",
    "Denmark": "DK",
}


def map_carrier_to_tech(carrier_str):
    if not isinstance(carrier_str, str):
        return None

    carrier_lower = carrier_str.lower()

    if carrier_lower in CARRIER_MAP:
        return CARRIER_MAP[carrier_lower]
    if "coal" in carrier_lower or "lignite" in carrier_lower:
        return "coal"
    if "gas" in carrier_lower:
        return "gas"
    if "nuclear" in carrier_lower:
        return "nuclear"
    if "hydro" in carrier_lower or "ror" in carrier_lower:
        return "hydro"
    if "wind" in carrier_lower:
        return "wind"
    if "solar" in carrier_lower:
        return "solar"
    if "biomass" in carrier_lower:
        return "biomass"

    return "other"


def normalize_region(region):
    """
    将 PyPSA-Eur bus country/region 归一成 ENTSO-E 两位国家码。
    兼容 Germany、DE、DE0... 等写法。
    """
    if pd.isna(region):
        return "EU"

    region = str(region).strip()
    if region in REGION_MAPPING:
        return REGION_MAPPING[region]

    upper = region.upper()
    known_codes = {
        "DE", "FR", "IT", "ES", "GB", "NL", "PL", "SE", "NO", "FI",
        "AT", "BE", "CZ", "DK", "CH", "PT", "IE"
    }
    if len(upper) >= 2 and upper[:2] in known_codes:
        return upper[:2]

    return region


def is_germany_region(region):
    return normalize_region(region) == "DE"


# =========================== 网络基础信息 ===========================
def load_network():
    net = pypsa.Network(NETWORK_FILE)
    print(
        f"网络加载完成: {len(net.buses)} buses, "
        f"{len(net.lines)} lines, {len(net.transformers)} transformers, "
        f"{len(net.generators)} generators, {len(net.loads)} loads"
    )
    return net


def get_network_base_load_by_load(net):
    """
    提取每个 load 的网络基准负荷。

    很多 PyPSA-Eur 网络中：
    - net.loads.p_set 可能全 0 或很小；
    - 真正负荷时间序列在 net.loads_t.p_set。

    优先级：
    1. 如果 loads_t.p_set 存在且非零，用各 load 的时间均值；
    2. 否则用 net.loads.p_set；
    3. 若仍为空，返回 0。
    """
    base = pd.Series(0.0, index=net.loads.index, dtype=float)

    if hasattr(net, "loads_t") and hasattr(net.loads_t, "p_set"):
        df = net.loads_t.p_set
        if isinstance(df, pd.DataFrame) and not df.empty:
            valid_cols = [c for c in net.loads.index if c in df.columns]
            if valid_cols:
                ts_mean = df[valid_cols].mean(axis=0).reindex(net.loads.index).fillna(0.0)
                if float(ts_mean.abs().sum()) > 1e-6:
                    return ts_mean.astype(float)

    if "p_set" in net.loads.columns:
        static_p = net.loads["p_set"].reindex(net.loads.index).fillna(0.0).astype(float)
        if float(static_p.abs().sum()) > 1e-6:
            return static_p

    return base


def get_nodes_and_edges(net):
    dominant = {}

    for bus in net.buses.index:
        gens = net.generators[net.generators.bus == bus]
        if len(gens) == 0:
            continue

        tech_cap = defaultdict(float)
        for _, gen in gens.iterrows():
            tech = map_carrier_to_tech(gen.get("carrier", ""))
            if tech:
                tech_cap[tech] += float(gen.get("p_nom", 0.0))

        if tech_cap:
            dominant[bus] = max(tech_cap.items(), key=lambda x: x[1])[0]

    gen_cap = net.generators.groupby("bus")["p_nom"].sum() if len(net.generators) else pd.Series(dtype=float)
    base_load_by_load = get_network_base_load_by_load(net)
    load_base_by_bus = base_load_by_load.groupby(net.loads["bus"]).sum() if len(net.loads) else pd.Series(dtype=float)

    nodes = []
    for bus_id, row in net.buses.iterrows():
        dc = dominant.get(bus_id)

        if dc:
            ntype = f"gen_{dc}" if dc in {"coal", "gas", "nuclear", "hydro", "wind", "solar", "biomass"} else "gen_other"
        elif bus_id in load_base_by_bus.index and abs(load_base_by_bus[bus_id]) > 1e-9:
            ntype = "load"
        else:
            ntype = "hub"

        region = normalize_region(row.get("country", "EU"))
        cap = float(gen_cap.get(bus_id, 0.0)) if "gen" in ntype else -abs(float(load_base_by_bus.get(bus_id, 0.0)))

        nodes.append(
            {
                "node_id": bus_id,
                "type": ntype,
                "region": region,
                "capacity_MW": cap,
                "x": float(row.get("x", 0.0)),
                "y": float(row.get("y", 0.0)),
                "dominant_carrier": dc or "",
            }
        )

    nodes_df = pd.DataFrame(nodes)

    edges = set()
    for _, line in net.lines.iterrows():
        edges.add((line.bus0, line.bus1))
    for _, trafo in net.transformers.iterrows():
        edges.add((trafo.bus0, trafo.bus1))

    edges_df = pd.DataFrame(list(edges), columns=["source", "target"])
    return nodes_df, edges_df


# =========================== 网络清理 ===========================
def ensure_slack_bus(net):
    if "control" not in net.buses.columns:
        net.buses["control"] = "PQ"

    if (net.buses["control"] == "Slack").sum() == 0:
        if len(net.generators) > 0:
            first_gen_bus = net.generators.iloc[0]["bus"]
            net.buses.loc[first_gen_bus, "control"] = "Slack"
            print(f"自动设置 {first_gen_bus} 为 Slack 母线")
        elif len(net.buses) > 0:
            first_bus = net.buses.index[0]
            net.buses.loc[first_bus, "control"] = "Slack"
            print(f"无发电机，自动设置 {first_bus} 为 Slack 母线")


def remove_unused_components(net):
    if hasattr(net, "storage_units") and len(net.storage_units) > 0:
        net.mremove("StorageUnit", net.storage_units.index)
    if hasattr(net, "links") and len(net.links) > 0:
        net.mremove("Link", net.links.index)


def sanitize_network_static(net):
    ensure_slack_bus(net)

    if len(net.lines) > 0:
        net.lines["x"] = net.lines["x"].fillna(0.0).clip(lower=1e-6)
        net.lines["s_nom"] = net.lines["s_nom"].fillna(0.0)

    if len(net.transformers) > 0:
        net.transformers["x"] = net.transformers["x"].fillna(0.0).clip(lower=1e-6)
        if "s_nom" in net.transformers.columns:
            net.transformers["s_nom"] = net.transformers["s_nom"].fillna(0.0)

    if len(net.generators) > 0:
        net.generators["p_nom"] = net.generators["p_nom"].fillna(0.0)
        net.generators["marginal_cost"] = net.generators["marginal_cost"].fillna(0.01)
        net.generators["p_nom_extendable"] = False
        if "carrier" not in net.generators.columns:
            net.generators["carrier"] = "other"
        net.generators["carrier"] = net.generators["carrier"].fillna("other")

    if len(net.loads) > 0:
        if "p_set" not in net.loads.columns:
            net.loads["p_set"] = 0.0
        net.loads["p_set"] = net.loads["p_set"].fillna(0.0)


def add_load_shedding_generators(net):
    existing = set(net.generators.index)

    for bus in net.buses.index:
        gen_name = f"load_shed_{bus}"
        if gen_name in existing:
            continue

        net.add(
            "Generator",
            gen_name,
            bus=bus,
            p_nom=LOAD_SHEDDING_P_NOM,
            marginal_cost=LOAD_SHEDDING_COST,
            carrier="load_shedding",
            p_max_pu=1.0,
            p_min_pu=0.0,
            p_nom_extendable=False,
        )


# =========================== PTDF 与静态数据 ===========================
def compute_ptdf_manually(net):
    buses = net.buses.index
    n_bus = len(buses)
    bus_idx = {bus: i for i, bus in enumerate(buses)}

    B = np.zeros((n_bus, n_bus), dtype=np.float32)
    branches_info = []

    for line in net.lines.itertuples():
        i, j = bus_idx[line.bus0], bus_idx[line.bus1]
        x = max(float(line.x), 1e-9)
        susc = np.float32(1.0 / x)
        B[i, i] += susc
        B[j, j] += susc
        B[i, j] -= susc
        B[j, i] -= susc
        branches_info.append((i, j, susc))

    for trafo in net.transformers.itertuples():
        i, j = bus_idx[trafo.bus0], bus_idx[trafo.bus1]
        x = max(float(trafo.x), 1e-9)
        susc = np.float32(1.0 / x)
        B[i, i] += susc
        B[j, j] += susc
        B[i, j] -= susc
        B[j, i] -= susc
        branches_info.append((i, j, susc))

    slack_candidates = net.buses[net.buses["control"] == "Slack"].index
    slack_bus = slack_candidates[0] if len(slack_candidates) else buses[0]

    slack_idx = bus_idx[slack_bus]
    reduced_idx = [i for i in range(n_bus) if i != slack_idx]

    if len(reduced_idx) == 0:
        return np.zeros((len(branches_info), n_bus), dtype=np.float32)

    B_reduced = B[np.ix_(reduced_idx, reduced_idx)]
    B_inv = np.linalg.pinv(B_reduced).astype(np.float32)

    E = np.zeros((n_bus, len(reduced_idx)), dtype=np.float32)
    for new, old in enumerate(reduced_idx):
        E[old, new] = 1.0

    S = E @ B_inv @ E.T

    ptdf = np.zeros((len(branches_info), n_bus), dtype=np.float32)
    for li, (i, j, susc) in enumerate(branches_info):
        ptdf[li, :] = susc * (S[i, :] - S[j, :])

    return ptdf


def precompute_static_data(net, nodes_df):
    sanitize_network_static(net)

    node_region = dict(zip(nodes_df["node_id"], nodes_df["region"]))

    region_installed = {tech: defaultdict(float) for tech in TECH_CATEGORIES}
    region_tech_gens = {tech: defaultdict(list) for tech in TECH_CATEGORIES}

    for gen_name, gen in net.generators.iterrows():
        carrier = gen.get("carrier", "")
        if carrier == "load_shedding":
            continue

        bus = gen["bus"]
        reg = node_region.get(bus, "EU")
        tech = map_carrier_to_tech(carrier)
        p_nom = float(gen.get("p_nom", 0.0))

        if tech in region_installed:
            region_installed[tech][reg] += p_nom
            region_tech_gens[tech][reg].append((gen_name, p_nom))

    base_load_by_load = get_network_base_load_by_load(net)
    region_base_load = defaultdict(float)
    load_base_by_name = {}
    for load_name, load in net.loads.iterrows():
        reg = node_region.get(load["bus"], "EU")
        val = float(base_load_by_load.get(load_name, 0.0))
        region_base_load[reg] += val
        load_base_by_name[load_name] = val

    total_base_load = sum(region_base_load.values())
    print(f"网络基准负荷总和: {total_base_load:.2f} MW")
    if total_base_load <= 1e-6:
        print("[WARN] 网络基准负荷为 0。scaled_to_network_base 模式会产生全 0 负荷。请检查 net.loads_t.p_set 或 net.loads.p_set。")

    ptdf = compute_ptdf_manually(net)
    print(f"PTDF计算完成，形状 {ptdf.shape}")

    branch_caps = []
    if len(net.lines) > 0:
        line_s_nom = net.lines["s_nom"].values.astype(np.float32)
        line_s_nom[line_s_nom <= 0] = 1e6
        branch_caps.extend(list(line_s_nom))

    if len(net.transformers) > 0:
        if "s_nom" in net.transformers.columns:
            trafo_s_nom = net.transformers["s_nom"].values.astype(np.float32)
            trafo_s_nom[trafo_s_nom <= 0] = 1e6
        else:
            trafo_s_nom = np.full(len(net.transformers), 1e6, dtype=np.float32)
        branch_caps.extend(list(trafo_s_nom))

    branch_s_nom = np.array(branch_caps, dtype=np.float32)

    return node_region, region_installed, region_base_load, load_base_by_name, ptdf, branch_s_nom, region_tech_gens


# =========================== ENTSO-E 数据 ===========================
def download_country_data(client, country, start, end):
    if start.tz is None:
        start = pd.Timestamp(start, tz="UTC")
    if end.tz is None:
        end = pd.Timestamp(end, tz="UTC")

    cache_file = os.path.join(CACHE_DIR, f"{country}_{start.date()}_{end.date()}.pkl")
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            cached = pickle.load(f)
        if "load_mean" not in cached:
            load_series = cached.get("load")
            cached["load_mean"] = float(load_series.mean()) if load_series is not None and len(load_series) > 0 else np.nan
        return cached

    result = {}

    try:
        load = client.query_load(country, start=start, end=end)
        if isinstance(load, pd.DataFrame):
            load = load.iloc[:, 0] if load.shape[1] > 0 else pd.Series(dtype=float)
        if hasattr(load, "tz_convert"):
            load = load.tz_convert("UTC")
        load = load.resample("1H").mean().interpolate(limit=3).ffill()
        result["load"] = load
        result["load_mean"] = float(load.mean()) if load is not None and len(load) > 0 else np.nan
    except Exception as e:
        print(f"负荷下载失败 {country}: {e}")
        result["load"] = None
        result["load_mean"] = np.nan

    for tech, psr_codes in TECH_CATEGORIES.items():
        total = None

        for psr in psr_codes:
            try:
                data = client.query_generation(country, start=start, end=end, psr_type=psr)
                if data is None:
                    continue

                if isinstance(data, pd.DataFrame):
                    cols = [
                        c
                        for c in data.columns
                        if "Actual Aggregated" in str(c) or "Actual generation" in str(c)
                    ]
                    if cols:
                        data = data[cols].sum(axis=1)
                    elif data.shape[1] > 0:
                        data = data.iloc[:, 0]
                    else:
                        continue

                if hasattr(data, "tz_convert"):
                    data = data.tz_convert("UTC")

                data = data.resample("1H").mean().interpolate(limit=3).ffill()

                if total is None:
                    total = data
                else:
                    total = total.add(data, fill_value=0)
            except Exception:
                continue

        result[tech] = total

    with open(cache_file, "wb") as f:
        pickle.dump(result, f)

    return result


def download_all_tech_data(countries, start, end):
    if not API_KEY:
        raise RuntimeError("请先设置环境变量 ENTSOE_API_KEY，例如：export ENTSOE_API_KEY='你的key'")
    client = EntsoePandasClient(api_key=API_KEY)
    all_data = {}

    for country in tqdm(countries, desc="下载 ENTSO-E 数据"):
        all_data[country] = download_country_data(client, country, start, end)

    return all_data


def get_daily_timestamps(start, end, sample_hours):
    if start.tz is None:
        start = pd.Timestamp(start, tz="UTC")
    if end.tz is None:
        end = pd.Timestamp(end, tz="UTC")

    date_range = pd.date_range(start=start, end=end, freq="D", tz="UTC")
    timestamps = []

    for date in date_range:
        for hour in sample_hours:
            ts = pd.Timestamp(datetime(date.year, date.month, date.day, hour), tz="UTC")
            if start <= ts <= end:
                timestamps.append(ts)

    return sorted(set(timestamps))


def extract_region_tech_at_timestamp(country_data_all, ts):
    region_tech_gen = {}

    for reg, data in country_data_all.items():
        if data is None:
            continue

        tech_gen = {}

        for tech in TECH_CATEGORIES:
            series = data.get(tech)
            val = 0.0

            if series is not None and not series.empty:
                if series.index.tz is None:
                    series = series.tz_localize("UTC")
                matched = series.reindex([ts], method="nearest", tolerance=pd.Timedelta("30min"))
                if len(matched) > 0 and not pd.isna(matched.iloc[0]):
                    val = float(matched.iloc[0])

            tech_gen[tech] = val

        load_series = data.get("load")
        load_val = 0.0
        load_mean = data.get("load_mean", np.nan)

        if load_series is not None and not load_series.empty:
            if load_series.index.tz is None:
                load_series = load_series.tz_localize("UTC")
            matched_load = load_series.reindex([ts], method="nearest", tolerance=pd.Timedelta("30min"))
            if len(matched_load) > 0 and not pd.isna(matched_load.iloc[0]):
                load_val = float(matched_load.iloc[0])

        if not np.isfinite(load_mean) or load_mean <= 0:
            load_mean = float(load_series.mean()) if load_series is not None and not load_series.empty else np.nan

        load_shape_ratio = load_val / load_mean if np.isfinite(load_mean) and load_mean > 0 else 1.0

        tech_gen["load"] = load_val
        tech_gen["load_mean"] = load_mean
        tech_gen["load_shape_ratio"] = load_shape_ratio
        region_tech_gen[reg] = tech_gen

    return region_tech_gen


# =========================== 单时刻模拟 ===========================
_GLOBAL_BASE_NET = None


def init_worker(network_file):
    global _GLOBAL_BASE_NET

    _GLOBAL_BASE_NET = pypsa.Network(network_file)
    remove_unused_components(_GLOBAL_BASE_NET)
    sanitize_network_static(_GLOBAL_BASE_NET)
    add_load_shedding_generators(_GLOBAL_BASE_NET)

    print(f"Worker {os.getpid()}: 网络加载、清理、load shedding 添加完成")


def reindex_time_dependent_tables(net, ts):
    """
    PyPSA 0.26.0 安全初始化单时刻时间序列表。
    不直接依赖原始 snapshots；先 set_snapshots，再 reindex 对齐。
    """
    net.set_snapshots(pd.Index([ts]))

    net.loads_t.p_set = net.loads_t.p_set.reindex(index=net.snapshots, columns=net.loads.index, fill_value=0.0)
    net.generators_t.p_max_pu = net.generators_t.p_max_pu.reindex(index=net.snapshots, columns=net.generators.index, fill_value=1.0)
    net.generators_t.p_min_pu = net.generators_t.p_min_pu.reindex(index=net.snapshots, columns=net.generators.index, fill_value=0.0)

    net.loads_t.p_set.loc[ts, :] = 0.0
    net.generators_t.p_max_pu.loc[ts, :] = 1.0
    net.generators_t.p_min_pu.loc[ts, :] = 0.0

    zero_cap_gens = net.generators.index[net.generators["p_nom"] <= 0]
    if len(zero_cap_gens) > 0:
        net.generators_t.p_max_pu.loc[ts, zero_cap_gens] = 0.0


def apply_load_profile(net, ts, node_region, region_base_load, load_base_by_name, region_tech_gen):
    net.loads_t.p_set.loc[ts, :] = 0.0

    for load_name, load in net.loads.iterrows():
        bus = load["bus"]
        reg = node_region.get(bus, "EU")
        base_load_at_load = float(load_base_by_name.get(load_name, 0.0))
        base_total_region = float(region_base_load.get(reg, 0.0))

        if LOAD_MAPPING_MODE == "scaled_to_network_base":
            shape_ratio = region_tech_gen.get(reg, {}).get("load_shape_ratio", 1.0)
            if not np.isfinite(shape_ratio) or shape_ratio <= 0:
                shape_ratio = 1.0

            net.loads_t.p_set.loc[ts, load_name] = (
                base_load_at_load * shape_ratio * LOAD_SCALE
            )

        elif LOAD_MAPPING_MODE == "absolute_entsoe":
            total_load = region_tech_gen.get(reg, {}).get("load", 0.0)
            if total_load <= 0:
                continue

            if base_total_region > 0:
                share = base_load_at_load / base_total_region
                net.loads_t.p_set.loc[ts, load_name] = total_load * share * LOAD_SCALE
            else:
                loads_in_region = net.loads.index[net.loads["bus"].map(node_region).fillna("EU") == reg]
                n_loads = len(loads_in_region)
                if n_loads > 0:
                    net.loads_t.p_set.loc[ts, load_name] = total_load / n_loads * LOAD_SCALE

        else:
            raise ValueError(f"未知 LOAD_MAPPING_MODE: {LOAD_MAPPING_MODE}")


def apply_renewable_availability(net, ts, region_tech_gen, region_tech_gens, scenario):
    """
    设置风光 p_max_pu。

    base：
    - 使用 ENTSO-E 实际风光出力 / 网络装机容量得到 raw_cf；
    - 通过 RENEWABLE_CF_MULTIPLIER 和 RENEWABLE_CF_FLOOR 做软化。

    de_high_vres：
    - 仅对德国 wind / solar 在 base cf_soft 基础上乘以反事实倍数；
    - 同时把德国 wind / solar 边际成本设为负值，鼓励 OPF 优先消纳；
    - 不设置 p_min_pu，避免 must-run infeasible。
    """
    missing_stats = defaultdict(float)

    for tech in RENEWABLE_TECHS:
        for reg, values in region_tech_gen.items():
            actual_generation = values.get(tech, 0.0)
            if actual_generation <= 0:
                continue

            gens_list = region_tech_gens.get(tech, {}).get(reg, [])
            if not gens_list:
                missing_stats[(reg, tech)] += actual_generation
                continue

            total_cap = sum(float(p_nom) for _, p_nom in gens_list)
            if total_cap <= 0:
                missing_stats[(reg, tech)] += actual_generation
                continue

            raw_cf = actual_generation / total_cap
            cf_soft_base = np.clip(raw_cf * RENEWABLE_CF_MULTIPLIER, RENEWABLE_CF_FLOOR, 1.0)
            cf_soft = float(cf_soft_base)

            multiplier = 1.0
            if scenario == "de_high_vres" and is_germany_region(reg):
                if tech == "wind":
                    multiplier = DE_WIND_MULTIPLIER
                elif tech == "solar":
                    multiplier = DE_SOLAR_MULTIPLIER

            cf_counterfactual = float(np.clip(cf_soft_base * multiplier, 0.0, 1.0))

            for gen_name, _ in gens_list:
                if gen_name in net.generators.index:
                    net.generators_t.p_max_pu.loc[ts, gen_name] = cf_counterfactual

                    if scenario == "de_high_vres" and is_germany_region(reg) and tech in {"wind", "solar"}:
                        net.generators.loc[gen_name, "marginal_cost"] = DE_VRES_PRIORITY_COST

            if ADD_COUNTERFACTUAL_COLUMNS and scenario == "de_high_vres" and is_germany_region(reg):
                values[f"{tech}_base_cf_soft"] = float(cf_soft_base)
                values[f"{tech}_counterfactual_cf"] = float(cf_counterfactual)
                values[f"{tech}_counterfactual_available_MW"] = float(cf_counterfactual * total_cap)
                values[f"{tech}_base_available_MW"] = float(cf_soft_base * total_cap)

    if missing_stats and ts.day == 1 and ts.hour == SAMPLE_HOURS[0]:
        print(f"缺失可再生映射汇总 (区域, 技术): {dict(missing_stats)}")

def print_feasibility_debug(net, ts):
    pmax = net.generators_t.p_max_pu.loc[ts].fillna(0.0)
    total_load = float(net.loads_t.p_set.loc[ts].sum())

    normal_mask = net.generators["carrier"] != "load_shedding"
    available_normal = float((net.generators.loc[normal_mask, "p_nom"] * pmax.loc[normal_mask]).sum())

    ls_mask = net.generators["carrier"] == "load_shedding"
    available_ls = float((net.generators.loc[ls_mask, "p_nom"] * pmax.loc[ls_mask]).sum())

    adequacy_ratio = available_normal / (total_load + 1e-8)
    nan_pmax = int(net.generators_t.p_max_pu.loc[ts].isna().sum())
    zero_cap = int((net.generators["p_nom"] <= 0).sum())

    print(
        f"[CHECK] {ts}: load={total_load:.2f} MW, "
        f"available_normal={available_normal:.2f} MW, "
        f"adequacy_ratio={adequacy_ratio:.3f}, "
        f"available_load_shedding={available_ls:.2f} MW, "
        f"nan_pmax={nan_pmax}, zero_cap_gens={zero_cap}"
    )


def get_dispatch_after_solve(net):
    if hasattr(net.generators_t, "p") and isinstance(net.generators_t.p, pd.DataFrame) and not net.generators_t.p.empty:
        return net.generators_t.p.iloc[-1].reindex(net.generators.index, fill_value=0.0)
    return pd.Series(0.0, index=net.generators.index, dtype=float)


def compute_region_tech_dispatch(net, node_region):
    """
    返回实际调度后的区域-技术出力，排除 load_shedding。
    用于检查 de_high_vres 是否真的改变了 wind / solar dispatch。
    """
    dispatch = get_dispatch_after_solve(net)
    out = defaultdict(lambda: defaultdict(float))

    for gen_name, gen in net.generators.iterrows():
        if gen.get("carrier", "") == "load_shedding":
            continue
        tech = map_carrier_to_tech(gen.get("carrier", ""))
        if tech is None:
            continue
        reg = node_region.get(gen["bus"], "EU")
        out[reg][tech] += float(dispatch.get(gen_name, 0.0))

    # 转成普通 dict，方便 pickle/parquet
    return {reg: dict(values) for reg, values in out.items()}


def get_lmp_after_solve(net):
    if hasattr(net.buses_t, "marginal_price") and isinstance(net.buses_t.marginal_price, pd.DataFrame) and not net.buses_t.marginal_price.empty:
        return net.buses_t.marginal_price.iloc[-1].reindex(net.buses.index, fill_value=0.0).values.astype(np.float32)
    return np.zeros(len(net.buses), dtype=np.float32)


def estimate_lmp_from_dispatch(net):
    p_actual = get_dispatch_after_solve(net)
    normal_gens = net.generators.index[net.generators["carrier"] != "load_shedding"]
    p_actual = p_actual.reindex(normal_gens, fill_value=0.0)

    active = p_actual[p_actual > 0].index
    if len(active) == 0:
        sys_mc = float(net.generators.loc[normal_gens, "marginal_cost"].min()) if len(normal_gens) > 0 else 0.0
    else:
        weighted = float((net.generators.loc[active, "marginal_cost"] * p_actual[active]).sum())
        total = float(p_actual[active].sum())
        sys_mc = weighted / total if total > 0 else 0.0

    return np.full(len(net.buses), sys_mc, dtype=np.float32)


def run_lopf_single_snapshot(net, ts):
    """
    PyPSA 0.26.0 求解。

    优先使用 net.optimize()。
    如果环境或求解器异常，再尝试旧版 net.lopf()。
    """
    lopf_success = True
    status = None
    condition = None

    try:
        result = net.optimize(
            solver_name=SOLVER_NAME,
            solver_options=SOLVER_OPTIONS,
            assign_all_duals=True,
        )
        if isinstance(result, tuple):
            status = result[0]
            condition = result[1] if len(result) > 1 else None
        else:
            status = result
            condition = None

        if status not in {"ok", "optimal", "warning"}:
            raise RuntimeError(f"optimize status={status}, condition={condition}")

        lmp = get_lmp_after_solve(net)

    except Exception as e:
        print(f"net.optimize failed for {ts}: {e}")
        print("尝试使用旧版 net.lopf() 兜底...")

        tmp_dir = os.path.join(tempfile.gettempdir(), f"pypsa_{uuid.uuid4().hex}")
        os.makedirs(tmp_dir, exist_ok=True)

        try:
            result = net.lopf(
                solver_name=SOLVER_NAME,
                solver_options=SOLVER_OPTIONS,
                solver_dir=tmp_dir,
            )

            if isinstance(result, tuple):
                status = result[0]
                condition = result[1] if len(result) > 1 else None
            else:
                status = result
                condition = None

            if status != "ok":
                raise RuntimeError(f"lopf status={status}, condition={condition}")

            lmp = get_lmp_after_solve(net)

        except Exception as e2:
            lopf_success = False
            print(f"LOPF fallback also failed for {ts}: {e2}")
            try:
                net.lpf()
                lmp = estimate_lmp_from_dispatch(net)
            except Exception as e3:
                print(f"LPF also failed for {ts}: {e3}")
                lmp = np.zeros(len(net.buses), dtype=np.float32)

        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    dispatch_sum = float(get_dispatch_after_solve(net).sum())
    load_sum = float(net.loads_t.p_set.iloc[-1].sum()) if not net.loads_t.p_set.empty else 0.0
    print(f"[POST_SOLVE] {ts}: dispatch_sum={dispatch_sum:.3f} MW, load_sum={load_sum:.3f} MW, success={lopf_success}")

    if lopf_success and load_sum > 1e-6 and dispatch_sum <= 1e-6:
        print("[WARN] 求解显示成功，但 dispatch_sum 约为 0。请检查求解器是否真正可用，或改 SOLVER_NAME='highs'。")

    return lopf_success, lmp


def compute_lerner_index(net, lmp, abnormal_price_nodes):
    lerner = np.full(len(net.buses), np.nan, dtype=np.float32)
    gen_dispatch = get_dispatch_after_solve(net)

    for i, bus in enumerate(net.buses.index):
        if abnormal_price_nodes[i]:
            continue

        gens = net.generators[
            (net.generators.bus == bus)
            & (net.generators["carrier"] != "load_shedding")
        ]

        if len(gens) == 0:
            continue

        actual_p = gen_dispatch.reindex(gens.index, fill_value=0.0)
        total_p = float(actual_p.sum())

        if total_p > 1e-6:
            mc = float((gens["marginal_cost"] * actual_p).sum() / total_p)
        else:
            mc = float(gens["marginal_cost"].min())

        if abs(float(lmp[i])) > 1e-8:
            value = (float(lmp[i]) - mc) / float(lmp[i])
            if np.isfinite(value):
                lerner[i] = value

    return lerner


def compute_vulnerability(ptdf_matrix, branch_s_nom, net_inj):
    if ptdf_matrix.size == 0 or len(branch_s_nom) == 0:
        return np.zeros(len(net_inj), dtype=np.float32)

    flows = ptdf_matrix @ net_inj

    if len(branch_s_nom) != len(flows):
        n = min(len(branch_s_nom), len(flows))
        flows = flows[:n]
        ptdf_matrix = ptdf_matrix[:n, :]
        branch_s_nom = branch_s_nom[:n]

    safe_caps = branch_s_nom.copy()
    safe_caps[safe_caps <= 0] = 1e6

    line_loading = np.abs(flows) / safe_caps
    vulnerability = np.max(np.abs(ptdf_matrix) * line_loading[:, np.newaxis], axis=0)
    return vulnerability.astype(np.float32)


def extract_outputs(net, ts, lmp, ptdf_matrix, branch_s_nom):
    gen_p_all = get_dispatch_after_solve(net)

    normal_gens = net.generators.index[net.generators["carrier"] != "load_shedding"]
    load_shed_gens = net.generators.index[net.generators["carrier"] == "load_shedding"]

    gen_p_normal = gen_p_all.reindex(normal_gens, fill_value=0.0)
    gen_p_by_bus = gen_p_normal.groupby(net.generators.loc[normal_gens, "bus"]).sum() if len(normal_gens) else pd.Series(dtype=float)

    load_p_by_bus = net.loads_t.p_set.iloc[-1].groupby(net.loads["bus"]).sum() if len(net.loads) else pd.Series(dtype=float)

    net_inj = (gen_p_by_bus - load_p_by_bus).reindex(net.buses.index, fill_value=0.0).values.astype(np.float32)

    load_shed_by_bus = pd.Series(0.0, index=net.buses.index, dtype=float)
    if len(load_shed_gens) > 0:
        ls_p = gen_p_all.reindex(load_shed_gens, fill_value=0.0)
        load_shed_by_bus = ls_p.groupby(net.generators.loc[load_shed_gens, "bus"]).sum()
        load_shed_by_bus = load_shed_by_bus.reindex(net.buses.index, fill_value=0.0)

    load_shed = load_shed_by_bus.values.astype(np.float32)
    total_load_shed = float(load_shed_by_bus.sum())
    total_load = float(net.loads_t.p_set.iloc[-1].sum())
    load_shed_ratio = total_load_shed / (total_load + 1e-8)

    abnormal_price_nodes = np.asarray(lmp >= LMP_ABNORMAL_THRESHOLD, dtype=bool)
    abnormal_price_node_count = int(abnormal_price_nodes.sum())

    lerner = compute_lerner_index(net, lmp, abnormal_price_nodes)
    vulnerability = compute_vulnerability(ptdf_matrix, branch_s_nom, net_inj)

    return {
        "net_inj": net_inj,
        "lerner": lerner,
        "vulnerability": vulnerability,
        "load_shed": load_shed,
        "total_load_shed": total_load_shed,
        "total_load": total_load,
        "load_shed_ratio": load_shed_ratio,
        "abnormal_price_nodes": abnormal_price_nodes.astype(np.int8),
        "abnormal_price_node_count": abnormal_price_node_count,
    }


def simulate_snapshot(ts, scenario, base_net, node_region, region_installed, region_base_load, load_base_by_name,
                      ptdf_matrix, branch_s_nom, country_data_all, region_tech_gens):
    del region_installed

    net = base_net.copy()
    reindex_time_dependent_tables(net, ts)

    region_tech_gen = extract_region_tech_at_timestamp(country_data_all, ts)
    apply_load_profile(net, ts, node_region, region_base_load, load_base_by_name, region_tech_gen)
    apply_renewable_availability(net, ts, region_tech_gen, region_tech_gens, scenario)

    sanitize_network_static(net)
    ensure_slack_bus(net)

    print_feasibility_debug(net, ts)

    lopf_success, lmp = run_lopf_single_snapshot(net, ts)
    outputs = extract_outputs(net, ts, lmp, ptdf_matrix, branch_s_nom)
    region_tech_dispatch = compute_region_tech_dispatch(net, node_region)

    clean_scenario = (
        lopf_success
        and outputs["total_load"] > 1e-6
        and outputs["total_load_shed"] <= MAX_ALLOWED_LOAD_SHED_MW
        and outputs["load_shed_ratio"] <= MAX_ALLOWED_LOAD_SHED_RATIO
        and outputs["abnormal_price_node_count"] == 0
    )

    if not clean_scenario:
        print(
            f"[BAD_SCENARIO] {ts}: "
            f"lopf_success={lopf_success}, "
            f"total_load={outputs['total_load']:.3f}, "
            f"load_shed={outputs['total_load_shed']:.3f} MW, "
            f"ratio={outputs['load_shed_ratio']:.6e}, "
            f"abnormal_price_nodes={outputs['abnormal_price_node_count']}"
        )

    return {
        "timestamp": ts,
        "scenario": scenario,
        "net_inj": outputs["net_inj"],
        "lmp": lmp,
        "lerner": outputs["lerner"],
        "vulnerability": outputs["vulnerability"],
        "load_shed": outputs["load_shed"],
        "total_load_shed": outputs["total_load_shed"],
        "total_load": outputs["total_load"],
        "load_shed_ratio": outputs["load_shed_ratio"],
        "abnormal_price_nodes": outputs["abnormal_price_nodes"],
        "abnormal_price_node_count": outputs["abnormal_price_node_count"],
        "region_tech": region_tech_gen,
        "region_tech_dispatch": region_tech_dispatch,
        "lopf_success": lopf_success,
        "clean_scenario": clean_scenario,
    }


def simulate_wrapper(args):
    ts, scenario, static = args
    global _GLOBAL_BASE_NET

    return simulate_snapshot(
        ts,
        scenario,
        _GLOBAL_BASE_NET,
        static["node_region"],
        static["region_installed"],
        static["region_base_load"],
        static["load_base_by_name"],
        static["ptdf"],
        static["branch_s_nom"],
        static["country_data_all"],
        static["region_tech_gens"],
    )


# =========================== 后处理 ===========================
def safe_stat_array(x):
    arr = np.asarray(x, dtype=np.float64)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def nan_safe_scalar(func, arr, default=np.nan):
    arr = safe_stat_array(arr)
    if np.all(np.isnan(arr)):
        return default
    return func(arr)


def build_node_features(nodes_df, edges_df, scenario_power, scenario_price,
                        scenario_lerner, scenario_vulnerability, scenario_load_shed):
    feature_list = []

    for n in range(len(nodes_df)):
        p = safe_stat_array(scenario_power[:, n])
        pr = safe_stat_array(scenario_price[:, n])

        p_mean = nan_safe_scalar(np.nanmean, p, 0.0)
        p_std = nan_safe_scalar(np.nanstd, p, 0.0)
        p_cv = p_std / (abs(p_mean) + 1e-8)
        p_min = nan_safe_scalar(np.nanmin, p, 0.0)
        p_max = nan_safe_scalar(np.nanmax, p, 0.0)
        p_range = p_max - p_min
        p_median = nan_safe_scalar(np.nanmedian, p, 0.0)
        p_q25 = nan_safe_scalar(lambda x: np.nanpercentile(x, 25), p, 0.0)
        p_q75 = nan_safe_scalar(lambda x: np.nanpercentile(x, 75), p, 0.0)
        p_q90 = nan_safe_scalar(lambda x: np.nanpercentile(x, 90), p, 0.0)
        p_skew = skew(p, nan_policy="omit") if np.sum(~np.isnan(p)) >= 3 else np.nan
        p_kurt = kurtosis(p, nan_policy="omit") if np.sum(~np.isnan(p)) >= 4 else np.nan
        p_mad = nan_safe_scalar(lambda x: np.nanmean(np.abs(x - p_mean)), p, 0.0)
        p_rms = nan_safe_scalar(lambda x: np.sqrt(np.nanmean(x ** 2)), p, 0.0)
        p_exceed = nan_safe_scalar(lambda x: np.nanmean(x > (p_mean + p_std)), p, 0.0)

        pr_mean = nan_safe_scalar(np.nanmean, pr, 0.0)
        pr_std = nan_safe_scalar(np.nanstd, pr, 0.0)
        pr_cv = pr_std / (abs(pr_mean) + 1e-8)
        pr_min = nan_safe_scalar(np.nanmin, pr, 0.0)
        pr_max = nan_safe_scalar(np.nanmax, pr, 0.0)
        pr_range = pr_max - pr_min
        pr_median = nan_safe_scalar(np.nanmedian, pr, 0.0)
        pr_q25 = nan_safe_scalar(lambda x: np.nanpercentile(x, 25), pr, 0.0)
        pr_q75 = nan_safe_scalar(lambda x: np.nanpercentile(x, 75), pr, 0.0)
        pr_q90 = nan_safe_scalar(lambda x: np.nanpercentile(x, 90), pr, 0.0)
        pr_skew = skew(pr, nan_policy="omit") if np.sum(~np.isnan(pr)) >= 3 else np.nan
        pr_kurt = kurtosis(pr, nan_policy="omit") if np.sum(~np.isnan(pr)) >= 4 else np.nan
        pr_mad = nan_safe_scalar(lambda x: np.nanmean(np.abs(x - pr_mean)), pr, 0.0)
        pr_rms = nan_safe_scalar(lambda x: np.sqrt(np.nanmean(x ** 2)), pr, 0.0)
        pr_exceed = nan_safe_scalar(lambda x: np.nanmean(x > (pr_mean + pr_std)), pr, 0.0)

        feature_list.append([
            p_mean, p_std, p_cv, p_min, p_max, p_range, p_median, p_q25, p_q75, p_q90,
            p_skew, p_kurt, p_mad, p_rms, p_exceed,
            pr_mean, pr_std, pr_cv, pr_min, pr_max, pr_range, pr_median, pr_q25, pr_q75, pr_q90,
            pr_skew, pr_kurt, pr_mad, pr_rms, pr_exceed,
        ])

    feature_names = [
        "p_mean", "p_std", "p_cv", "p_min", "p_max", "p_range", "p_median", "p_q25", "p_q75", "p_q90",
        "p_skew", "p_kurt", "p_mad", "p_rms", "p_exceed",
        "price_mean", "price_std", "price_cv", "price_min", "price_max", "price_range",
        "price_median", "price_q25", "price_q75", "price_q90", "price_skew", "price_kurt",
        "price_mad", "price_rms", "price_exceed",
    ]

    for i, col in enumerate(feature_names):
        nodes_df[col] = [f[i] for f in feature_list]

    degree = np.zeros(len(nodes_df), dtype=np.float32)
    node_index = {node_id: i for i, node_id in enumerate(nodes_df["node_id"])}

    for _, row in edges_df.iterrows():
        src = row["source"]
        tgt = row["target"]
        if src in node_index:
            degree[node_index[src]] += 1
        if tgt in node_index:
            degree[node_index[tgt]] += 1

    top_degree_thresh = np.percentile(degree, 80) if len(degree) > 0 else 0
    nodes_df["degree"] = degree
    nodes_df["general_important"] = (
        (degree >= top_degree_thresh)
        | (nodes_df["type"].str.contains("nuclear", na=False).values)
    ).astype(int)

    nodes_df["lerner_mean"] = np.nanmean(scenario_lerner, axis=0) if scenario_lerner.size else np.nan
    nodes_df["lerner_max"] = np.nanmax(scenario_lerner, axis=0) if scenario_lerner.size else np.nan
    nodes_df["vulnerability_mean"] = np.nanmean(scenario_vulnerability, axis=0) if scenario_vulnerability.size else 0.0
    nodes_df["load_shed_mean"] = np.nanmean(scenario_load_shed, axis=0) if scenario_load_shed.size else 0.0
    nodes_df["load_shed_max"] = np.nanmax(scenario_load_shed, axis=0) if scenario_load_shed.size else 0.0

    return nodes_df


def build_region_tech_df(results):
    records = []

    for r in results:
        ts = r["timestamp"]
        scenario = r.get("scenario", "base")
        dispatch_by_region = r.get("region_tech_dispatch", {})

        for reg, tech_dict in r["region_tech"].items():
            row = {"timestamp": ts, "scenario": scenario, "region": reg}
            row.update(tech_dict)

            dispatch_vals = dispatch_by_region.get(reg, {})
            for tech, val in dispatch_vals.items():
                row[f"{tech}_dispatch_MW"] = val

            records.append(row)

    df = pd.DataFrame(records)

    if not df.empty:
        numeric_cols = [c for c in df.columns if c not in {"timestamp", "scenario", "region"}]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.dropna(axis=1, how="all", inplace=True)

    return df

def build_timeseries_df(results):
    results = sorted(results, key=lambda x: x["timestamp"])

    return pd.DataFrame(
        {
            "timestamp": [r["timestamp"] for r in results],
            "scenario": [r.get("scenario", "base") for r in results],
            "power": [r["net_inj"].tolist() for r in results],
            "net_inj": [r["net_inj"].tolist() for r in results],
            "lmp": [r["lmp"].tolist() for r in results],
            "lerner": [r["lerner"].tolist() for r in results],
            "vulnerability": [r["vulnerability"].tolist() for r in results],
            "load_shed": [r["load_shed"].tolist() for r in results],
            "abnormal_price_nodes": [r["abnormal_price_nodes"].tolist() for r in results],
            "total_load": [r["total_load"] for r in results],
            "total_load_shed": [r["total_load_shed"] for r in results],
            "load_shed_ratio": [r["load_shed_ratio"] for r in results],
            "abnormal_price_node_count": [r["abnormal_price_node_count"] for r in results],
            "lopf_success": [r["lopf_success"] for r in results],
            "clean_scenario": [r["clean_scenario"] for r in results],
        }
    )

def build_diagnostics_df(ts_df):
    diag = ts_df[
        [
            "timestamp",
            "scenario",
            "lopf_success",
            "clean_scenario",
            "total_load",
            "total_load_shed",
            "load_shed_ratio",
            "abnormal_price_node_count",
        ]
    ].copy()

    diag["bad_reason"] = ""
    diag.loc[~diag["lopf_success"], "bad_reason"] += "lopf_failed;"
    diag.loc[diag["total_load"] <= 1e-6, "bad_reason"] += "zero_load;"
    diag.loc[diag["total_load_shed"] > MAX_ALLOWED_LOAD_SHED_MW, "bad_reason"] += "load_shedding;"
    diag.loc[diag["load_shed_ratio"] > MAX_ALLOWED_LOAD_SHED_RATIO, "bad_reason"] += "load_shed_ratio;"
    diag.loc[diag["abnormal_price_node_count"] > 0, "bad_reason"] += "abnormal_lmp;"

    return diag


def _array_from_df_column(df, col):
    if df.empty:
        return np.empty((0, 0), dtype=np.float32)
    return np.array(df[col].tolist(), dtype=np.float32)


def compute_delta_diagnostics(ts_base, ts_vres, reg_base, reg_vres):
    """
    对齐 timestamp，检查 high_vres - base 是否真正非零。
    """
    common = sorted(set(ts_base["timestamp"]).intersection(set(ts_vres["timestamp"])))
    if not common:
        return pd.DataFrame([{"metric": "no_common_timestamps", "value": 1.0}])

    b = ts_base.set_index("timestamp").loc[common]
    v = ts_vres.set_index("timestamp").loc[common]

    b_power = _array_from_df_column(b.reset_index(), "net_inj")
    v_power = _array_from_df_column(v.reset_index(), "net_inj")
    b_lmp = _array_from_df_column(b.reset_index(), "lmp")
    v_lmp = _array_from_df_column(v.reset_index(), "lmp")
    b_vul = _array_from_df_column(b.reset_index(), "vulnerability")
    v_vul = _array_from_df_column(v.reset_index(), "vulnerability")

    rows = [
        {"metric": "n_common_timestamps", "value": float(len(common))},
        {"metric": "mean_abs_delta_net_inj", "value": float(np.nanmean(np.abs(v_power - b_power)))},
        {"metric": "mean_abs_delta_lmp", "value": float(np.nanmean(np.abs(v_lmp - b_lmp)))},
        {"metric": "mean_abs_delta_vulnerability", "value": float(np.nanmean(np.abs(v_vul - b_vul)))},
    ]

    def de_dispatch_mean(df, tech):
        if df.empty:
            return np.nan
        sub = df[(df["region"] == "DE")]
        col = f"{tech}_dispatch_MW"
        if col not in sub.columns or sub.empty:
            return np.nan
        return float(pd.to_numeric(sub[col], errors="coerce").mean())

    for tech in ["wind", "solar"]:
        base_val = de_dispatch_mean(reg_base, tech)
        vres_val = de_dispatch_mean(reg_vres, tech)
        rows.append({"metric": f"mean_DE_{tech}_actual_dispatch_base_MW", "value": base_val})
        rows.append({"metric": f"mean_DE_{tech}_actual_dispatch_high_vres_MW", "value": vres_val})
        rows.append({"metric": f"mean_DE_{tech}_actual_dispatch_increase_MW", "value": vres_val - base_val if np.isfinite(base_val) and np.isfinite(vres_val) else np.nan})

    return pd.DataFrame(rows)


def save_outputs(nodes_df, edges_df, results):
    results = sorted(results, key=lambda x: (x.get("scenario", "base"), x["timestamp"]))

    ts_all = build_timeseries_df(results)
    reg_all = build_region_tech_df(results)
    diag_all = build_diagnostics_df(ts_all)

    outputs_by_scenario = {}
    reg_by_scenario = {}

    for scenario in SCENARIOS:
        scenario_results = [r for r in results if r.get("scenario") == scenario]
        ts_df = build_timeseries_df(scenario_results)
        clean_ts_df = ts_df[ts_df["clean_scenario"]].copy()
        bad_ts_df = ts_df[~ts_df["clean_scenario"]].copy()
        reg_tech_df = build_region_tech_df(scenario_results)

        outputs_by_scenario[scenario] = (ts_df, clean_ts_df, bad_ts_df)
        reg_by_scenario[scenario] = reg_tech_df

        ts_df.to_parquet(f"timeseries_{scenario}.parquet", index=False)
        clean_ts_df.to_parquet(f"timeseries_{scenario}_clean.parquet", index=False)
        bad_ts_df.to_parquet(f"timeseries_{scenario}_bad.parquet", index=False)
        reg_tech_df.to_parquet(f"region_tech_{scenario}.parquet", index=False)

    # 为兼容旧脚本，也保存一个全量合并版本
    ts_all.to_parquet("timeseries_all_scenarios.parquet", index=False)
    reg_all.to_parquet("region_tech_all_scenarios.parquet", index=False)
    diag_all.to_csv("scenario_diagnostics.csv", index=False)

    delta_diag = compute_delta_diagnostics(
        outputs_by_scenario["base"][0],
        outputs_by_scenario["de_high_vres"][0],
        reg_by_scenario["base"],
        reg_by_scenario["de_high_vres"],
    )
    delta_diag.to_csv("scenario_delta_diagnostics.csv", index=False)

    # 节点特征默认仍用 base clean 场景，避免把反事实结果泄漏进基础节点特征
    base_results = [r for r in results if r.get("scenario") == "base"]
    base_clean_results = [r for r in base_results if r["clean_scenario"]]

    if BUILD_NODE_FEATURES_FROM_CLEAN_SCENARIOS and len(base_clean_results) > 0:
        feature_results = base_clean_results
        feature_note = "base clean scenarios"
    else:
        feature_results = base_results
        feature_note = "base all scenarios"

    scenario_power = np.array([r["net_inj"] for r in feature_results], dtype=np.float32)
    scenario_price = np.array([r["lmp"] for r in feature_results], dtype=np.float32)
    scenario_lerner = np.array([r["lerner"] for r in feature_results], dtype=np.float32)
    scenario_vulnerability = np.array([r["vulnerability"] for r in feature_results], dtype=np.float32)
    scenario_load_shed = np.array([r["load_shed"] for r in feature_results], dtype=np.float32)

    nodes_with_features = build_node_features(
        nodes_df.copy(),
        edges_df,
        scenario_power,
        scenario_price,
        scenario_lerner,
        scenario_vulnerability,
        scenario_load_shed,
    )

    nodes_with_features.to_csv("nodes.csv", index=False)
    edges_df.to_csv("edges.csv", index=False)

    print("\n数据收集完成！")
    print(f"节点: {len(nodes_df)}, 边: {len(edges_df)}")

    for scenario in SCENARIOS:
        ts_df, clean_ts_df, bad_ts_df = outputs_by_scenario[scenario]
        print(f"\n[{scenario}] 场景数: {len(ts_df)}")
        print(f"[{scenario}] clean 场景数: {len(clean_ts_df)} / {len(ts_df)}")
        print(f"[{scenario}] OPT/LOPF 成功数: {int(ts_df['lopf_success'].sum())} / {len(ts_df)}")
        print(f"[{scenario}] 最大 total_load: {ts_df['total_load'].max():.6f} MW")
        print(f"[{scenario}] 最大 total_load_shed: {ts_df['total_load_shed'].max():.6f} MW")
        print(f"[{scenario}] 最大 load_shed_ratio: {ts_df['load_shed_ratio'].max():.6e}")
        print(f"[{scenario}] 最大 abnormal_price_node_count: {ts_df['abnormal_price_node_count'].max()}")

    print(f"\n节点特征使用: {feature_note}")
    print("\n[DELTA CHECK]")
    for _, row in delta_diag.iterrows():
        print(f"[CHECK] {row['metric']}: {row['value']}")

    print("\n输出文件:")
    print("  nodes.csv")
    print("  edges.csv")
    print("  timeseries_base.parquet")
    print("  timeseries_de_high_vres.parquet")
    print("  timeseries_base_clean.parquet")
    print("  timeseries_de_high_vres_clean.parquet")
    print("  timeseries_base_bad.parquet")
    print("  timeseries_de_high_vres_bad.parquet")
    print("  region_tech_base.parquet")
    print("  region_tech_de_high_vres.parquet")
    print("  scenario_diagnostics.csv")
    print("  scenario_delta_diagnostics.csv")

    return nodes_with_features, edges_df, outputs_by_scenario, reg_by_scenario, diag_all, delta_diag


# =========================== 主程序 ===========================
def main():
    print(f"PyPSA version: {pypsa.__version__}")
    print("加载网络...")
    net = load_network()
    remove_unused_components(net)
    sanitize_network_static(net)

    nodes_df, edges_df = get_nodes_and_edges(net)

    all_regions = nodes_df["region"].dropna().unique()
    countries = []

    for r in all_regions:
        r = str(r)
        if r == "EU":
            continue
        if len(r) == 2:
            countries.append(r)
        elif r in REGION_MAPPING:
            countries.append(REGION_MAPPING[r])

    countries = sorted(set(countries))
    print(f"需要下载数据的国家: {countries}")

    print("\n下载 ENTSO-E 数据...")
    all_country_data = download_all_tech_data(countries, START_DATE, END_DATE)

    timestamps = get_daily_timestamps(START_DATE, END_DATE, SAMPLE_HOURS)
    print(f"共 {len(timestamps)} 个采样时刻")

    print("\n预计算静态数据...")
    node_region, region_installed, region_base_load, load_base_by_name, ptdf, branch_s_nom, region_tech_gens = precompute_static_data(
        net,
        nodes_df,
    )

    static = {
        "node_region": node_region,
        "region_installed": region_installed,
        "region_base_load": region_base_load,
        "load_base_by_name": load_base_by_name,
        "ptdf": ptdf,
        "branch_s_nom": branch_s_nom,
        "country_data_all": all_country_data,
        "region_tech_gens": region_tech_gens,
    }

    print("\n开始多进程模拟...")
    all_results = []

    for scenario in SCENARIOS:
        print(f"\n====== 模拟场景: {scenario} ======")
        args_list = [(ts, scenario, static) for ts in timestamps]

        with Pool(
            processes=NUM_PROCESSES,
            initializer=init_worker,
            initargs=(NETWORK_FILE,),
        ) as pool:
            scenario_results = list(tqdm(pool.imap(simulate_wrapper, args_list), total=len(args_list), desc=scenario))

        all_results.extend(scenario_results)

    save_outputs(nodes_df, edges_df, all_results)


if __name__ == "__main__":
    main()
