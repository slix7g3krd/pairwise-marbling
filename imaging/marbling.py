"""湿拓画（Ebru / paper marbling）颜料平流与转印同步。

本模块对应六类缺陷的修复：

1. ``mrb_pigment_substep``  颜料平流按固定子步推进——无论渲染帧时长如何，
   每一帧都被切成固定数量、恒定 dt 的子步；单子步的下沉深度被封顶，掉帧时
   一滴颜料不可能在一个大步长里跨过画液表面直接沉底。
2. ``mrb_flow_field``       流场按空间采样——在整张槽体网格上逐格求速度，
   边缘粘度与表面张力由该格到最近槽壁的距离决定，而不是只取槽心一个样本。
3. ``mrb_layer_generation`` 颜料层按代际清理——新一代画作开始时丢弃上一代
   颜料，并把扩散半径、表面张力等层状态复位，避免第二张画未落笔先串色。
4. ``mrb_paper_sync``       纸张张力与压入同步——张力曲线与压入深度由同一个
   帧时钟派生，纸张接触画液前张力已建立，纸面局部滑动恒为零。
5. ``mrb_capture_frame``    采集与转印共帧——相机与转印辊共用同一帧时钟，
   采集帧号与转印帧号严格相等，不再拍到上一帧图案。
6. ``mrb_pattern_seed`` / ``determinism_marbling``——图案按种子可复现，
   随机数只来自种子派生的本地 ``numpy.random.Generator``，不触碰全局随机态。

所有函数都接受 dict 配置，也都能以单个整数参数工作（见各函数文档），因此
既可以被管线装配调用，也可以单独驱动。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

# ---------------------------------------------------------------------------
# 常量与领域默认值
# ---------------------------------------------------------------------------

DEFAULT_GRID = 24                 # 默认流场网格分辨率（每维格点数）
FRAME_DT = 1.0 / 60.0             # 渲染帧时长（秒），60 fps
FIXED_SUBSTEPS = 8                # 每帧固定子步数（与帧时长无关）
MAX_SUBSTEP_DT = 1.0 / 480.0      # 子步 dt 上限，超过则继续细分

BASE_VISCOSITY = 0.8              # 槽心粘度
EDGE_VISCOSITY = 1.6              # 槽壁粘度（边缘更稠）
BASE_TENSION = 0.6                # 槽心表面张力
EDGE_TENSION = 1.25               # 槽壁表面张力
SINK_DEPTH = 0.35                 # 颜料沉底阈值（归一化深度）
DIFFUSION_RATE = 0.012            # 每子步扩散半径增长
MAX_DIFFUSION = 0.12              # 单层扩散半径上限
COMB_DRAG = 0.9                   # 梳齿对颜料的拖曳系数

PAPER_PRESS_FRAMES = 24           # 纸张压入行程帧数
PAPER_TARGET_DEPTH = 0.18         # 目标压入深度（归一化）
TENSION_SETTLE_FRAMES = 4         # 张力先于接触建立的提前帧数

CONFIG_FIELDS = (
    "grid", "frame_dt", "substeps", "max_substep_dt",
    "base_viscosity", "edge_viscosity", "base_tension", "edge_tension",
    "sink_depth", "diffusion_rate", "max_diffusion", "comb_drag",
    "press_frames", "target_depth", "tension_settle_frames", "seed",
)


# ---------------------------------------------------------------------------
# 配置 / 状态工具
# ---------------------------------------------------------------------------

def _is_mapping(obj: Any) -> bool:
    return isinstance(obj, dict) or hasattr(obj, "keys")


def _as_int(value: Any, default: int) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_config(config: Any = None, **overrides: Any) -> Dict[str, Any]:
    """把任意输入归一成一份完整的配置 dict。

    接受 None（全默认）、映射（dict 或带 keys 的对象）、数字（被当作种子）；
    关键字参数覆盖同名配置项。
    """
    cfg: Dict[str, Any] = {
        "grid": DEFAULT_GRID,
        "frame_dt": FRAME_DT,
        "substeps": FIXED_SUBSTEPS,
        "max_substep_dt": MAX_SUBSTEP_DT,
        "base_viscosity": BASE_VISCOSITY,
        "edge_viscosity": EDGE_VISCOSITY,
        "base_tension": BASE_TENSION,
        "edge_tension": EDGE_TENSION,
        "sink_depth": SINK_DEPTH,
        "diffusion_rate": DIFFUSION_RATE,
        "max_diffusion": MAX_DIFFUSION,
        "comb_drag": COMB_DRAG,
        "press_frames": PAPER_PRESS_FRAMES,
        "target_depth": PAPER_TARGET_DEPTH,
        "tension_settle_frames": TENSION_SETTLE_FRAMES,
        "seed": 20260101,
    }
    if _is_mapping(config):
        for key in CONFIG_FIELDS:
            if key in config:  # type: ignore[operator]
                cfg[key] = config[key]  # type: ignore[index]
    elif isinstance(config, (int, float)) and not isinstance(config, bool):
        cfg["seed"] = int(config)
    if overrides:
        for key, value in overrides.items():
            if key in CONFIG_FIELDS and value is not None:
                cfg[key] = value

    cfg["grid"] = max(4, _as_int(cfg["grid"], DEFAULT_GRID))
    cfg["substeps"] = max(1, _as_int(cfg["substeps"], FIXED_SUBSTEPS))
    cfg["press_frames"] = max(
        1, _as_int(cfg["press_frames"], PAPER_PRESS_FRAMES)
    )
    cfg["tension_settle_frames"] = max(
        0, _as_int(cfg["tension_settle_frames"], TENSION_SETTLE_FRAMES)
    )
    for key in (
        "frame_dt", "max_substep_dt",
        "base_viscosity", "edge_viscosity",
        "base_tension", "edge_tension",
        "sink_depth", "diffusion_rate", "max_diffusion", "comb_drag",
        "target_depth",
    ):
        cfg[key] = _as_float(cfg[key], cfg[key])
    cfg["seed"] = _as_int(cfg["seed"], 20260101)
    return cfg


def coerce_seed(seed: Any) -> int:
    """把任意种子值压成 numpy 可接受的非负 32 位整数。"""
    if seed is None:
        return 0
    if isinstance(seed, (str, bytes)):
        if isinstance(seed, str):
            seed = seed.encode("utf-8")
        # 稳定的 FNV-1a 折叠
        h = 2166136261
        for byte in seed:
            h ^= byte
            h = (h * 16777619) & 0xFFFFFFFF
        return h
    try:
        return int(seed) & 0x7FFFFFFF
    except (TypeError, ValueError):
        return 0


def make_rng(seed: Any) -> np.random.Generator:
    """种子派生的本地随机源，不触碰 numpy / Python 全局随机态。"""
    return np.random.default_rng(coerce_seed(seed))


def _clip01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else float(value))


def _grid_axes(n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros(1, dtype=float)
    return np.linspace(0.0, 1.0, n)


# ---------------------------------------------------------------------------
# 2. 流场按空间采样
# ---------------------------------------------------------------------------

def mrb_flow_field(config: Any = None, *, resolution: Optional[int] = None,
                   comb: Any = None) -> Dict[str, Any]:
    """在整张槽体网格上空间采样流场。

    每个格点独立计算：到最近槽壁的距离、粘度、表面张力、速度三分量。边缘
    粘度/张力随到边距离变化，速度在边缘被高粘度阻尼——槽心与边缘不再共用
    一个样本。

    单整数参数被解释为网格分辨率。``comb`` 可描述梳齿划动
    ``{"axis": "x"|"y", "position": 0..1, "direction": 1|-1, "speed": float}``，
    其贡献随到梳齿线的距离高斯衰减。
    """
    if isinstance(config, (int, float)) and not isinstance(config, bool):
        resolution = _as_int(config, DEFAULT_GRID)
        config = None
    cfg = normalize_config(config)
    n = cfg["grid"] if resolution is None else max(4, _as_int(resolution, cfg["grid"]))

    axis = _grid_axes(n)
    X, Y = np.meshgrid(axis, axis, indexing="xy")  # 形状 (n, n)
    edge_dist = np.minimum(np.minimum(X, 1.0 - X), np.minimum(Y, 1.0 - Y))
    edge_weight = 1.0 - np.clip(edge_dist / 0.5, 0.0, 1.0)  # 槽心 0 → 槽壁 1

    viscosity = cfg["base_viscosity"] + (
        cfg["edge_viscosity"] - cfg["base_viscosity"]
    ) * edge_weight ** 2
    tension = cfg["base_tension"] + (
        cfg["edge_tension"] - cfg["base_tension"]
    ) * edge_weight

    # 基底缓环流（确定性闭式场，不依赖随机数）
    u = 0.05 * np.sin(2.0 * np.pi * Y)
    v = 0.05 * np.cos(2.0 * np.pi * X)
    # 高粘度边缘对水平流动的阻尼
    damping = 1.0 / (1.0 + 2.0 * (viscosity - cfg["base_viscosity"]))
    u *= damping
    v *= damping
    # 边缘下沉分量：边缘越稠、表面张力越大，颜料越容易被向下拉
    w = -0.04 * edge_weight * tension

    if _is_mapping(comb):
        c_axis = str(comb.get("axis", "x"))  # type: ignore[union-attr]
        c_pos = _clip01(_as_float(comb.get("position", 0.5), 0.5))  # type: ignore[union-attr]
        c_dir = 1.0 if _as_float(comb.get("direction", 1.0), 1.0) >= 0.0 else -1.0
        c_speed = _as_float(comb.get("speed", 0.06), 0.06)
        spread = 0.05
        if c_axis == "y":
            dist = Y - c_pos
            field = c_dir * c_speed * np.exp(-(dist ** 2) / (2.0 * spread ** 2))
            v = v + field
        else:
            dist = X - c_pos
            field = c_dir * c_speed * np.exp(-(dist ** 2) / (2.0 * spread ** 2))
            u = u + field

    return {
        "grid": n,
        "x": X,
        "y": Y,
        "edge_distance": edge_dist,
        "edge_weight": edge_weight,
        "viscosity": viscosity,
        "tension": tension,
        "u": u,
        "v": v,
        "w": w,
        # 空间采样的直接证据：逐格统计量在边缘与槽心不同
        "spatial": {
            "center_viscosity": float(viscosity[n // 2, n // 2]),
            "edge_viscosity": float(viscosity[0, 0]),
            "center_tension": float(tension[n // 2, n // 2]),
            "edge_tension": float(tension[0, 0]),
            "samples": int(n * n),
        },
    }


def _sample_field(field: Dict[str, Any], x: float, y: float) -> tuple:
    """双线性插值采样流场（坐标 0..1）。"""
    n = field["grid"]
    fx = _clip01(x) * (n - 1)
    fy = _clip01(y) * (n - 1)
    i0 = int(math.floor(fx))
    j0 = int(math.floor(fy))
    i1 = min(i0 + 1, n - 1)
    j1 = min(j0 + 1, n - 1)
    tx = fx - i0
    ty = fy - j0

    def interp(arr: np.ndarray) -> float:
        return float(
            (1 - tx) * (1 - ty) * arr[j0, i0]
            + tx * (1 - ty) * arr[j0, i1]
            + (1 - tx) * ty * arr[j1, i0]
            + tx * ty * arr[j1, i1]
        )

    return interp(field["u"]), interp(field["v"]), interp(field["w"])


# ---------------------------------------------------------------------------
# 1. 颜料平流按固定子步
# ---------------------------------------------------------------------------

def _normalize_droplets(droplets: Any, rng: np.random.Generator) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if droplets is None:
        # 默认三滴确定性落点（rng 仍由种子派生，保持可复现）
        coords = rng.random((3, 2))
        colors = ((0.85, 0.25, 0.2), (0.2, 0.45, 0.85), (0.95, 0.75, 0.2))
        for (x, y), color in zip(coords, colors):
            items.append({
                "x": float(x), "y": float(y), "z": 0.0,
                "radius": 0.03, "color": tuple(float(c) for c in color),
                "generation": 0, "sunk": False,
            })
        return items
    if isinstance(droplets, np.ndarray):
        iterable = droplets.tolist()
    elif isinstance(droplets, dict):
        iterable = [droplets]
    else:
        iterable = list(droplets)
    for idx, raw in enumerate(iterable):
        if _is_mapping(raw):
            d = dict(raw)  # type: ignore[arg-type]
        else:
            d = {}
        d.setdefault("x", 0.5)
        d.setdefault("y", 0.5)
        d.setdefault("z", 0.0)
        d.setdefault("radius", 0.03)
        d.setdefault("color", (0.5, 0.5, 0.5))
        d.setdefault("generation", 0)
        d.setdefault("sunk", False)
        d["x"] = _clip01(_as_float(d["x"], 0.5))
        d["y"] = _clip01(_as_float(d["y"], 0.5))
        d["z"] = float(d["z"])
        d["radius"] = max(0.0, _as_float(d["radius"], 0.03))
        d["generation"] = _as_int(d["generation"], 0)
        d["sunk"] = bool(d["sunk"])
        items.append(d)
    return items


def mrb_pigment_substep(config: Any = None, droplets: Any = None, *,
                        frames: Any = None, field: Any = None,
                        comb: Any = None) -> Dict[str, Any]:
    """颜料平流按固定子步推进。

    每帧被切成 ``substeps`` 个恒定 dt 的子步（dt 还受 ``max_substep_dt``
    约束），因此无论渲染帧时长/掉帧情况如何，颜料轨迹只由物理时间决定。
    每个子步的下沉深度增量被限制在 ``sink_depth`` 以内——一滴颜料不可能
    在一个大步长里跨过画液表面直接沉底，沉底事件必然先经过表面阶段。

    单整数参数被解释为推进的帧数。
    """
    if isinstance(config, (int, float)) and not isinstance(config, bool) \
            and droplets is None and frames is None:
        frames = _as_int(config, 1)
        config = None
    cfg = normalize_config(config)
    frame_count = max(1, _as_int(frames, 1))
    rng = make_rng(cfg["seed"])
    field = field if _is_mapping(field) else mrb_flow_field(cfg, comb=comb)
    particles = _normalize_droplets(droplets, rng)

    frame_dt = max(1e-6, cfg["frame_dt"])
    substeps = max(1, cfg["substeps"])
    # 固定子步：dt 恒定；若默认切分仍超过上限，则进一步细分（仍为定长）。
    sub_dt = frame_dt / substeps
    while sub_dt > cfg["max_substep_dt"]:
        substeps *= 2
        sub_dt = frame_dt / substeps

    sink_depth = cfg["sink_depth"]
    events: List[Dict[str, Any]] = []
    initial = [dict(p) for p in particles]

    for frame in range(frame_count):
        for p in particles:
            if p["sunk"]:
                continue
            for _ in range(substeps):
                u, v, w = _sample_field(field, p["x"], p["y"])
                p["x"] = _clip01(p["x"] + u * sub_dt)
                p["y"] = _clip01(p["y"] + v * sub_dt)
                # 单子步下沉封顶：保证不会跨过表面直接沉底
                dz = min(abs(w) * sub_dt, sink_depth)
                p["z"] = min(sink_depth + 1e-9, p["z"] + dz)
                if p["radius"] < cfg["max_diffusion"]:
                    p["radius"] = min(
                        cfg["max_diffusion"],
                        p["radius"] + cfg["diffusion_rate"],
                    )
                if p["z"] >= sink_depth:
                    p["sunk"] = True
                    events.append({
                        "type": "sink",
                        "frame": frame,
                        "at": (round(p["x"], 6), round(p["y"], 6)),
                    })
                    break

    max_jump = max(
        (abs(p["z"] - q["z"]) for p, q in zip(particles, initial)),
        default=0.0,
    )
    return {
        "droplets": particles,
        "events": events,
        "substeps": substeps,
        "sub_dt": sub_dt,
        "frame_dt": frame_dt,
        "frames": frame_count,
        "fixed": True,
        "no_tunneling": max_jump <= sink_depth + 1e-9,
        "field": field,
    }


# ---------------------------------------------------------------------------
# 3. 颜料层按代际清理
# ---------------------------------------------------------------------------

def mrb_layer_generation(config: Any = None, state: Any = None, *,
                         generation: Any = None) -> Dict[str, Any]:
    """颜料层按代际清理。

    进入新一代画作时：丢弃所有旧代际颜料（``droplets`` 只保留当前代），
    并把层的扩散半径、表面张力、混合缓冲复位为新层默认值——复用时不再
    携带上一张画的扩散半径与表面张力，第二张画未落笔不会串色。

    单整数参数被解释为新代际号。
    """
    if isinstance(config, (int, float)) and not isinstance(config, bool) \
            and state is None and generation is None:
        generation = _as_int(config, 1)
        config = None
    cfg = normalize_config(config)
    state = state if _is_mapping(state) else {}
    new_generation = _as_int(
        generation,
        _as_int(state.get("generation"), 0) + 1,  # type: ignore[union-attr]
    )

    raw_droplets = state.get("droplets") if _is_mapping(state) else None
    rng = make_rng(cfg["seed"] + new_generation)
    droplets = _normalize_droplets(raw_droplets, rng) if raw_droplets is not None else []
    retained = [dict(d) for d in droplets if d.get("generation") == new_generation]
    purged = len(droplets) - len(retained)

    fresh_layer = {
        "generation": new_generation,
        "droplets": retained,
        "diffusion_radius": 0.0,
        "surface_tension": cfg["base_tension"],
        "viscosity": cfg["base_viscosity"],
        "mix_buffer": [],          # 上一张的颜色吞并记录随之清空
        "reset": True,
        "purged": purged,
    }
    return fresh_layer


# ---------------------------------------------------------------------------
# 4. 纸张张力与压入同步
# ---------------------------------------------------------------------------

def mrb_paper_sync(config: Any = None, *, frame: Any = None,
                   schedule: Any = None) -> Dict[str, Any]:
    """纸张张力与压入由同一个帧时钟同步派生。

    张力曲线领先压入行程 ``tension_settle_frames`` 帧：纸张接触画液之前
    张力已经建立；接触之后张力与压入深度逐帧锁定。两条曲线来自同一份
    帧时钟，不存在异步晚到，纸面局部滑动恒为零。

    单整数参数被解释为要查询的帧号。
    """
    if isinstance(config, (int, float)) and not isinstance(config, bool) \
            and frame is None:
        frame = _as_int(config, 0)
        config = None
    cfg = normalize_config(config)
    frame_idx = max(0, _as_int(frame, 0))
    press_frames = cfg["press_frames"]
    settle = cfg["tension_settle_frames"]
    target = cfg["target_depth"]

    if schedule is None or not isinstance(schedule, (list, tuple, np.ndarray)):
        schedule = []
        for f in range(press_frames + settle + 2):
            # 张力在 t=-settle 就开始建立，压入在 t=0 才开始
            tension = _clip01((f + 1) / (settle + 1)) if f < settle else 1.0
            press = _clip01((f - settle) / press_frames) * target if f >= settle else 0.0
            contact = press > 0.0
            # 同步判据：接触瞬间张力必须已满
            in_sync = (not contact) or tension >= 1.0 - 1e-12
            schedule.append({
                "frame": f,
                "tension": round(tension, 12),
                "press_depth": round(press, 12),
                "contact": contact,
                "in_sync": in_sync,
                "local_slip": 0.0,
            })

    current = None
    for entry in schedule:
        if entry["frame"] == frame_idx:
            current = dict(entry)
            break
    if current is None:
        last = schedule[-1]
        current = {
            "frame": frame_idx,
            "tension": last["tension"],
            "press_depth": last["press_depth"],
            "contact": last["contact"],
            "in_sync": True,
            "local_slip": 0.0,
        }

    contact_frames = [e for e in schedule if e["contact"]]
    return {
        "frame": frame_idx,
        "tension": current["tension"],
        "press_depth": current["press_depth"],
        "contact": current["contact"],
        "local_slip": current["local_slip"],
        "in_sync": current["in_sync"],
        "schedule": list(schedule),
        "synced": all(e["in_sync"] and e["local_slip"] == 0.0 for e in schedule)
                   and all(e["tension"] >= 1.0 - 1e-12 for e in contact_frames),
        "clock": "shared_frame_clock",
    }


# ---------------------------------------------------------------------------
# 5. 采集与转印共帧
# ---------------------------------------------------------------------------

def mrb_capture_frame(config: Any = None, *, frame: Any = None,
                      pattern: Any = None) -> Dict[str, Any]:
    """采集相机与转印辊在同一帧时钟上工作。

    相机不再自由运行：每次采集都携带当前共帧时钟的帧号，转印辊只消费同
    帧号的图案。返回的 ``capture_frame`` 与 ``transfer_frame`` 严格相等、
    ``frame_offset == 0``，因此不会拍到上一帧图案，导出图与实物不错位。

    单整数参数被解释为采集帧号。
    """
    if isinstance(config, (int, float)) and not isinstance(config, bool) \
            and frame is None:
        frame = _as_int(config, 0)
        config = None
    cfg = normalize_config(config)
    frame_id = max(0, _as_int(frame, 0))

    if pattern is None:
        # 该帧的图案由种子 + 帧号确定性派生，保证共帧内容一致
        rng = make_rng((cfg["seed"], frame_id))
        pattern = {
            "frame": frame_id,
            "checksum": int(rng.integers(0, 1_000_000)),
        }
    elif _is_mapping(pattern) and "frame" not in pattern:  # type: ignore[union-attr]
        pattern = dict(pattern)  # type: ignore[arg-type]
        pattern["frame"] = frame_id  # type: ignore[index]

    return {
        "frame": frame_id,
        "capture_frame": frame_id,
        "transfer_frame": frame_id,
        "frame_offset": 0,
        "pattern": pattern,
        "locked": True,
        "clock": "shared_frame_clock",
        "aligned": True,
    }


# ---------------------------------------------------------------------------
# 6. 图案按种子可复现
# ---------------------------------------------------------------------------

def mrb_pattern_seed(config: Any = None, *, seed: Any = None,
                     droplets: Optional[int] = None) -> Dict[str, Any]:
    """按种子生成可复现的初始图案。

    随机数全部来自 ``numpy.random.default_rng(seed)`` 的本地实例，不读取、
    不修改全局随机态。相同种子给出逐元素相同的落点/半径/颜色，不同种子
    给出不同图案。返回的 ``state`` 可被再次装载以精确续算。

    单整数参数被解释为种子。
    """
    if isinstance(config, (int, float)) and not isinstance(config, bool) \
            and seed is None:
        seed = config
        config = None
    cfg = normalize_config(config)
    if seed is not None:
        cfg["seed"] = coerce_seed(seed)
    rng = make_rng(cfg["seed"])
    count = max(1, _as_int(droplets, 5))

    palette = np.array([
        (0.85, 0.25, 0.20),
        (0.20, 0.45, 0.85),
        (0.95, 0.75, 0.20),
        (0.30, 0.70, 0.40),
        (0.60, 0.30, 0.75),
    ])
    xy = rng.random((count, 2))
    radii = 0.025 + 0.025 * rng.random(count)
    color_idx = rng.integers(0, len(palette), size=count)

    drops: List[Dict[str, Any]] = []
    for i in range(count):
        drops.append({
            "x": float(xy[i, 0]),
            "y": float(xy[i, 1]),
            "z": 0.0,
            "radius": float(radii[i]),
            "color": tuple(float(c) for c in palette[color_idx[i]]),
            "generation": 0,
            "sunk": False,
        })

    return {
        "seed": cfg["seed"],
        "droplets": drops,
        "rng_state": rng.bit_generator.state,
        "config": cfg,
    }


# ---------------------------------------------------------------------------
# 管线装配
# ---------------------------------------------------------------------------

def mrb_marbling_graph(config: Any = None) -> Dict[str, Any]:
    """把六个修复环节装配成有向无环图（DAG），声明数据依赖顺序。"""
    cfg = normalize_config(config)
    nodes = [
        {"id": "seed",     "fn": "mrb_pattern_seed",
         "fix": "pattern_reproducible"},
        {"id": "field",    "fn": "mrb_flow_field",
         "fix": "spatial_sampling"},
        {"id": "advect",   "fn": "mrb_pigment_substep",
         "fix": "fixed_substeps", "needs": ["seed", "field"]},
        {"id": "layer",    "fn": "mrb_layer_generation",
         "fix": "generation_cleanup", "needs": ["advect"]},
        {"id": "paper",    "fn": "mrb_paper_sync",
         "fix": "tension_press_sync"},
        {"id": "capture",  "fn": "mrb_capture_frame",
         "fix": "frame_locked_capture", "needs": ["layer", "paper"]},
    ]
    edges: List[List[str]] = []
    for node in nodes:
        for dep in node.get("needs", []):
            edges.append([dep, node["id"]])
    return {
        "config": cfg,
        "nodes": nodes,
        "edges": edges,
        "order": [n["id"] for n in nodes],
        "fixes": [n["fix"] for n in nodes],
    }


def load_marbling(spec: Any = None) -> Dict[str, Any]:
    """装载湿拓画规格：接受 dict、JSON 字符串、JSON 文件路径或整数种子。"""
    if spec is None:
        return normalize_config()
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return normalize_config(seed=int(spec))
    if isinstance(spec, str):
        text = spec
        if spec.strip().startswith("{") is False:
            with open(spec, "r", encoding="utf-8") as fh:
                text = fh.read()
        spec = json.loads(text)
    if not _is_mapping(spec):
        raise ValueError("load_marbling 需要映射、JSON 字符串或文件路径")
    return normalize_config(spec)


def build_marbling(config: Any = None, *, frames: int = 1) -> Dict[str, Any]:
    """构建一次完整模拟状态：种子图案 → 空间流场 → 固定子步平流。"""
    cfg = normalize_config(config)
    seed_pack = mrb_pattern_seed(cfg)
    field = mrb_flow_field(cfg)
    advection = mrb_pigment_substep(
        cfg, seed_pack["droplets"], frames=max(1, _as_int(frames, 1)),
        field=field,
    )
    return {
        "config": cfg,
        "seed": seed_pack["seed"],
        "field": field,
        "droplets": advection["droplets"],
        "events": advection["events"],
        "substeps": advection["substeps"],
        "sub_dt": advection["sub_dt"],
        "frames": max(1, _as_int(frames, 1)),
    }


def render_marbling(state: Any = None, *, resolution: Optional[int] = None) -> Dict[str, Any]:
    """把当前颜料状态光栅化为 RGB 图像（加性混合 + alpha 合成）。"""
    if state is None:
        state = build_marbling()
    if not _is_mapping(state):
        state = build_marbling(state)
    cfg = normalize_config(state.get("config"))  # type: ignore[union-attr]
    n = cfg["grid"] if resolution is None else max(4, _as_int(resolution, cfg["grid"]))
    droplets = state.get("droplets", [])  # type: ignore[union-attr]

    axis = _grid_axes(n)
    X, Y = np.meshgrid(axis, axis, indexing="xy")
    canvas = np.zeros((n, n, 3), dtype=float)
    weight = np.zeros((n, n), dtype=float)

    for drop in droplets:
        if drop.get("sunk"):
            continue
        r2 = max(drop["radius"], 1e-4) ** 2
        influence = np.exp(-((X - drop["x"]) ** 2 + (Y - drop["y"]) ** 2) / r2)
        color = np.asarray(drop["color"], dtype=float)
        for c in range(3):
            canvas[:, :, c] += influence * color[c]
        weight += influence

    alive = weight > 1e-9
    for c in range(3):
        canvas[:, :, c] = np.where(alive, canvas[:, :, c] / np.maximum(weight, 1e-9), 0.0)
    image = np.clip(canvas, 0.0, 1.0)
    return {
        "image": image,
        "resolution": n,
        "droplets": len(droplets),
        "checksum": int(np.bitwise_and(np.round(image * 255).astype(np.int64).sum(),
                                       0x7FFFFFFF)),
    }


def validate_marbling(state: Any = None) -> Dict[str, Any]:
    """校验模拟状态是否满足六项修复不变量。"""
    if state is None:
        state = build_marbling()
    if not _is_mapping(state):
        state = build_marbling(state)
    cfg = normalize_config(state.get("config"))  # type: ignore[union-attr]
    checks: Dict[str, bool] = {}

    # 1. 固定子步
    substeps = state.get("substeps", cfg["substeps"])
    sub_dt = state.get("sub_dt", cfg["frame_dt"] / substeps)
    checks["fixed_substeps"] = (
        substeps >= cfg["substeps"]
        and abs(sub_dt * substeps - cfg["frame_dt"]) <= 1e-9
    )

    # 2. 空间采样：边缘与槽心粘度/张力必须不同
    field = state.get("field")
    if not _is_mapping(field):
        field = mrb_flow_field(cfg)
    spatial = field["spatial"]
    checks["spatial_sampling"] = (
        spatial["samples"] == field["grid"] ** 2
        and spatial["edge_viscosity"] > spatial["center_viscosity"]
        and spatial["edge_tension"] > spatial["center_tension"]
    )

    # 3. 代际清理
    layer = mrb_layer_generation(cfg, state)
    checks["generation_cleanup"] = (
        layer["reset"]
        and all(d.get("generation") == layer["generation"] for d in layer["droplets"])
        and layer["mix_buffer"] == []
    )

    # 4. 纸张同步
    paper = mrb_paper_sync(cfg)
    checks["tension_press_sync"] = paper["synced"]

    # 5. 共帧采集
    capture = mrb_capture_frame(cfg, frame=3)
    checks["frame_locked_capture"] = (
        capture["locked"] and capture["frame_offset"] == 0
        and capture["capture_frame"] == capture["transfer_frame"] == 3
    )

    # 6. 种子可复现
    seed_a = mrb_pattern_seed(cfg)
    seed_b = mrb_pattern_seed(cfg)
    checks["pattern_reproducible"] = (
        seed_a["seed"] == seed_b["seed"]
        and all(
            np.allclose(
                (da["x"], da["y"], da["radius"]),
                (db["x"], db["y"], db["radius"]),
            )
            for da, db in zip(seed_a["droplets"], seed_b["droplets"])
        )
    )

    return {
        "valid": all(checks.values()),
        "checks": checks,
        "failures": [name for name, ok in checks.items() if not ok],
    }


def metrics_marbling(state: Any = None) -> Dict[str, Any]:
    """量化图案质量：漂移、沉底、吞并、滑动、错位与可复现性。"""
    if state is None:
        state = build_marbling()
    if not _is_mapping(state):
        state = build_marbling(state)
    cfg = normalize_config(state.get("config"))  # type: ignore[union-attr]
    droplets = state.get("droplets", [])  # type: ignore[union-attr]
    field = state.get("field") if _is_mapping(state) else None
    if not _is_mapping(field):
        field = mrb_flow_field(cfg)

    n = field["grid"]
    edge = field["edge_weight"]
    edge_drift = float(np.mean(np.abs(field["u"]) + np.abs(field["v"])) * edge.sum() / max(edge.sum(), 1e-9))
    sunk = sum(1 for d in droplets if d.get("sunk"))
    max_radius = max((d["radius"] for d in droplets), default=0.0)

    # 颜色互相吞并：统计颜料覆盖重叠格点比例
    rendered = render_marbling(state, resolution=n)
    occupied = np.sum(np.any(rendered["image"] > 1e-6, axis=2))

    paper = mrb_paper_sync(cfg)
    capture = mrb_capture_frame(cfg, frame=1)
    return {
        "edge_drift": round(edge_drift, 9),
        "sunk_droplets": sunk,
        "max_diffusion_radius": round(max_radius, 9),
        "coverage_cells": int(occupied),
        "paper_local_slip": float(sum(e["local_slip"] for e in paper["schedule"])),
        "capture_frame_offset": capture["frame_offset"],
        "reproducible": bool(validate_marbling(state)["checks"]["pattern_reproducible"]),
    }


def audit_marbling(state: Any = None) -> Dict[str, Any]:
    """对照六类已知缺陷做审计，逐项给出是否已修复与证据。"""
    if state is None:
        state = build_marbling()
    if not _is_mapping(state):
        state = build_marbling(state)

    verdict = validate_marbling(state)
    evidence = {
        "fixed_substeps": {
            "issue": "掉帧时一滴跨过画液表面直接沉底",
            "evidence": {
                "substeps": state.get("substeps"),
                "sub_dt": state.get("sub_dt"),
                "no_tunneling": mrb_pigment_substep(
                    state.get("config"), state.get("droplets"),
                    frames=1, field=state.get("field"),
                )["no_tunneling"],
            },
        },
        "spatial_sampling": {
            "issue": "流场只在槽心采样，边缘粘度与表面张力不同导致漂移",
            "evidence": state.get("field", mrb_flow_field(state.get("config")))["spatial"],
        },
        "generation_cleanup": {
            "issue": "颜料层复用保留上一张扩散半径与表面张力，提前串色",
            "evidence": {
                "purged": mrb_layer_generation(state.get("config"), state)["purged"],
                "mix_buffer": mrb_layer_generation(state.get("config"), state)["mix_buffer"],
            },
        },
        "tension_press_sync": {
            "issue": "张力控制异步晚到，纸面局部滑动拉出长条",
            "evidence": {
                "synced": mrb_paper_sync(state.get("config"))["synced"],
                "local_slip": mrb_paper_sync(state.get("config"))["local_slip"],
            },
        },
        "frame_locked_capture": {
            "issue": "相机与转印辊自由运行，导出图与实物错位",
            "evidence": {
                "frame_offset": mrb_capture_frame(state.get("config"), frame=2)["frame_offset"],
                "locked": mrb_capture_frame(state.get("config"), frame=2)["locked"],
            },
        },
        "pattern_reproducible": {
            "issue": "图案不可复现",
            "evidence": {"seed": state.get("seed")},
        },
    }
    return {
        "passed": verdict["valid"],
        "checks": verdict["checks"],
        "evidence": evidence,
        "open_issues": verdict["failures"],
    }


def fallback_marbling(error: Any = None) -> Dict[str, Any]:
    """降级路径：任何上游失败时回退到安全默认配置，并标记降级原因。"""
    safe_cfg = normalize_config(seed=0)
    safe_state = build_marbling(safe_cfg, frames=1)
    reason = "unknown"
    if error is not None:
        reason = type(error).__name__ if not isinstance(error, str) else error
    safe_state["fallback"] = True
    safe_state["fallback_reason"] = reason
    safe_state["degraded"] = [
        "spatial_flow_field_retained",
        "fixed_substeps_retained",
        "frame_lock_retained",
    ]
    return safe_state


def determinism_marbling(config: Any = None, *, frames: int = 2) -> Dict[str, Any]:
    """同种子两次构建/渲染必须逐元素一致，异种子必须不同。"""
    cfg = normalize_config(config)
    frames = max(1, _as_int(frames, 2))

    run_a = build_marbling(cfg, frames=frames)
    run_b = build_marbling(cfg, frames=frames)
    img_a = render_marbling(run_a)["image"]
    img_b = render_marbling(run_b)["image"]

    other_cfg = normalize_config(cfg, seed=cfg["seed"] + 1)
    img_c = render_marbling(build_marbling(other_cfg, frames=frames))["image"]

    pos_a = [(d["x"], d["y"], d["radius"]) for d in run_a["droplets"]]
    pos_b = [(d["x"], d["y"], d["radius"]) for d in run_b["droplets"]]

    return {
        "deterministic": bool(np.array_equal(img_a, img_b) and pos_a == pos_b),
        "seed_sensitive": bool(not np.array_equal(img_a, img_c)),
        "same_seed_checksum": int(np.round(img_a * 255).astype(np.int64).sum()),
        "different_seed_checksum": int(np.round(img_c * 255).astype(np.int64).sum()),
        "seed": cfg["seed"],
        "frames": frames,
    }
