"""覆盖率扫描：给定一组相机配置，逐距离算"塔能看见多少"。

这是仿真器的"出结论"部分——交互程序用来建立直觉，这里用来产出能写进方案的数。

用法
----
    python coverage_sweep.py                     # 扫默认三套配置
    python coverage_sweep.py --out results       # 指定输出目录
    python coverage_sweep.py --config "500,0;600,29.7" --label 双固定

输出
----
    coverage.csv    逐距离逐层数据
    coverage.png    三条曲线的图（可直接贴周报）
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 支持从 simulation 目录直接运行脚本（任务 2 统一处理）。
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from simulation.sim_field import Field, Camera, tower_union_visibility
from simulation.fonts import MPL_FONTS

plt.rcParams["font.sans-serif"] = MPL_FONTS
plt.rcParams["axes.unicode_minus"] = False

#: 默认对比的三套配置：(标签, [(高度 mm, 俯仰角 °), ...], 颜色)
DEFAULT_CONFIGS = [
    ("单相机平视", [(500.0, 0.0)], "#1f6fb2"),
    ("双固定 推荐", [(500.0, 0.0), (600.0, 29.7)], "#2e7d32"),
    ("双固定 大间距", [(500.0, 0.0), (650.0, 26.0)], "#b02a2a"),
]


def make_cameras(field: Field, tower, distance_mm: float, heights_pitches):
    """在"对角线外侧"摆一组相机，全部朝向塔。"""
    cx = (tower.x0 + tower.x1) / 2.0
    cy = (tower.y0 + tower.y1) / 2.0
    d = distance_mm / math.sqrt(2.0)
    yaw = math.degrees(math.atan2(-d, -d))
    cams = []
    for h, p in heights_pitches:
        cams.append(Camera(x=cx + d, y=cy + d, height=h, yaw_deg=yaw, pitch_deg=p,
                           label=f"h{h:.0f}/p{p:+.1f}"))
    return cams


def union_visibility(field: Field, tower, distance_mm: float, heights_pitches) -> dict:
    """按采样点计算多台相机的覆盖并集。"""
    cams = make_cameras(field, tower, distance_mm, heights_pitches)
    info = tower_union_visibility(cams, tower, field)
    per_layer = info["by_layer"]
    return {"fraction": info["fraction"], **{f"l{i}": per_layer[k]
                                             for i, k in enumerate(per_layer)}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="相机覆盖率扫描")
    parser.add_argument("--out", default=".", help="输出目录")
    parser.add_argument("--dist-max", type=float, default=4.0, help="最大距离（米）")
    parser.add_argument("--step", type=float, default=0.1, help="距离步长（米）")
    parser.add_argument("--config", default=None,
                        help='自定义配置，如 "500,0;600,29.7"（高度,俯仰 用分号隔开多台）')
    parser.add_argument("--label", default="自定义", help="自定义配置的名字")
    args = parser.parse_args(argv)

    configs = list(DEFAULT_CONFIGS)
    if args.config:
        pairs = []
        for item in args.config.split(";"):
            h, p = item.split(",")
            pairs.append((float(h), float(p)))
        configs = [(args.label, pairs, "#7b4fbf")]

    field = Field()
    tower = field.reference_tower()
    distances = np.arange(0.4, args.dist_max + 1e-9, args.step)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = {}
    for label, pairs, _color in configs:
        rows = []
        for dist_m in distances:
            info = union_visibility(field, tower, dist_m * 1000.0, pairs)
            rows.append(info)
        table[label] = rows

    # ---- CSV
    csv_path = out_dir / "coverage.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["配置", "距离_m", "总体可见", "塔基", "中段", "塔顶"])
        for label, rows in table.items():
            for dist_m, row in zip(distances, rows):
                writer.writerow([label, f"{dist_m:.2f}", row["fraction"],
                                 row.get("l0"), row.get("l1"), row.get("l2")])
    print(f"已写 {csv_path}")

    # ---- 控制台表格
    print(f"\n{'距离':>6s}" + "".join(f"{lb:>16s}" for lb, _, _ in configs))
    for i, dist_m in enumerate(distances):
        if round(float(dist_m) * 10) % 2:      # 每 0.2 m 打一行，避免浮点取模
            continue
        cells = "".join(f"{table[lb][i]['fraction'] * 100:14.1f}%  " for lb, _, _ in configs)
        print(f"{dist_m:6.2f}{cells}")

    # ---- 画图
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=140)
    for label, _pairs, color in configs:
        ys = [r["fraction"] * 100 for r in table[label]]
        ax.plot(distances, ys, label=label, color=color, linewidth=2.2)
    ax.axhline(95, color="#999999", linestyle="--", linewidth=1)
    ax.axhline(100, color="#cccccc", linewidth=0.8)
    ax.set_xlabel("相机到塔的水平距离（m）")
    ax.set_ylabel("采样覆盖率（%，三层平均）")
    ax.set_title("不同相机配置下的全塔采样覆盖率")
    ax.set_ylim(0, 105)
    ax.set_xlim(distances[0], distances[-1])
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    png_path = out_dir / "coverage.png"
    fig.savefig(png_path)
    print(f"已写 {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
