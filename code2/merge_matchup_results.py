"""Merge escape-model baseline and aligned-pursuer matchup results."""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_DIR = os.path.join(PROJECT_DIR, "code2", "graph")
DEFAULT_LEGACY_DIR = os.path.join(
    GRAPH_DIR,
    "v26_uniform8_v25_100_matchups",
)
DEFAULT_NEW_DIR = os.path.join(
    GRAPH_DIR,
    "v26_aligned_pursuit_100",
)
DEFAULT_OUTPUT_DIR = os.path.join(
    GRAPH_DIR,
    "v26_escape_pursuit_merged",
)


MATCHUPS = (
    {
        "pursuer": "固定追击",
        "escaper": "模型逃逸（v25）",
        "source_dir": "legacy",
        "source_file": (
            "matchup_escape_env_stage9_escaper_vs_fixed_pursuer.json"
        ),
        "pursuer_kind": "fixed_rule_pursuit",
        "escaper_kind": "trained_mappo_escape",
    },
    {
        "pursuer": "规则追击",
        "escaper": "模型逃逸（v25）",
        "source_dir": "legacy",
        "source_file": (
            "matchup_escape_env_stage9_escaper_vs_rule_pursuer.json"
        ),
        "pursuer_kind": "rule_pursuit",
        "escaper_kind": "trained_mappo_escape",
    },
    {
        "pursuer": "旧模型追击",
        "escaper": "模型逃逸（v25）",
        "source_dir": "legacy",
        "source_file": "matchup_escape_env_stage9.json",
        "pursuer_kind": "old_mappo_pursuit",
        "escaper_kind": "trained_mappo_escape",
    },
    {
        "pursuer": "新对齐模型追击",
        "escaper": "固定逃逸",
        "source_dir": "new",
        "source_file": (
            "matchup_escape_env_stage9_pursuer_vs_fixed_escaper.json"
        ),
        "pursuer_kind": "aligned_mappo_pursuit",
        "escaper_kind": "fixed_escape",
    },
    {
        "pursuer": "新对齐模型追击",
        "escaper": "规则逃逸",
        "source_dir": "new",
        "source_file": (
            "matchup_escape_env_stage9_pursuer_vs_rule_escaper.json"
        ),
        "pursuer_kind": "aligned_mappo_pursuit",
        "escaper_kind": "rule_escape",
    },
    {
        "pursuer": "新对齐模型追击",
        "escaper": "模型逃逸（v25）",
        "source_dir": "new",
        "source_file": "matchup_escape_env_stage9.json",
        "pursuer_kind": "aligned_mappo_pursuit",
        "escaper_kind": "trained_mappo_escape",
    },
)

PURSUER_LABELS_EN = {
    "fixed_rule_pursuit": "Fixed rule pursuit",
    "rule_pursuit": "Rule pursuit",
    "old_mappo_pursuit": "Legacy MAPPO pursuit",
    "aligned_mappo_pursuit": "Aligned MAPPO pursuit",
}

ESCAPER_LABELS_EN = {
    "trained_mappo_escape": "MAPPO escape v25",
    "fixed_escape": "Fixed escape",
    "rule_escape": "Rule escape",
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Merge six Stage-9 matchup summaries."
    )
    parser.add_argument(
        "--legacy-dir",
        default=DEFAULT_LEGACY_DIR,
    )
    parser.add_argument("--new-dir", default=DEFAULT_NEW_DIR)
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
    )
    return parser


def load_summary(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing matchup result: {path}")
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    required = (
        "episodes",
        "pursuer_wins",
        "escaper_wins",
        "escaper_win_rate",
        "escaper_win_rate_ci95_low",
        "escaper_win_rate_ci95_high",
        "distance_escape_rate",
        "mean_steps",
        "mean_min_dist",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(
            f"{path} lacks summary fields: {', '.join(missing)}"
        )
    return payload


def collect_rows(legacy_dir, new_dir):
    rows = []
    for matchup in MATCHUPS:
        source_dir = (
            legacy_dir
            if matchup["source_dir"] == "legacy"
            else new_dir
        )
        source_path = os.path.join(
            source_dir,
            matchup["source_file"],
        )
        summary = load_summary(source_path)
        rows.append(
            {
                "pursuer": matchup["pursuer"],
                "escaper": matchup["escaper"],
                "pursuer_kind": matchup["pursuer_kind"],
                "escaper_kind": matchup["escaper_kind"],
                "episodes": int(summary["episodes"]),
                "pursuer_wins": int(summary["pursuer_wins"]),
                "escaper_wins": int(summary["escaper_wins"]),
                "escaper_win_rate": float(
                    summary["escaper_win_rate"]
                ),
                "escaper_win_rate_ci95_low": float(
                    summary["escaper_win_rate_ci95_low"]
                ),
                "escaper_win_rate_ci95_high": float(
                    summary["escaper_win_rate_ci95_high"]
                ),
                "distance_escape_rate": float(
                    summary["distance_escape_rate"]
                ),
                "mean_steps": float(summary["mean_steps"]),
                "mean_min_dist": float(
                    summary["mean_min_dist"]
                ),
                "source_json": os.path.relpath(
                    source_path,
                    PROJECT_DIR,
                ),
            }
        )
    return rows


def write_json(path, rows, legacy_dir, new_dir):
    payload = {
        "title": "Stage 9 逃逸模型追逃评测汇总",
        "episodes_per_matchup": 100,
        "environment": "code2/train.py",
        "stage": 9,
        "scenario_mode": "mixed",
        "red_spawn_distribution": "uniform",
        "special_obstacle_reduction": 0,
        "obstacles": 8,
        "legacy_dir": os.path.relpath(legacy_dir, PROJECT_DIR),
        "new_dir": os.path.relpath(new_dir, PROJECT_DIR),
        "rows": rows,
    }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_csv(path, rows):
    fields = (
        "pursuer",
        "escaper",
        "episodes",
        "pursuer_wins",
        "escaper_wins",
        "escaper_win_rate",
        "escaper_win_rate_ci95_low",
        "escaper_win_rate_ci95_high",
        "distance_escape_rate",
        "mean_steps",
        "mean_min_dist",
        "pursuer_kind",
        "escaper_kind",
        "source_json",
    )
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    lines = [
        "# Stage 9 追逃评测汇总",
        "",
        (
            "统一条件：100 局/组，`mixed` 场景，红球 `uniform` "
            "生成，8 个障碍，`special_obstacle_reduction=0`。"
        ),
        "",
        (
            "| 追击策略 | 逃逸策略 | 局数 | 追击胜 | 逃逸胜 | "
            "逃逸胜率 | 95% CI | 距离逃逸率 | 平均步数 | "
            "平均最小距离 |"
        ),
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        ci_text = (
            f"{row['escaper_win_rate_ci95_low'] * 100:.1f}"
            "-"
            f"{row['escaper_win_rate_ci95_high'] * 100:.1f}%"
        )
        lines.append(
            f"| {row['pursuer']} | {row['escaper']} | "
            f"{row['episodes']} | {row['pursuer_wins']} | "
            f"{row['escaper_wins']} | "
            f"{row['escaper_win_rate'] * 100:.1f}% | {ci_text} | "
            f"{row['distance_escape_rate'] * 100:.1f}% | "
            f"{row['mean_steps']:.1f} | "
            f"{row['mean_min_dist']:.3f} |"
        )
    lines.extend(
        [
            "",
            (
                "距离逃逸率定义为整局最小追逃距离始终未进入 "
                "1.1 m 捕获半径的比例。"
            ),
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_plot(path, rows):
    labels = [
        (
            f"{PURSUER_LABELS_EN[row['pursuer_kind']]}\n"
            f"vs {ESCAPER_LABELS_EN[row['escaper_kind']]}"
        )
        for row in rows
    ]
    indices = np.arange(len(rows))
    escaper_rates = np.array(
        [row["escaper_win_rate"] for row in rows]
    )
    distance_rates = np.array(
        [row["distance_escape_rate"] for row in rows]
    )

    figure, axis = plt.subplots(figsize=(14, 7))
    width = 0.36
    first = axis.bar(
        indices + width / 2,
        escaper_rates,
        width,
        label="Escaper win rate",
        color="#D95D39",
    )
    second = axis.bar(
        indices - width / 2,
        distance_rates,
        width,
        label="Distance escape rate",
        color="#3B82A0",
    )
    for bars in (first, second):
        for bar in bars:
            value = bar.get_height()
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value * 100:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    axis.set_title(
        "Stage 9 Escape Model Matchups (100 episodes each)"
    )
    axis.set_ylabel("Rate")
    axis.set_ylim(0.0, 1.08)
    axis.set_xticks(indices)
    axis.set_xticklabels(labels, fontsize=8)
    axis.yaxis.set_major_formatter(
        PercentFormatter(1.0)
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = collect_rows(args.legacy_dir, args.new_dir)

    stem = "stage9_escape_pursuit_merged"
    json_path = os.path.join(args.output_dir, stem + ".json")
    csv_path = os.path.join(args.output_dir, stem + ".csv")
    markdown_path = os.path.join(
        args.output_dir,
        stem + ".md",
    )
    plot_path = os.path.join(args.output_dir, stem + ".png")

    write_json(
        json_path,
        rows,
        args.legacy_dir,
        args.new_dir,
    )
    write_csv(csv_path, rows)
    write_markdown(markdown_path, rows)
    write_plot(plot_path, rows)

    print(f"json={json_path}")
    print(f"csv={csv_path}")
    print(f"markdown={markdown_path}")
    print(f"plot={plot_path}")


if __name__ == "__main__":
    main()
