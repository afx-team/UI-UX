#!/usr/bin/env python3
"""Render the UXBench leaderboard as a publication-quality grouped horizontal bar chart.

Usage:
    python cookbook/plot_benchmark.py            # writes assets/Benchmark.png (+ .pdf)

The figure groups models into Instruction-tuned and Reasoning families, sorts each
group by accuracy, highlights UI-UX (ours) and marks post-publication (2026) entries
with a dagger.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

# --- Data ---------------------------------------------------------------------
# (display name, UXBench avg, group, is_post_publication, is_ours)
ROWS = [
    ("Llava3-Next",               0.1200, "Instruction-tuned", False, False),
    ("InternVL-3",                0.2875, "Instruction-tuned", False, False),
    ("InternVL-3.5 (2B)",         0.4888, "Instruction-tuned", False, False),
    ("MiniCPM-V-4.5",             0.5086, "Instruction-tuned", False, False),
    ("Qwen2.5-VL",                0.5482, "Instruction-tuned", False, False),
    ("Qwen3-VL (235B)",           0.5600, "Instruction-tuned", False, False),
    ("GLM-4.1-Thinking",          0.2813, "Reasoning",         False, False),
    ("InternVL-3.5 (4B)",         0.4888, "Reasoning",         False, False),
    ("Qwen3-VL-Thinking (4B)",    0.5254, "Reasoning",         False, False),
    ("MimoVL-0528",               0.5438, "Reasoning",         False, False),
    ("Qwen3-VL-Thinking (235B)",  0.5854, "Reasoning",         False, False),
    ("Claude-4-Sonnet",           0.6238, "Reasoning",         False, False),
    ("Claude-3.7-Sonnet",         0.6488, "Reasoning",         False, False),
    ("Claude-4.5-Sonnet",         0.6550, "Reasoning",         False, False),
    ("Kimi-2.6",                  0.6930, "Reasoning",         True,  False),
    ("Claude-Opus-4.6",           0.7110, "Reasoning",         True,  False),
    ("Claude-Opus-4.8",           0.7290, "Reasoning",         True,  False),
    ("UI-UX (ours, 4B)",          0.7963, "Reasoning",         False, True),
]

# --- Palette (colorblind-safe) ------------------------------------------------
C_INSTRUCT = "#9DB4C0"   # muted slate
C_REASON   = "#4C78A8"   # blue
C_POST     = "#F2A900"   # amber  (post-publication frontier models)
C_OURS     = "#D1495B"   # red    (UI-UX)
C_4B_EDGE  = "#263238"   # dark outline for same-scale 4B comparisons
TEXT       = "#1A1A1A"
GRID       = "#D9D9D9"
BASE_NAME  = "Qwen3-VL-Thinking (4B)"
SAME_SCALE_4B = {"InternVL-3.5 (4B)", BASE_NAME, "UI-UX (ours, 4B)"}
DISPLAY_NAMES = {
    "Llava3-Next": "LLaVA-NeXT",
    "InternVL-3": "InternVL3",
    "InternVL-3.5 (2B)": "InternVL3.5 (2B)",
    "MiniCPM-V-4.5": "MiniCPM-V 4.5",
    "Qwen2.5-VL": "Qwen2.5-VL",
    "Qwen3-VL (235B)": "Qwen3-VL (235B)",
    "GLM-4.1-Thinking": "GLM-4.1V-Thinking",
    "InternVL-3.5 (4B)": "InternVL3.5 (4B)",
    "Qwen3-VL-Thinking (4B)": "Qwen3-VL-Thinking (4B)",
    "MimoVL-0528": "MiMo-VL-0528",
    "Qwen3-VL-Thinking (235B)": "Qwen3-VL-Thinking (235B)",
    "Claude-4-Sonnet": "Claude 4 Sonnet",
    "Claude-3.7-Sonnet": "Claude 3.7 Sonnet",
    "Claude-4.5-Sonnet": "Claude Sonnet 4.5",
    "Kimi-2.6": "Kimi 2.6",
    "Claude-Opus-4.6": "Claude Opus 4.6",
    "Claude-Opus-4.8": "Claude Opus 4.8",
    "UI-UX (ours, 4B)": "UI-UX (ours, 4B)",
}


def _bar_color(group: str, post: bool, ours: bool) -> str:
    if ours:
        return C_OURS
    if post:
        return C_POST
    return C_REASON if group == "Reasoning" else C_INSTRUCT


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out_png = repo / "assets" / "Benchmark.png"

    # Order: Reasoning group on top (ends at UI-UX), Instruction-tuned below.
    # Within each group sort ascending so bars grow downward-to-up nicely.
    reasoning = sorted([r for r in ROWS if r[2] == "Reasoning"], key=lambda r: r[1])
    instruct = sorted([r for r in ROWS if r[2] == "Instruction-tuned"], key=lambda r: r[1])

    # Build plotting order bottom->top: instruct first, gap, reasoning, UI-UX last (top).
    ordered = instruct + reasoning  # ascending; reasoning ends with UI-UX at top
    def _label(r):
        name = DISPLAY_NAMES.get(r[0], r[0]) + ("  ·  base" if r[0] == BASE_NAME else "")
        return name + (" †" if r[3] else "") + (" ★" if r[4] else "")

    labels = [_label(r) for r in ordered]
    values = [r[1] for r in ordered]
    colors = [_bar_color(r[2], r[3], r[4]) for r in ordered]

    # y positions with a visual gap between the two groups
    y = []
    pos = 0.0
    for i, r in enumerate(ordered):
        if i == len(instruct):  # boundary between groups
            pos += 1.1
        y.append(pos)
        pos += 1.0

    try:
        plt.rcParams["font.family"] = "DejaVu Sans"
    except Exception:
        pass
    plt.rcParams.update({
        "font.size": 11,
        "axes.edgecolor": "#666666",
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(12.0, 8.2), dpi=200)

    bars = ax.barh(y, values, height=0.74, color=colors,
                   edgecolor="white", linewidth=0.6, zorder=3)

    # Emphasize the same-scale 4B comparison set; mark the base with hatching.
    for bar, r in zip(bars, ordered):
        if r[0] in SAME_SCALE_4B:
            bar.set_edgecolor(C_4B_EDGE)
            bar.set_linewidth(1.5 if not r[4] else 1.9)
        if r[0] == BASE_NAME:
            bar.set_hatch("///")

    # Value labels
    for yi, v, r in zip(y, values, ordered):
        ax.text(v + 0.008, yi, f"{v:.4f}", va="center", ha="left",
                fontsize=9.5, color=TEXT,
                fontweight="bold" if r[4] else "normal", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    # Bold the UI-UX tick label
    for tick, r in zip(ax.get_yticklabels(), ordered):
        if r[4]:
            tick.set_fontweight("bold")
            tick.set_color(C_OURS)

    ax.set_xlim(0, 0.92)
    ax.set_xlabel("UXBench Accuracy", fontsize=12, labelpad=8)
    ax.set_title("Model Performance on UXBench",
                 fontsize=15, fontweight="bold", pad=28)
    ax.text(0.0, 1.018, "2,000 VQA samples · 8 tasks · 3 dimensions",
            transform=ax.transAxes, fontsize=10, color="#666666")
    ax.text(0.0, 0.982, "UI-UX improves over its 4B base by +27.09 percentage points (0.5254 → 0.7963).",
            transform=ax.transAxes, fontsize=9.5, color=C_4B_EDGE,
            fontweight="bold")

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Group labels on the left margin
    inst_mid = sum(y[:len(instruct)]) / len(instruct)
    reas_mid = sum(y[len(instruct):]) / len(reasoning)
    ax.text(-0.62, inst_mid, "Instruction-tuned", rotation=90,
            transform=ax.get_yaxis_transform(), va="center", ha="center",
            fontsize=10, color="#555555", fontweight="bold")
    ax.text(-0.62, reas_mid, "Reasoning", rotation=90,
            transform=ax.get_yaxis_transform(), va="center", ha="center",
            fontsize=10, color="#555555", fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor=C_OURS, label="UI-UX (ours, CVPR 2026)"),
        Patch(facecolor="white", edgecolor=C_4B_EDGE,
              label="Same-scale 4B models"),
        Patch(facecolor=C_REASON, edgecolor=C_4B_EDGE, hatch="///",
              label="4B base model"),
        Patch(facecolor=C_POST, label="Frontier models (post-publication, 2026) †"),
        Patch(facecolor=C_REASON, label="Reasoning models"),
        Patch(facecolor=C_INSTRUCT, label="Instruction-tuned models"),
    ]
    ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1.04, 0.5),
              ncol=1, frameon=True, fontsize=9, framealpha=0.95,
              edgecolor="#CCCCCC", borderaxespad=0.0)

    fig.subplots_adjust(left=0.36, right=0.68, bottom=0.1, top=0.88)
    fig.savefig(out_png, bbox_inches="tight", dpi=200)
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {out_png} and {out_png.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
