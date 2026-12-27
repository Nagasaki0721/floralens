"""Generate the system-flow and network-architecture diagrams for the report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GREEN_DARK = "#284b35"
GREEN = "#416f4e"
GREEN_SOFT = "#e8efdf"
GOLD = "#ca9a3f"
GOLD_SOFT = "#f7ecd4"
INK = "#25342a"
MUTED = "#66705f"
PAPER = "#fffdf7"


def configure_font() -> None:
    for candidate in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            font_manager.fontManager.addfont(candidate)
            name = font_manager.FontProperties(fname=candidate).get_name()
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def box(
    ax,
    x,
    y,
    w,
    h,
    title,
    detail="",
    face=PAPER,
    edge="#b8c4ab",
    title_color=INK,
    detail_color=MUTED,
    title_size=10.5,
    detail_size=8.2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.15,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(patch)
    if detail:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=title_size, color=title_color, weight="semibold", zorder=3)
        ax.text(x + w / 2, y + h * 0.31, detail, ha="center", va="center", fontsize=detail_size, color=detail_color, linespacing=1.45, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, color=title_color, weight="semibold", zorder=3)


def arrow(ax, start, end, color=GREEN, style="-|>", width=1.35, dashed=False, connection="arc3,rad=0"):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=12,
        linewidth=width,
        color=color,
        linestyle=(0, (4, 3)) if dashed else "solid",
        connectionstyle=connection,
        zorder=1,
    )
    ax.add_patch(patch)


def draw_system_flow() -> None:
    metadata = json.loads((PROJECT_ROOT / "dataset/dataset_metadata.json").read_text(encoding="utf-8"))
    selected = metadata.get("selected_total", 1000)
    train_n = metadata.get("split_totals", {}).get("train", 700)
    val_n = metadata.get("split_totals", {}).get("val", 150)
    test_n = metadata.get("split_totals", {}).get("test", 150)
    fig, ax = plt.subplots(figsize=(13.6, 7.6), dpi=210)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    fig.patch.set_facecolor("#ffffff")

    ax.add_patch(FancyBboxPatch((0.012, 0.56), 0.976, 0.415, boxstyle="round,pad=0.008,rounding_size=0.025", linewidth=0, facecolor="#f7f4e9", zorder=0))
    ax.add_patch(FancyBboxPatch((0.012, 0.02), 0.976, 0.49, boxstyle="round,pad=0.008,rounding_size=0.025", linewidth=0, facecolor="#f0f4e8", zorder=0))
    ax.text(0.026, 0.958, "离线训练链路", fontsize=12, color=GREEN_DARK, weight="bold")
    ax.text(0.026, 0.494, "在线推理链路", fontsize=12, color=GREEN_DARK, weight="bold")

    y_top, h_top, w_top = 0.72, 0.165, 0.165
    xs = [0.035, 0.222, 0.409, 0.596, 0.783]
    top = [
        ("公开真实数据", "TensorFlow Flowers\n3,670 张 · 5 类\nCC-BY 2.0", "#fffaf0", "#c9b98f"),
        ("审计与去重", "SHA-256 哈希去重\n每类固定种子抽 200 张\n合计 " + f"{selected} 张", PAPER, "#b8c7a5"),
        ("独立分层划分", f"训练 {train_n} / 验证 {val_n}\n测试 {test_n}\n无跨集合重复", PAPER, "#b8c7a5"),
        ("PyTorch 训练", "E1 自定义 CNN\nE2 冻结主干\nE3 全量微调", "#eef4e6", "#7f9a71"),
        ("TensorBoard", "Loss / Accuracy\nF1 / LearningRate\n3 组日志", "#fbf1dc", "#d3ae64"),
    ]
    for x, (title, detail, face, edge) in zip(xs, top):
        box(ax, x, y_top, w_top, h_top, title, detail, face=face, edge=edge, title_size=10.3, detail_size=7.8)
    for left, right in zip(xs, xs[1:]):
        arrow(ax, (left + w_top + 0.005, y_top + h_top / 2), (right - 0.006, y_top + h_top / 2))

    # Model selection path.
    box(
        ax,
        0.388,
        0.595,
        0.37,
        0.105,
        "验证集选优：Macro-F1 最高 Epoch",
        "导出 models/best_model.pth 与 model_config.json",
        face="#fff9e9",
        edge="#c7a557",
        title_size=10.0,
        detail_size=8.1,
    )
    arrow(ax, (0.678, 0.72), (0.612, 0.702), color=GOLD, connection="arc3,rad=-0.12")
    arrow(ax, (0.573, 0.598), (0.573, 0.455), color=GOLD, width=1.5)

    y_bot, h_bot, w_bot = 0.22, 0.17, 0.205
    bx = [0.035, 0.272, 0.509, 0.746]
    bottom = [
        ("用户输入", "上传照片 / 摄像头\nJPG · PNG · WEBP\n≤ 8 MB", PAPER, "#b8c7a5"),
        ("Flask API", "/health  /model-info\n/predict\n格式与尺寸校验", "#eef4e6", "#7f9a71"),
        ("PyTorch 实时推理", "ResNet18 best_model.pth\n预处理 → 前向 → Softmax\nTop-3 + 置信度 + 耗时", "#fbf1dc", "#d3ae64"),
        ("前端结果展示", "类别 / 置信度 / Top-3\n推理耗时 / 模型状态\n再次预测 / 重新选择", PAPER, "#b8c7a5"),
    ]
    for x, (title, detail, face, edge) in zip(bx, bottom):
        box(ax, x, y_bot, w_bot, h_bot, title, detail, face=face, edge=edge, title_size=10.3, detail_size=7.7)
    for left, right in zip(bx, bx[1:]):
        arrow(ax, (left + w_bot + 0.006, y_bot + h_bot / 2), (right - 0.006, y_bot + h_bot / 2))
    arrow(ax, (0.430, 0.592), (0.610, 0.392), color=GOLD, dashed=True, connection="arc3,rad=0.12")
    ax.text(0.513, 0.443, "加载权重", fontsize=8.5, color="#9a7936", ha="center", va="center")

    ax.text(0.5, 0.078, "所有指标来自实际训练与测试日志；不存在写死预测结果或静态替代前端。", ha="center", va="center", fontsize=9, color="#7a8275")
    fig.savefig(FIG_DIR / "system_flow.png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def draw_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.2), dpi=210)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    fig.patch.set_facecolor("#ffffff")

    ax.text(0.5, 0.965, "FlowerResNet18：在 ImageNet 预训练 ResNet18 上替换分类头", ha="center", va="center", fontsize=13, color=GREEN_DARK, weight="bold")

    w, h = 0.145, 0.17
    y1, y2 = 0.64, 0.26
    xs = [0.025, 0.199, 0.373, 0.547, 0.721]
    row1 = [
        ("输入", "RGB 3×224×224", "#f7f3e6", "#b7a97f"),
        ("Conv 7×7", "64 通道 / stride 2", "#edf3e5", "#9eb58e"),
        ("MaxPool 3×3", "stride 2", "#edf3e5", "#9eb58e"),
        ("Layer 1", "2×BasicBlock\n64@56×56", "#e5efdb", "#869d76"),
        ("Layer 2", "2×BasicBlock\n128@28×28", "#dbe9cd", "#789269"),
    ]
    row2 = [
        ("Layer 3", "2×BasicBlock\n256@14×14", "#cfe1be", "#6b865d"),
        ("Layer 4", "2×BasicBlock\n512@7×7", "#c2d8ad", "#5e7951"),
        ("AdaptiveAvgPool", "512 维特征", "#f5e7c8", "#c3a057"),
        ("Dropout", "p = 0.30", "#f5e7c8", "#c3a057"),
        ("Linear → 5 类", "Softmax 输出\n五类概率", "#f2ddaf", "#b99138"),
    ]
    for x, (title, detail, face, edge) in zip(xs, row1):
        box(ax, x, y1, w, h, title, detail, face=face, edge=edge, title_size=10.5, detail_size=8.3)
    for left, right in zip(xs, xs[1:]):
        arrow(ax, (left + w + 0.006, y1 + h / 2), (right - 0.006, y1 + h / 2), color="#5e7951")

    # Serpentine layout: continue below Layer 2 and read the head right-to-left.
    for x, (title, detail, face, edge) in zip(reversed(xs), row2):
        box(ax, x, y2, w, h, title, detail, face=face, edge=edge, title_size=10.5, detail_size=8.3)
    for index in range(len(row2) - 1):
        start_x = xs[4 - index] - 0.006
        end_x = xs[3 - index] + w + 0.006
        arrow(ax, (start_x, y2 + h / 2), (end_x, y2 + h / 2), color="#5e7951")

    # Straight connection from Layer 2 to Layer 3.
    arrow(ax, (0.800, y1 - 0.006), (0.800, y2 + h + 0.006), color="#5e7951")
    ax.text(0.815, 0.51, "继续", fontsize=9.2, color="#75806c", ha="left", va="center")

    ax.text(
        0.5,
        0.105,
        "Layer 1–4 由 8 个 BasicBlock 残差块堆叠；总参数量约 11.18 M（以五类输出计）。\n"
        "E2 只训练分类头，E3 解冻全部参数微调。",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#6e7768",
        linespacing=1.5,
    )
    fig.savefig(FIG_DIR / "model_architecture.png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    configure_font()
    draw_system_flow()
    draw_architecture()
    print("Wrote figures/system_flow.png and figures/model_architecture.png")


if __name__ == "__main__":
    main()
