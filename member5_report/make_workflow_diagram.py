"""HW5 Member 5: draw the system workflow diagram for the report.

Shows the data preparation, one federated round with DP-SGD on each client
and the unchanged FedAvg server. Pure matplotlib, no extra dependencies.

Run from the repository root:
    python member5_report/make_workflow_diagram.py
Output: reports/figures_hw5/workflow.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # no window, file output only
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures_hw5" / "workflow.png"

# Colours: grey = data, blue = client, orange = the two DP steps, green = server.
GREY, GREY_BG = "#5B6770", "#EEF3F7"
BLUE, BLUE_BG = "#2B6CB0", "#F3F8FD"
ORANGE, ORANGE_BG = "#C27C0E", "#FFF4E5"
GREEN, GREEN_BG = "#2F855A", "#EDF7F0"


def box(ax, x, y, w, h, text, edge=GREY, face="white", size=9.5, bold_first=True):
    """Rounded box centred at (x, y); the first text line is set in bold."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.3, edgecolor=edge, facecolor=face, zorder=2))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x, y + h / 2 - 0.2, lines[0], ha="center", va="top",
                fontsize=size, fontweight="bold", zorder=3)
        ax.text(x, y - 0.12, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=size - 0.5, zorder=3, linespacing=1.3)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=3)


def frame(ax, x0, y0, x1, y1, title, color, face, dashed=False):
    """Background frame for one stage (data / client / server)."""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.02,rounding_size=0.2",
                                linewidth=1.2, edgecolor=color, facecolor=face,
                                linestyle="--" if dashed else "-", zorder=0))
    ax.text(x0 + 0.2, y1 - 0.15, title, ha="left", va="top", fontsize=10.5,
            fontweight="bold", color=color, zorder=1)


def arrow(ax, p, q, text=None, dashed=False, rad=0.0, tx=None, ty=None):
    """Arrow from p to q with an optional label at (tx, ty)."""
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.3,
                                linestyle="--" if dashed else "-",
                                shrinkA=2, shrinkB=2,
                                connectionstyle="arc3,rad=%g" % rad))
    if text:
        ax.text(tx, ty, text, fontsize=8.5, color="#33414A", ha="left", va="center")


def main():
    fig, ax = plt.subplots(figsize=(11, 7.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Row 1: data preparation (done once, before training).
    frame(ax, 0.1, 5.75, 11.9, 8.1, "Data preparation (once)", GREY, "#FAFBFC", dashed=True)
    box(ax, 3.0, 7.28, 5.4, 0.8,
        "Tabular track (HW4)\n1,040 API + network features, 269 samples", face=GREY_BG)
    box(ax, 3.0, 6.33, 5.4, 0.8,
        "Image track (HW5)\nfirst 16 KB of each binary as 128×128 PNG, 238 images", face=GREY_BG)
    box(ax, 9.6, 6.8, 3.6, 0.95, "Same split as HW4\nclient 1 | client 2 | client 3\n+ held-out global test set",
        face=GREY_BG)
    arrow(ax, (5.7, 7.28), (7.8, 6.95))
    arrow(ax, (5.7, 6.33), (7.8, 6.65))

    # Row 2: local training with DP-SGD on every client.
    frame(ax, 0.1, 2.85, 11.9, 5.45,
          "Each client k = 1, 2, 3: DP-SGD on its own data (raw data stays local)",
          BLUE, BLUE_BG)
    xs = [1.25, 3.55, 5.75, 8.15, 10.6]
    y2 = 4.35
    box(ax, xs[0], y2, 2.0, 0.95, "① Receive\nglobal weights w_t")
    box(ax, xs[1], y2, 2.1, 0.95, "② Gradients\none per sample: g_i")
    box(ax, xs[2], y2, 1.8, 0.95, "③ Clip\n‖g_i‖ ≤ C = 1", edge=ORANGE, face=ORANGE_BG)
    box(ax, xs[3], y2, 2.3, 0.95, "④ Sum + noise\nN(0, (z·C)²·I), z = 6.38", edge=ORANGE, face=ORANGE_BG)
    box(ax, xs[4], y2, 2.2, 0.95, "⑤ SGD step\nlr 0.25, momentum 0.9\n5 local epochs")
    for a, b, wa, wb in [(0, 1, 2.0, 2.1), (1, 2, 2.1, 1.8), (2, 3, 1.8, 2.3), (3, 4, 2.3, 2.2)]:
        arrow(ax, (xs[a] + wa / 2, y2), (xs[b] - wb / 2, y2))
    box(ax, 7.1, 3.3, 7.0, 0.5,
        "Privacy accountant (Rényi DP): ε after each round, δ = 10⁻⁵, ε = 8 after 20 rounds",
        edge=ORANGE, face=ORANGE_BG, size=8.6, bold_first=False)
    ax.plot([xs[3], xs[3]], [y2 - 0.48, 3.56], color=ORANGE, lw=1.1, ls=":", zorder=1)
    # Data split -> clients (each client reads only its own rows).
    arrow(ax, (9.6, 6.32), (9.6, 5.47))
    ax.text(9.75, 5.6, "each client loads only its own part", fontsize=8.5, color="#33414A",
            va="center")

    # Row 3: server, identical to HW4.
    frame(ax, 0.1, 0.1, 11.9, 2.55, "Server (unchanged from HW4)", GREEN, GREEN_BG)
    y3 = 1.15
    box(ax, 10.3, y3, 2.9, 0.95, "⑦ FedAvg\nw_{t+1} = Σ_k (n_k / n) · w_k", edge=GREEN, face="white")
    box(ax, 6.6, y3, 2.6, 0.95, "⑧ New global model\nw_{t+1}", edge=GREEN, face="white")
    box(ax, 2.4, y3, 3.8, 0.95, "⑨ Evaluate on global test set\naccuracy, precision, recall, macro-F1",
        edge=GREEN, face="white")
    arrow(ax, (8.85, y3), (7.9, y3))
    arrow(ax, (5.3, y3), (4.3, y3))
    arrow(ax, (11.2, y2 - 0.48), (11.2, y3 + 0.48))
    ax.text(11.05, 2.05, "⑥ send noisy weights w_k,\nsample count n_k and ε", fontsize=8.5,
            color="#33414A", ha="right", va="center")
    arrow(ax, (6.6, y3 + 0.48), (xs[0] + 0.2, y2 - 0.48), dashed=True)
    ax.text(5.5, 2.0, "next round (20 rounds)", fontsize=8.5, color="#33414A", ha="right",
            va="center")
    ax.text(6.0, 0.33, "FedAvg only averages already-noisy weights (post-processing), "
            "so the clients' (ε, δ) guarantee still holds.",
            fontsize=8.3, style="italic", color=GREEN, ha="center", va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
