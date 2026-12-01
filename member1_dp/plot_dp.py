"""HW5 - Member 1: figures for the privacy configuration (run after dp_sweep.py).

    python member1_dp/plot_dp.py

Reads results/member1_dp/sweep/summary.csv and results/member1_dp/epsilon_per_round_default.csv
and writes results/member1_dp/figures/{f1_vs_epsilon.png, epsilon_per_round.png}.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(os.environ.get("HW4_ROOT", Path(__file__).resolve().parent.parent))
RES = Path(os.environ.get("HW5_RESULTS_DIR", ROOT / "results" / "member1_dp"))
FIG = RES / "figures"
BLUE, INK, GREY = "#257de0", "#191919", "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(RES / "sweep" / "summary.csv").drop_duplicates("name", keep="last")
    dp = s[(s["mode"] == "dpsgd") & s["name"].str.contains("seed[123]$") & ~s["name"].str.contains("_z")]
    g = dp.groupby("target_epsilon")["test_f1_macro"].agg(["mean", "min", "max"]).reset_index()
    nodp = s[s["mode"] == "none"]["test_f1_macro"].mean()
    cliponly = s[s["name"].str.contains("_z0_")]["test_f1_macro"].mean()

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    style(ax)
    ax.fill_between(g["target_epsilon"], g["min"], g["max"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(g["target_epsilon"], g["mean"], color=BLUE, lw=2, marker="o", ms=6)
    for _, r in g.iterrows():
        ax.annotate("%.2f" % r["mean"], (r["target_epsilon"], r["mean"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=INK)
    for y, lab, x, ha, dy in ((nodp, "FL without DP (HW4) %.2f" % nodp, 1.02, "left", 0.012),
                              (cliponly, "clipping only, no noise %.2f" % cliponly, 1.02, "left",
                               0.012),
                              (0.2, "chance (5 families)", 50, "right", -0.035)):
        ax.axhline(y, color=GREY, lw=1, ls="--")
        ax.text(x, y + dy, lab, color=GREY, fontsize=8, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks(g["target_epsilon"])
    ax.set_xticklabels(["%g" % e for e in g["target_epsilon"]])
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("privacy budget ε for the whole training (δ = 1e-5), log scale")
    ax.set_ylabel("macro-F1 on global test (n = 54)")
    ax.set_title("DP-SGD federated model: macro-F1 vs. ε (mean of 3 seeds, band = min–max)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "f1_vs_epsilon.png")

    e = pd.read_csv(RES / "epsilon_per_round_default.csv")
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=150)
    style(ax)
    ax.plot(e["round"], e["epsilon"], color=BLUE, lw=2, marker="o", ms=4)
    ax.set_xlabel("FL round")
    ax.set_ylabel("ε spent so far")
    ax.set_xticks(range(0, 21, 5))
    ax.set_title("Privacy budget spent per round (default config, target ε = 8)", fontsize=10,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "epsilon_per_round.png")
    print(g.round(3).to_string(index=False))
    print("no DP %.3f, clipping only %.3f -> figures in %s" % (nodp, cliponly, FIG))


if __name__ == "__main__":
    main()
