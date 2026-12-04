"""HW5 - Member 4: build the result tables and graphs from results/member4_eval/*.

    python member4_eval/make_report.py      # run after run_experiments.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "member4_eval"
TAB, FIG = RES / "tables", RES / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(exist_ok=True)

runs = pd.read_csv(RES / "runs.csv")
rounds = pd.read_csv(RES / "rounds.csv")
cms = json.loads((RES / "confusion.json").read_text())
FAMILIES = ["agenttesla", "amadey", "asyncrat", "formbook", "lokibot"]
TRACKS = {"tabular": "Tabular model (HW4 MLP, n=54)", "image": "Image model (CNN, n=48)"}
# The non-DP reference of each track. Image: same code path as DP, with DP switched off.
REF = {"tabular": "baseline", "image": "baseline_pipeline"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
METRICS = ["accuracy", "precision", "recall", "f1"]


def sel(track, group, eps=None, clip=None, delta=None):
    d = runs[(runs.track == track) & (runs.group == group)]
    for col, v in (("eps", eps), ("clip", clip), ("delta", delta)):
        if v is not None:
            d = d[np.isclose(d[col], v, rtol=1e-6, atol=0)]
    assert len(d) == 5, (track, group, eps, clip, delta, len(d))
    return d


def row(label, d, eps_text):
    out = {"configuration": label, "epsilon": eps_text}
    for m in METRICS:
        if d[m].nunique() == 1:                      # no randomness left: all seeds identical
            out[m] = "%.3f" % d[m].mean()
        else:
            out[m] = "%.3f ± %.3f" % (d[m].mean(), d[m].std())
    return out


def md(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    return "\n".join(lines)


sections = []


def table(name, title, rows):
    df = pd.DataFrame(rows)
    df.to_csv(TAB / (name + ".csv"), index=False)
    sections.append("## %s\n\n%s\n" % (title, md(df)))


# ---- 1. main comparison: without DP vs with DP ---------------------------------------
table("t1_tabular_main", "T1. Tabular model: FL without DP (HW4) vs FL with DP-SGD",
      [row("FL without DP (HW4)", sel("tabular", "baseline"), "∞"),
       row("Clipping only (C=1)", sel("tabular", "clip_only"), "∞")]
      + [row("FL + DP-SGD", sel("tabular", "epsilon", eps=e), str(e))
         for e in (50, 16, 8, 4, 2, 1)])
table("t2_image_main", "T2. Image model: FL without DP vs FL with DP-SGD",
      [row("No DP: Adam, batch 16", sel("image", "baseline"), "∞"),
       row("No DP: DP-SGD code, noise and clipping off", sel("image", "baseline_pipeline"), "∞"),
       row("No DP: SGD without momentum (Member 3 'matched')", sel("image", "baseline_sgd"), "∞"),
       row("Clipping only (C=1)", sel("image", "clip_only"), "∞")]
      + [row("FL + DP-SGD", sel("image", "epsilon", eps=e), str(e)) for e in (50, 16, 8, 4, 1)])

# ---- 2. privacy parameters and DP mode (tabular) -------------------------------------
t3 = []
for c in (0.2, 0.5, 1, 2, 5):
    d = sel("tabular", "epsilon", eps=8) if c == 1 else sel("tabular", "clip_norm", clip=c)
    t3.append({**row("C = %g" % c, d, "8"), "delta": "1e-05",
               "noise z": "%.2f" % d.noise_multiplier.mean()})
for dl in (1e-3, 1e-5, 1e-7):
    d = sel("tabular", "epsilon", eps=8) if dl == 1e-5 else sel("tabular", "delta", delta=dl)
    t3.append({**row("δ = %.0e (C=1)" % dl, d, "8"), "delta": "%.0e" % dl,
               "noise z": "%.2f" % d.noise_multiplier.mean()})
table("t3_clip_delta", "T3. Effect of clipping norm C and δ (tabular, ε = 8)", t3)

t4 = [row("DP-SGD (sample-level)", sel("tabular", "epsilon", eps=e), str(e)) for e in (8, 50)]
t4.append(row("Update mode, clipping only", sel("tabular", "update_clip_only"), "∞"))
t4 += [row("Update mode, local noise", sel("tabular", "update_local", eps=e), str(e))
       for e in (8, 50, 1000)]
t4 += [row("Update mode, distributed noise (simulated)",
           sel("tabular", "update_distributed", eps=e), str(e)) for e in (8, 50)]
table("t4_dp_mode", "T4. DP-SGD vs update mode (tabular)", t4)

# ---- 3. training performance ---------------------------------------------------------
t5 = []
for track in TRACKS:
    for label, d in (("No DP", sel(track, REF[track])),
                     ("Clipping only", sel(track, "clip_only")),
                     ("DP-SGD ε=50", sel(track, "epsilon", eps=50)),
                     ("DP-SGD ε=8", sel(track, "epsilon", eps=8)),
                     ("DP-SGD ε=1", sel(track, "epsilon", eps=1))):
        t5.append({"track": track, "configuration": label,
                   "train time, 20 rounds (s, median)": "%.1f" % d.train_seconds.median(),
                   "final train loss": "%.2f" % d.train_loss.mean(),
                   "final test loss": "%.2f" % d.loss.mean(),
                   "parameters sent per client": int(d.n_params.iloc[0])})
table("t5_training", "T5. Training performance", t5)

# ---- 4. per-family metrics (confusion matrices summed over the 5 seeds) --------------


def summed_cm(d):
    return np.sum([cms[r] for r in d.run], axis=0).astype(float)


t6 = []
for track in TRACKS:
    for label, d in (("No DP", sel(track, REF[track])),
                     ("DP-SGD ε=8", sel(track, "epsilon", eps=8))):
        cm = summed_cm(d)
        for i, fam in enumerate(FAMILIES):
            p = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0
            r = cm[i, i] / cm[i].sum()
            t6.append({"track": track, "configuration": label, "family": fam,
                       "precision": "%.2f" % p, "recall": "%.2f" % r,
                       "f1": "%.2f" % (2 * p * r / (p + r) if p + r else 0.0)})
table("t6_per_family", "T6. Per-family metrics, pooled over 5 seeds", t6)

(RES / "TABLES.md").write_text(
    "# HW5 Member 4: result tables\n\nGlobal test set, 20 rounds × 5 local epochs, 3 clients, "
    "FedAvg. Mean ± standard deviation over 5 seeds. Precision, recall and F1 are macro "
    "averages. A value without ± was identical in all 5 seeds.\n\n" + "\n".join(sections))

# ---- figures -------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 170,
                     "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# F1: privacy-utility trade-off
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (track, title) in zip(axes, TRACKS.items()):
    eps = sorted(runs[(runs.track == track) & (runs.group == "epsilon")].eps.unique())
    for m, color, marker, name in (("f1", BLUE, "o", "macro-F1"),
                                   ("accuracy", ORANGE, "s", "accuracy")):
        ds = [sel(track, "epsilon", eps=e) for e in eps]
        ax.errorbar(eps, [d[m].mean() for d in ds], [d[m].std() for d in ds], color=color,
                    marker=marker, ms=6, lw=2, capsize=3, label="DP-SGD " + name)
        ax.axhline(sel(track, REF[track])[m].mean(), color=color, ls="--", lw=1.4,
                   label="No DP " + name)
    ax.axhline(0.2, color=GRAY, ls=":", lw=1.2, label="random guess (5 classes)")
    ax.set_xscale("log")
    ax.set_xticks(eps, ["%g" % e for e in eps])
    ax.minorticks_off()
    ax.set_title(title)
    ax.set_xlabel("privacy budget ε (smaller = more private)")
    ax.set_ylim(0, 0.8)
axes[0].set_ylabel("global test score")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, "fig1_privacy_utility.png")

# F2: convergence per round
STYLES = [("No DP", "#191919", "--", None), ("ε = 50", "#12477f", "-", 50),
          ("ε = 8", BLUE, "-", 8), ("ε = 1", "#8fc0f5", "-", 1)]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
for i, (track, title) in enumerate(TRACKS.items()):
    for label, color, ls, e in STYLES:
        d = sel(track, REF[track]) if e is None else sel(track, "epsilon", eps=e)
        g = rounds[rounds.run.isin(d.run)].groupby("round")
        for j, col in enumerate(("f1", "train_loss")):
            axes[i, j].plot(g[col].mean().index, g[col].mean(), color=color, ls=ls, lw=2,
                            label=label)
    axes[i, 0].set_title(track.capitalize() + " model: test macro-F1")
    axes[i, 1].set_title(track.capitalize() + " model: training loss (log)")
    axes[i, 1].set_yscale("log")
for ax in axes[1]:
    ax.set_xlabel("federated round")
    ax.set_xticks([1, 5, 10, 15, 20])
axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
save(fig, "fig2_convergence.png")

# F3: confusion matrices (row-normalised, pooled over seeds)
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
for i, track in enumerate(TRACKS):
    for j, (label, d) in enumerate((("No DP", sel(track, REF[track])),
                                    ("DP-SGD ε = 8", sel(track, "epsilon", eps=8)))):
        cm = summed_cm(d)
        cm = cm / cm.sum(axis=1, keepdims=True)
        ax = axes[i, j]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for a in range(5):
            for b in range(5):
                ax.text(b, a, "%.2f" % cm[a, b], ha="center", va="center", fontsize=9,
                        color="white" if cm[a, b] > 0.55 else "#191919")
        ax.set_xticks(range(5), FAMILIES, rotation=35, ha="right")
        ax.set_yticks(range(5), FAMILIES)
        ax.set_title("%s model, %s" % (track.capitalize(), label))
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
fig.tight_layout()
save(fig, "fig3_confusion.png")

# F4: clipping norm, delta and DP mode (tabular)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True,
                         gridspec_kw={"width_ratios": [1.2, 0.8, 1.4]})


def points(ax, labels, ds, title):
    x = range(len(ds))
    ax.errorbar(x, [d.f1.mean() for d in ds], [d.f1.std() for d in ds], fmt="o", ms=7,
                color=BLUE, capsize=4)
    for k, d in enumerate(ds):
        ax.annotate("%.2f" % d.f1.mean(), (k, d.f1.mean()), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.4, len(ds) - 0.4)
    ax.axhline(0.2, color=GRAY, ls=":", lw=1.2)
    ax.set_title(title)


points(axes[0], ["0.2", "0.5", "1", "2", "5"],
       [sel("tabular", "epsilon", eps=8) if c == 1 else sel("tabular", "clip_norm", clip=c)
        for c in (0.2, 0.5, 1, 2, 5)], "Clipping norm C (ε = 8)")
points(axes[1], ["1e-3", "1e-5", "1e-7"],
       [sel("tabular", "delta", delta=1e-3), sel("tabular", "epsilon", eps=8),
        sel("tabular", "delta", delta=1e-7)], "δ (ε = 8, C = 1)")
points(axes[2], ["DP-SGD", "update,\nlocal noise", "update,\ndistributed"],
       [sel("tabular", "epsilon", eps=8), sel("tabular", "update_local", eps=8),
        sel("tabular", "update_distributed", eps=8)], "DP mode (ε = 8)")
axes[0].set_ylim(0, 0.5)
axes[0].set_ylabel("test macro-F1")
save(fig, "fig4_parameters.png")
print("\n".join(sections))
