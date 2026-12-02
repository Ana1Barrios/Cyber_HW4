"""HW5 - Member 1: fast IN-PROCESS FedAvg + DP experiments (no network, no Flower server).

Runs the same 3 DP clients as the Flower demo, but calls their fit() directly
and averages the weights here (FedAvg, weighted by n_train). This gives exactly the same
algorithm as demo_dp_fl.py and is handy for comparing many privacy settings quickly.

    python dp_sweep.py --epsilons 1 4 8 16 50 inf     # DP-SGD; inf = HW4 without DP
    python dp_sweep.py --mode update --epsilons 8 50 1000
    python dp_sweep.py --epsilons 8 --clips 0.1 1 5      # effect of the clipping norm
    python dp_sweep.py --epsilons 8 --noise-multiplier 0 # clipping only, no noise (eps = inf)

Output: results/member1_dp/sweep/<config name>/rounds.csv and one summary
line per configuration appended to results/member1_dp/sweep/summary.csv
"""
import argparse
import csv
import time

import numpy as np

import dp_core as D
import dp_fl as DC
from dp_fl import C


def fedavg(results):
    """w_global = sum_k (n_k / n) * w_k  (the HW4 server rule)."""
    total = sum(n for _, n in results)
    return [sum(w[i] * (n / total) for w, n in results) for i in range(len(results[0][0]))]


def run(cfg_kwargs, rounds, local_epochs, name, X_te, y_te):
    # The three FINAL HW4 clients (client1.py, client2.py, client3.py), wrapped with DP.
    clients = [DC.build_dp_client(k, D.DPConfig(**cfg_kwargs), rounds, local_epochs,
                                  run_name="sweep/" + name) for k in (1, 2, 3)]
    weights = C.build_model().get_weights()        # same initial global model as HW4
    evaluator = C.build_model()
    rows, t0 = [], time.time()
    for r in range(1, rounds + 1):
        res = []
        for cl in clients:
            w, n, m = cl.fit(weights, {"server_round": r, "local_epochs": local_epochs})
            res.append((w, n))
        weights = fedavg(res)
        evaluator.set_weights(weights)
        met = C.compute_metrics(evaluator, X_te, y_te)
        eps = max(cl.dp.accountant.epsilon() for cl in clients)
        rows.append({"round": r, "epsilon": eps, **{"test_" + k: v for k, v in met.items()}})
        print("  [%s] round %2d  eps=%6.2f  test acc=%.3f F1=%.3f"
              % (name, r, eps, met["accuracy"], met["f1_macro"]))
    out = DC.RESULTS_DIR / "sweep" / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    z = clients[0].dp.cfg.noise_multiplier
    return {"name": name, "mode": cfg_kwargs["mode"], "target_epsilon": cfg_kwargs["target_epsilon"],
            "final_epsilon": rows[-1]["epsilon"], "delta": cfg_kwargs["delta"],
            "clip_norm": cfg_kwargs["clip_norm"], "noise_multiplier": z, "rounds": rounds,
            "local_epochs": local_epochs, "dp_batch_size": cfg_kwargs["batch_size"],
            "optimizer": cfg_kwargs["optimizer"], "lr": cfg_kwargs["learning_rate"],
            "seconds": round(time.time() - t0, 1),
            **{k: v for k, v in rows[-1].items() if k.startswith("test_")}}


def main():
    ap = DC.add_dp_args(argparse.ArgumentParser())
    ap.add_argument("--epsilons", nargs="+", type=float, default=[8.0])
    ap.add_argument("--clips", nargs="+", type=float, default=None)
    a = ap.parse_args()
    X_te, y_te = C.load_csv("global_test.csv")
    summary_path = DC.RESULTS_DIR / "sweep" / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    for clip in (a.clips or [a.clip]):
        for eps in a.epsilons:
            mode = "none" if np.isinf(eps) else a.mode
            kw = dict(mode=mode, clip_norm=clip, noise_multiplier=a.noise_multiplier,
                      target_epsilon=eps, delta=a.delta, noise_placement=a.noise_placement,
                      seed=a.seed, batch_size=a.dp_batch_size, optimizer=a.optimizer,
                      learning_rate=a.lr,
                      frozen_layers=tuple(a.freeze))
            name = "%s_eps%s_C%g_r%de%d" % (
                a.mode if mode != "none" else "nodp", "inf" if np.isinf(eps) else "%g" % eps,
                clip, a.rounds, a.local_epochs)
            if a.noise_multiplier is not None:
                name += "_z%g" % a.noise_multiplier
            name += "_seed%d" % a.seed
            row = run(kw, a.rounds, a.local_epochs, name, X_te, y_te)
            new = not summary_path.exists()
            with open(summary_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print("==> %s: final eps=%.2f  test acc=%.3f macro-F1=%.3f (%.0fs)"
                  % (name, row["final_epsilon"], row["test_accuracy"], row["test_f1_macro"],
                     row["seconds"]))


if __name__ == "__main__":
    main()
