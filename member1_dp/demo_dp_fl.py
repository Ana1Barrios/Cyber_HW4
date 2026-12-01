"""HW5 - Member 1: DEMO of federated learning with differential privacy over real gRPC.

Same as the final HW4 run (member4_server/server.py: Flower FedAvg server + the three
independent clients), except that the three clients are started through dp_client.py, so
each of them trains with DP and only sends DP-protected weights. The SERVER IS UNCHANGED:
plain FedAvg; it also logs the epsilon reported by the clients after every round.

    python member1_dp/demo_dp_fl.py                          # DP-SGD, epsilon = 8, 20 rounds
    python member1_dp/demo_dp_fl.py --rounds 3               # quick smoke test
    python member1_dp/demo_dp_fl.py --target-epsilon 50      # weaker privacy
    python member1_dp/demo_dp_fl.py --mode none              # = HW4 without DP (baseline)

Outputs (results/member1_dp/<run name>/):
    server_rounds.csv   per round: global-test metrics + epsilon spent by the clients
    final_metrics.json  final global model on global_test + the full DP configuration
    global_model.keras  final global model
    client<k>_rounds.csv local log of every client (train loss, clipping, epsilon)
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import flwr as fl
from flwr.common import ndarrays_to_parameters

import dp_fl
from dp_fl import C

HERE = Path(__file__).resolve().parent


def weighted_average(results):
    """Aggregate client metrics weighted by their sample counts (as in server.py)."""
    total = sum(n for n, _ in results)
    keys = {k for _, m in results for k, v in m.items() if isinstance(v, (int, float))}
    out = {k: sum(n * m[k] for n, m in results if k in m) / total for k in sorted(keys)}
    if any("epsilon" in m for _, m in results):          # report the WORST client epsilon
        out["epsilon_max"] = max(m.get("epsilon", -1) for _, m in results)
    return out


def main():
    ap = dp_fl.add_dp_args(argparse.ArgumentParser())
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args()
    run = a.run_name or ("demo_%s_eps%s" % (a.mode, "inf" if a.mode == "none"
                                            else "%g" % a.target_epsilon))
    out = dp_fl.RESULTS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    address = "127.0.0.1:%d" % a.port
    history = {}
    X_te, y_te = C.load_csv("global_test.csv")
    global_model = C.build_model()                       # same initial weights as HW4

    def evaluate_global(server_round, parameters, config):
        """Evaluate the aggregated (DP) global model on the held-out global test set."""
        global_model.set_weights(parameters)
        m = C.compute_metrics(global_model, X_te, y_te)
        history.setdefault(server_round, {"round": server_round}).update(
            {"global_test_" + k: v for k, v in m.items()})
        print("[server] round %2d: global accuracy=%.3f macro-F1=%.3f"
              % (server_round, m["accuracy"], m["f1_macro"]), flush=True)
        return m["loss"], {k: v for k, v in m.items() if k != "loss"}

    strategy = fl.server.strategy.FedAvg(           # identical to member4_server/server.py
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=3, min_evaluate_clients=3, min_available_clients=3,
        initial_parameters=ndarrays_to_parameters(global_model.get_weights()),
        on_fit_config_fn=lambda r: {"server_round": r, "local_epochs": a.local_epochs,
                                    "batch_size": C.BATCH_SIZE},
        on_evaluate_config_fn=lambda r: {"server_round": r},
        evaluate_fn=evaluate_global,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    # The same DP options are passed to every client (they must agree on rounds and epsilon).
    dp_args = ["--mode", a.mode, "--target-epsilon", str(a.target_epsilon),
               "--delta", str(a.delta), "--clip", str(a.clip),
               "--noise-placement", a.noise_placement, "--rounds", str(a.rounds),
               "--local-epochs", str(a.local_epochs), "--dp-batch-size", str(a.dp_batch_size),
               "--optimizer", a.optimizer, "--lr", str(a.lr), "--seed", str(a.seed),
               "--run-name", run]
    if a.noise_multiplier is not None:
        dp_args += ["--noise-multiplier", str(a.noise_multiplier)]
    if a.freeze:
        dp_args += ["--freeze", *a.freeze]
    procs = [subprocess.Popen([sys.executable, str(HERE / "dp_client.py"), "--server", address,
                               "--client-id", str(k), *dp_args], cwd=str(dp_fl.ROOT))
             for k in (1, 2, 3)]
    t0 = time.time()
    try:
        hist = fl.server.start_server(server_address=address, strategy=strategy,
                                      config=fl.server.ServerConfig(num_rounds=a.rounds))
    finally:
        for p in procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
    seconds = time.time() - t0

    for key, series in hist.metrics_distributed_fit.items():
        for r, v in series:
            history.setdefault(r, {"round": r})["clients_" + key] = v
    for key, series in hist.metrics_distributed.items():
        for r, v in series:
            history.setdefault(r, {"round": r})["clients_val_" + key] = v
    rows = [history[r] for r in sorted(history)]
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "round", k))
    with open(out / "server_rounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    final = C.compute_metrics(global_model, X_te, y_te)
    eps = rows[-1].get("clients_epsilon_max", -1)
    cfg = dp_fl.config_from_args(a).as_dict()
    (out / "final_metrics.json").write_text(json.dumps({
        "rounds": a.rounds, "local_epochs": a.local_epochs, "clients": 3,
        "strategy": "FedAvg", "seconds": round(seconds, 1), "dp_config": cfg,
        "epsilon_spent": eps, "global_test": final, "n_global_test": int(len(y_te)),
        "global_test_confusion": C.confusion(global_model, X_te, y_te).tolist(),
        "families": C.family_names()}, indent=1))
    global_model.save(out / "global_model.keras")
    print("\nDP-FL finished in %.0f s. (epsilon=%.2f, delta=%g) global test: acc=%.3f "
          "macro-F1=%.3f\nresults in %s" % (seconds, eps, a.delta, final["accuracy"],
                                             final["f1_macro"], out))
    if any(p.returncode not in (0, None) for p in procs):
        print("WARNING: a client exited with an error, check the log above")


if __name__ == "__main__":
    main()
