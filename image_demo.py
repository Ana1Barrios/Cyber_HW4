"""HW5 Member 3: one-command federated run of the image track (with DP).

Starts a Flower server with FedAvg on 127.0.0.1 and launches the three
image_client.py processes. After every round the server evaluates the global
model on the global test images. Results go to results/member3_image/<run>/:
server_rounds.csv, client*_rounds.csv, final_metrics.json, global_model.keras.

    python image_demo.py                          # DP-SGD, epsilon = 8
    python image_demo.py --target-epsilon 50      # weaker privacy
    python image_demo.py --mode none              # same code without DP
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import flwr as fl
import numpy as np
import tensorflow as tf
from flwr.common import ndarrays_to_parameters

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "member1_dp"))

import image_common as C
import dp_fl


def weighted_average(results):
    """Combine the clients' fit metrics, weighted by their sample counts.

    For epsilon the worst (largest) client value is also reported, because
    the privacy guarantee of the federation is only as strong as its weakest
    client.
    """
    total = sum(n for n, _ in results)
    if total == 0:
        return {}

    keys = {
        key
        for _, metrics in results
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    }

    output = {
        key: sum(n * metrics[key] for n, metrics in results if key in metrics)
        / total
        for key in sorted(keys)
    }

    epsilons = [
        metrics["epsilon"]
        for _, metrics in results
        if "epsilon" in metrics
    ]
    if epsilons:
        output["epsilon_max"] = max(epsilons)

    return output


def main():
    ap = dp_fl.add_dp_args(argparse.ArgumentParser())
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    run_name = args.run_name or (
        "image_dp_%s_eps%s" % (
            args.mode,
            "inf" if args.mode == "none" else str(args.target_epsilon),
        )
    )

    out = ROOT / "results" / "member3_image" / run_name
    out.mkdir(parents=True, exist_ok=True)

    address = "127.0.0.1:%d" % args.port
    history = {}

    X_test, y_test = C.load_global_test()
    global_model = C.build_model()

    def evaluate_global(server_round, parameters, config):
        """Server-side test of the aggregated model after each round."""
        global_model.set_weights(parameters)

        probabilities = global_model.predict(X_test, verbose=0)
        losses = tf.keras.losses.sparse_categorical_crossentropy(
            y_test, probabilities
        )
        loss = float(tf.reduce_mean(losses).numpy())

        metrics = C.evaluate_model(global_model, X_test, y_test)

        history.setdefault(
            server_round, {"round": server_round}
        ).update({
            "global_test_loss": loss,
            "global_test_accuracy": metrics["accuracy"],
            "global_test_macro_precision": metrics["macro_precision"],
            "global_test_macro_recall": metrics["macro_recall"],
            "global_test_macro_f1": metrics["macro_f1"],
        })

        print(
            "[server] round %2d: accuracy=%.3f macro-F1=%.3f"
            % (
                server_round,
                metrics["accuracy"],
                metrics["macro_f1"],
            ),
            flush=True,
        )

        return loss, {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }

    # FedAvg: the new global model is the average of the client models,
    # weighted by their number of training images. The server needs no DP
    # code: averaging already-noisy weights is post-processing and keeps the
    # clients' (epsilon, delta) guarantee.
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=3,
        min_evaluate_clients=0,
        min_available_clients=3,
        initial_parameters=ndarrays_to_parameters(
            global_model.get_weights()
        ),
        on_fit_config_fn=lambda r: {
            "server_round": r,
            "local_epochs": args.local_epochs,
        },
        evaluate_fn=evaluate_global,
        fit_metrics_aggregation_fn=weighted_average,
    )

    # Pass the same DP settings to all three clients.
    dp_args = [
        "--mode", args.mode,
        "--target-epsilon", str(args.target_epsilon),
        "--delta", str(args.delta),
        "--clip", str(args.clip),
        "--noise-placement", args.noise_placement,
        "--rounds", str(args.rounds),
        "--local-epochs", str(args.local_epochs),
        "--dp-batch-size", str(args.dp_batch_size),
        "--optimizer", args.optimizer,
        "--lr", str(args.lr),
        "--seed", str(args.seed),
        "--run-name", run_name,
    ]

    if args.noise_multiplier is not None:
        dp_args += ["--noise-multiplier", str(args.noise_multiplier)]

    if args.freeze:
        dp_args += ["--freeze", *args.freeze]

    # Launch the three clients as separate processes (like separate machines).
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "image_client.py"),
                "--server", address,
                "--client-id", str(cid),
                *dp_args,
            ],
            cwd=str(ROOT),
        )
        for cid in (1, 2, 3)
    ]

    start = time.time()

    try:
        history_fl = fl.server.start_server(
            server_address=address,
            strategy=strategy,
            config=fl.server.ServerConfig(num_rounds=args.rounds),
        )
    finally:
        for process in processes:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()

    seconds = time.time() - start

    for key, series in history_fl.metrics_distributed_fit.items():
        for round_number, value in series:
            history.setdefault(
                round_number, {"round": round_number}
            )["clients_" + key] = value

    rows = [history[r] for r in sorted(history)]
    columns = sorted(
        {key for row in rows for key in row},
        key=lambda key: (key != "round", key),
    )

    with open(out / "server_rounds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # Final evaluation of the last global model on the global test set.
    final_metrics = C.evaluate_model(global_model, X_test, y_test)
    final_epsilon = (
        rows[-1].get("clients_epsilon_max", -1) if rows else -1
    )

    config = dp_fl.config_from_args(args).as_dict()

    result = {
        "experiment": "federated_malware_image_classification",
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "clients": 3,
        "strategy": "FedAvg",
        "model": "small_cnn_128x128_grayscale",
        "training_images": {
            "client1": 50,
            "client2": 50,
            "client3": 51,
        },
        "global_test_images": int(len(y_test)),
        "seconds": round(seconds, 1),
        "dp_config": config,
        "epsilon_spent_max_client": final_epsilon,
        "global_test": final_metrics,
        "families": C.CLASS_NAMES,
        "image_description": (
            "128x128 grayscale images derived from the first 16384 bytes "
            "of each malware binary, normalized to [0,1]."
        ),
    }

    (out / "final_metrics.json").write_text(
        json.dumps(result, indent=2)
    )

    global_model.save(out / "global_model.keras")

    print("\n===== IMAGE FEDERATED LEARNING COMPLETE =====")
    print("Duration: %.1f seconds" % seconds)
    print("Rounds:", args.rounds)
    print("Maximum client epsilon:", final_epsilon)
    print("Global test accuracy:", final_metrics["accuracy"])
    print("Global test macro-F1:", final_metrics["macro_f1"])
    print("Results:", out)

    if any(p.returncode not in (0, None) for p in processes):
        print("WARNING: A client exited with an error. Check the logs above.")


if __name__ == "__main__":
    main()
