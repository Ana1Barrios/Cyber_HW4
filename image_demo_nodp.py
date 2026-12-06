"""HW5 Member 3: federated run of the image track WITHOUT DP (Adam baseline).

Same server logic as image_demo.py (FedAvg, 3 clients, global test after each
round) but launches image_client_nodp.py. Results go to
results/member3_image/image_nodp_baseline_20rounds/ by default.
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

import image_common as C


def weighted_average(results):
    """Average the clients' training loss, weighted by their sample counts."""
    total = sum(n for n, _ in results)
    if total == 0:
        return {}

    return {
        "train_loss": sum(
            n * metrics["train_loss"]
            for n, metrics in results
        ) / total
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument(
        "--run-name",
        default="image_nodp_baseline_20rounds",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out = root / "results" / "member3_image" / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    address = "127.0.0.1:%d" % args.port

    X_test, y_test = C.load_global_test()
    global_model = C.build_model()

    history = {}

    def evaluate_global(server_round, parameters, config):
        global_model.set_weights(parameters)

        probabilities = global_model.predict(
            X_test, verbose=0
        )

        losses = tf.keras.losses.sparse_categorical_crossentropy(
            y_test, probabilities
        )

        loss = float(tf.reduce_mean(losses).numpy())
        metrics = C.evaluate_model(global_model, X_test, y_test)

        history[server_round] = {
            "round": server_round,
            "global_test_loss": loss,
            "global_test_accuracy": metrics["accuracy"],
            "global_test_macro_precision": metrics["macro_precision"],
            "global_test_macro_recall": metrics["macro_recall"],
            "global_test_macro_f1": metrics["macro_f1"],
        }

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

    # FedAvg over all three clients in every round.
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

    # Launch the three clients as separate processes.
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                str(root / "image_client_nodp.py"),
                "--server", address,
                "--client-id", str(cid),
            ],
            cwd=str(root),
        )
        for cid in (1, 2, 3)
    ]

    start = time.time()

    try:
        fl.server.start_server(
            server_address=address,
            strategy=strategy,
            config=fl.server.ServerConfig(
                num_rounds=args.rounds
            ),
        )
    finally:
        for process in processes:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()

    seconds = time.time() - start

    final_metrics = C.evaluate_model(
        global_model, X_test, y_test
    )

    rows = [history[r] for r in sorted(history)]

    if rows:
        columns = list(rows[0].keys())
        with open(out / "server_rounds.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    result = {
        "experiment": "federated_malware_image_classification",
        "privacy": "none",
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
        "global_test": final_metrics,
        "families": C.CLASS_NAMES,
        "image_description": (
            "128x128 grayscale images derived from the first "
            "16384 bytes of each malware binary, normalized to [0,1]."
        ),
    }

    (out / "final_metrics.json").write_text(
        json.dumps(result, indent=2)
    )

    global_model.save(out / "global_model.keras")

    print("\n===== NON-DP IMAGE FEDERATED LEARNING COMPLETE =====")
    print("Duration:", round(seconds, 1), "seconds")
    print("Accuracy:", final_metrics["accuracy"])
    print("Macro F1:", final_metrics["macro_f1"])
    print("Results:", out)

    if any(p.returncode not in (0, None) for p in processes):
        print("WARNING: A client exited with an error.")


if __name__ == "__main__":
    main()
