"""HW5 Member 3: Flower client for the image track WITH differential privacy.

One process = one client (hospital/company in the FL story). Per round it
1. receives the global weights from the server,
2. trains locally with DP-SGD (per-example clipping + Gaussian noise,
   implemented by Member 1 in member1_dp/dp_fl.py),
3. sends only the noisy weights and its privacy spend (epsilon) back.
Raw images never leave the client.

Started automatically by image_demo.py; manual start:
    python image_client.py --server 127.0.0.1:8081 --client-id 1 --run-name test
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import flwr as fl
import numpy as np

ROOT = Path(__file__).resolve().parent
# Make Member 1's DP module importable without installing it.
sys.path.insert(0, str(ROOT / "member1_dp"))

import image_common as C
import dp_fl


class ImageClient(fl.client.NumPyClient):
    def __init__(self, client_id, args):
        self.client_id = client_id

        X_train, X_val, y_train, y_val = C.load_dataset(
            "client" + str(client_id)
        )

        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.model = C.build_model()
        # No class weights (families are nearly balanced). DPTrainer reads this
        # attribute in --mode none/update; without it those modes crashed.
        # [Member 5 integration fix]
        self.cw = None

        # DP settings (mode, target epsilon, delta, clipping norm, ...) come
        # from the command line; DPTrainer computes the noise multiplier that
        # reaches the target epsilon after all rounds and tracks the spend.
        cfg = dp_fl.config_from_args(args)

        self.dp = dp_fl.DPTrainer(
            self,
            cfg,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            client_id=client_id,
        )

        self.log_path = (
            ROOT / "results" / "member3_image" / args.run_name
            / ("client%d_rounds.csv" % client_id)
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        print(
            "[client %d] training images=%d, validation images=%d"
            % (client_id, len(y_train), len(y_val)),
            flush=True,
        )

    def get_parameters(self, config):
        """Initial weights (Flower calls this only if the server has none)."""
        return self.model.get_weights()

    def fit(self, parameters, config):
        """One federated round: local DP training on the received weights."""
        server_round = int(config.get("server_round", 1))
        epochs = int(config.get("local_epochs", 1))

        start = time.time()

        # Loads the global weights, runs `epochs` epochs of DP-SGD and returns
        # the new weights plus training info (loss, clipped share, epsilon).
        weights, info = self.dp.train_round(parameters, epochs)

        seconds = round(time.time() - start, 2)
        info["fit_seconds"] = seconds
        info["round"] = server_round

        # Local log only: the training loss stays on the client.
        file_exists = self.log_path.exists()
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "round",
                    "train_loss",
                    "clipped_fraction",
                    "mean_batch",
                    "epsilon",
                    "fit_seconds",
                ],
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow(info)

        print(
            "[client %d] round %d: loss=%.4f, clipped=%.3f, epsilon=%.3f"
            % (
                self.client_id,
                server_round,
                info["train_loss"],
                # Only DP-SGD reports a clipped share; 0 in --mode none/update.
                # [Member 5 integration fix]
                info.get("clipped_fraction", 0.0),
                info["epsilon"],
            ),
            flush=True,
        )

        # Sent to the server: noisy weights, sample count (FedAvg weighting)
        # and the epsilon spent so far.
        return weights, len(self.y_train), {
            "epsilon": float(info["epsilon"]),
            "fit_seconds": float(seconds),
        }

    def evaluate(self, parameters, config):
        # Client-side validation metrics are intentionally not transmitted.
        # The server evaluates the global model on the held-out global test set.
        return 0.0, 0, {}


def main():
    ap = dp_fl.add_dp_args(argparse.ArgumentParser())
    ap.add_argument("--server", required=True)
    ap.add_argument("--client-id", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    client = ImageClient(args.client_id, args)

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
