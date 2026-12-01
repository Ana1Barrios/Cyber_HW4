"""HW5 - Member 1: start ONE DP-protected Flower client (1, 2 or 3) of the final HW4 code.

    python member1_dp/dp_client.py --client-id 1 --server 127.0.0.1:8080 \
        --mode dpsgd --target-epsilon 8

All three clients must use the same DP options (and the same --rounds as the server, because
the noise is calibrated for the planned number of rounds).
"""
import argparse

import flwr as fl

import dp_fl


def main():
    ap = dp_fl.add_dp_args(argparse.ArgumentParser(description="DP federated learning client"))
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--client-id", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--run-name", default="dp")
    a = ap.parse_args()
    client = dp_fl.build_dp_client(a.client_id, dp_fl.config_from_args(a), a.rounds,
                                   a.local_epochs, a.run_name)
    # insecure=True: plain gRPC, same as HW4 (local/lab network).
    fl.client.start_client(server_address=a.server, client=client.to_client(),
                           insecure=True, max_wait_time=120)


if __name__ == "__main__":
    main()
