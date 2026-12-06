"""HW5 Member 3: Flower client for the image track WITHOUT DP (baseline).

Same data and CNN as image_client.py, but plain Keras training with Adam and
batch size 16. Started by image_demo_nodp.py. Member 4 found that this is not
the like-for-like reference for DP-SGD (different optimizer); the report uses
image_demo.py --mode none instead (results/member4_eval/RESULTS.md, section 5).
"""
import argparse
import flwr as fl
import image_common as C


class ImageClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id

        name = "client%d" % client_id
        self.X_train, self.X_val, self.y_train, self.y_val = (
            C.load_dataset(name)
        )

        self.model = C.build_model()

        print(
            "[client %d] Training images: %d"
            % (client_id, len(self.y_train)),
            flush=True,
        )

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        """One round: start from the global weights, train locally, send back."""
        self.model.set_weights(parameters)

        epochs = int(config.get("local_epochs", 5))

        history = self.model.fit(
            self.X_train,
            self.y_train,
            epochs=epochs,
            batch_size=16,
            verbose=0,
            shuffle=True,
        )

        loss = float(history.history["loss"][-1])

        print(
            "[client %d] Round %s loss: %.4f"
            % (self.client_id, config.get("server_round"), loss),
            flush=True,
        )

        return self.model.get_weights(), len(self.y_train), {
            "train_loss": loss
        }

    def evaluate(self, parameters, config):
        # No client-side evaluation: the server tests the global model on the
        # held-out global test set instead.
        return 0.0, 0, {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="127.0.0.1:8082")
    parser.add_argument("--client-id", type=int, required=True)
    args = parser.parse_args()

    client = ImageClient(args.client_id)

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
