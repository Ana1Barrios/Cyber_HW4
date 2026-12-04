"""HW5 Member 3: no-DP image client with the DP run's batch size ("matched").

Like image_client_nodp.py, but SGD with learning rate 0.25 and one full batch
per epoch, to resemble the DP-SGD settings. Note (Member 4): DP-SGD uses
momentum 0.9 and this client does not, so it is not fully matched. The report
therefore uses image_demo.py --mode none as the no-DP reference.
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
        # Re-compile with plain SGD (no momentum) instead of Adam.
        self.model.compile(
            optimizer=__import__("tensorflow").keras.optimizers.SGD(
                learning_rate=0.25
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        print(
            "[client %d] Training images: %d"
            % (client_id, len(self.y_train)),
            flush=True,
        )

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)

        epochs = int(config.get("local_epochs", 5))

        history = self.model.fit(
            self.X_train,
            self.y_train,
            epochs=epochs,
            batch_size=len(self.y_train),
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
        # No client-side evaluation: the server tests the global model.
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
