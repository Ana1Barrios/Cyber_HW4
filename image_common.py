"""HW5 Member 3: shared code for the malware IMAGE track.

Every image script imports this module, so data loading, label mapping, CNN
and metrics are identical on all clients and on the server.

Pipeline: malware binary -> first 16,384 bytes -> 128 x 128 grayscale PNG
(made once by malware_images/scripts/prepare_malware_images.py) -> this
module loads the PNGs listed in malware_images/image_manifest.csv.
The binaries themselves are NOT in the repository, only the images.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent
# One row per image: sample_id, family, client (client1/2/3 or global_test),
# image_path, sha256 of the original binary.
MANIFEST = ROOT / "malware_images" / "image_manifest.csv"

# Same five families and the same label numbers as the tabular HW4 model.
LABEL_MAP = {
    "agenttesla": 0,
    "amadey": 1,
    "asyncrat": 2,
    "formbook": 3,
    "lokibot": 4,
}

CLASS_NAMES = [name for name, index in
               sorted(LABEL_MAP.items(), key=lambda item: item[1])]

IMAGE_SIZE = 128            # 128 x 128 pixels = 16,384 bytes of the binary
NUM_CLASSES = len(LABEL_MAP)


def load_image(path):
    """Load one grayscale malware byte-visualization image."""
    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    with Image.open(path) as img:
        # "L" = 8-bit grayscale: one pixel per byte value 0..255.
        img = img.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
        # Scale byte values to [0, 1] for stable training.
        arr = np.asarray(img, dtype=np.float32) / 255.0

    # Add the channel axis: (128, 128) -> (128, 128, 1), as Conv2D expects.
    return arr[..., np.newaxis]


def load_dataset(client_name):
    """Load one client's images and create a stratified 80/20 split."""
    # Each client reads only its own rows of the manifest (its private data).
    df = pd.read_csv(MANIFEST)
    df = df[df["client"] == client_name].copy()

    if df.empty:
        raise ValueError("No images found for " + client_name)

    df = df[df["family"].isin(LABEL_MAP)].copy()
    df["label"] = df["family"].map(LABEL_MAP).astype(int)

    images = [load_image(p) for p in df["image_path"]]
    X = np.stack(images).astype(np.float32)
    y = df["label"].to_numpy(dtype=np.int64)

    # 80 % local training, 20 % local validation. Stratified, so every family
    # appears in both parts; fixed seed, so the split is reproducible.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    return X_train, X_val, y_train, y_val


def load_global_test():
    """Load the separate held-out global test set."""
    df = pd.read_csv(MANIFEST)
    # The global test images belong to no client. Only the server uses them,
    # to evaluate the aggregated model after every round.
    df = df[df["client"] == "global_test"].copy()
    df = df[df["family"].isin(LABEL_MAP)].copy()
    df["label"] = df["family"].map(LABEL_MAP).astype(int)

    X = np.stack([load_image(p) for p in df["image_path"]])
    y = df["label"].to_numpy(dtype=np.int64)

    return X.astype(np.float32), y


def build_model():
    """Small CNN for grayscale malware images.

    Deliberately small (1,957 parameters) because each client has only about
    50 training images. There is NO BatchNorm: BatchNorm mixes the samples of
    a batch, which breaks the per-example clipping of DP-SGD (see
    member1_dp/DP_EXPLANATION.md, section 7).
    No random seed is set here, so the initial weights differ between runs
    unless the caller seeds TensorFlow first (Member 4's scripts do this).
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
        tf.keras.layers.Conv2D(8, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=2),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=2),
        # Global average pooling instead of Flatten keeps the model tiny.
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="malware_image_cnn")

    # Adam is used only by the no-DP baseline (image_client_nodp.py). In the
    # DP runs, member1_dp/dp_fl.DPTrainer trains with DP-SGD instead.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def evaluate_model(model, X, y):
    """Accuracy, macro precision/recall/F1, confusion matrix, per-family report.

    Macro averages weight all five families equally. zero_division=0 counts a
    family that is never predicted as precision 0 instead of failing.
    """
    probabilities = model.predict(X, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    return {
        "test_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_precision": float(
            precision_score(y, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=list(range(NUM_CLASSES))
        ).tolist(),
        "classification_report": classification_report(
            y,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }
