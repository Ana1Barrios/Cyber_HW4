"""HW5 - Member 4: experiments comparing FL without DP against FL with DP.

Reuses the team's code unchanged (Member 1 DP module, HW4 clients, Member 3 image CNN)
and runs FedAvg in one process, so many settings and seeds can be compared quickly.
Two tracks: "tabular" (HW4 MLP, 54 test samples) and "image" (CNN, 48 test images).

    python member4_eval/run_experiments.py                  # all runs (resumes if stopped)
    python member4_eval/run_experiments.py --track image

Outputs in results/member4_eval/: runs.csv (final metrics, one row per run),
rounds.csv (one row per round) and confusion.json.

What a seed changes: tabular = DP noise only (initial weights fixed as in HW4; runs without
noise came out identical for all seeds). Image = initial weights and DP noise/shuffling.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Client logs go to a temporary folder so teammates' results are never overwritten.
os.environ.setdefault("HW5_RESULTS_DIR", tempfile.mkdtemp(prefix="m4_"))
sys.path.insert(0, str(ROOT / "member1_dp"))
sys.path.insert(0, str(ROOT))

import numpy as np                       # noqa: E402
import tensorflow as tf                  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score)

import dp_core as D                      # noqa: E402
import dp_fl                             # noqa: E402
import image_common as IC                # noqa: E402
from dp_fl import C                      # noqa: E402

OUT = ROOT / "results" / "member4_eval"
ROUNDS, EPOCHS = 20, 5
SEEDS = (1, 2, 3, 4, 5)
INF = float("inf")


def spec(track, group, mode="dpsgd", eps=8.0, clip=1.0, delta=1e-5, z=None,
         placement="local"):
    return dict(track=track, group=group, mode=mode, eps=eps, clip=clip, delta=delta,
                z=z, placement=placement)


def experiment_list():
    """All configurations; `group` says which question a configuration answers."""
    L = [spec("tabular", "baseline", mode="none", eps=INF)]
    L += [spec("tabular", "epsilon", eps=e) for e in (1, 2, 4, 8, 16, 50)]
    L += [spec("tabular", "clip_only", z=0.0)]
    L += [spec("tabular", "clip_norm", clip=c) for c in (0.2, 0.5, 2.0, 5.0)]
    L += [spec("tabular", "delta", delta=d) for d in (1e-3, 1e-7)]
    L += [spec("tabular", "update_clip_only", mode="update", z=0.0)]
    L += [spec("tabular", "update_local", mode="update", eps=e) for e in (8, 50, 1000)]
    L += [spec("tabular", "update_distributed", mode="update", eps=e,
               placement="distributed") for e in (8, 50)]
    # Image track. Three non-DP references (see RESULTS.md for why).
    L += [spec("image", "baseline", mode="none", eps=INF),           # Adam, batch 16
          spec("image", "baseline_sgd", mode="none_sgd", eps=INF),   # Member 3 "matched"
          spec("image", "baseline_pipeline", z=0.0, clip=1e9),       # DP-SGD code, DP off
          spec("image", "clip_only", z=0.0)]
    L += [spec("image", "epsilon", eps=e) for e in (1, 4, 8, 16, 50)]
    return L


def run_name(s, seed):
    return "%s|%s|%s|eps%g|C%g|d%g|%s|seed%d" % (
        s["track"], s["group"], s["mode"], s["eps"], s["clip"], s["delta"],
        s["placement"], seed)


class ImageNode:
    """Minimal image client: the data and model that Member 1's DPTrainer expects."""

    def __init__(self, cid, mode):
        self.X_train, _, self.y_train, _ = DATA["image"][cid]
        self.model = IC.build_model()
        if mode == "none_sgd":                       # as in image_client_nodp_matched.py
            self.model.compile(optimizer=tf.keras.optimizers.SGD(0.25),
                               loss="sparse_categorical_crossentropy")
        self.cw = None


DATA = {}


def load_data(track):
    if track == "tabular":
        DATA.setdefault("tab_test", C.load_csv("global_test.csv"))
        return DATA["tab_test"]
    if "image" not in DATA:
        DATA["image"] = {k: IC.load_dataset("client%d" % k) for k in (1, 2, 3)}
        DATA["img_test"] = IC.load_global_test()
    return DATA["img_test"]


def make_config(s, seed):
    return D.DPConfig(mode="none" if s["mode"].startswith("none") else s["mode"],
                      clip_norm=s["clip"], noise_multiplier=s["z"],
                      target_epsilon=s["eps"], delta=s["delta"],
                      noise_placement=s["placement"], num_clients=3, seed=seed)


def build_federation(s, seed):
    """Return (clients as (trainer, n_train, batch), global evaluation model)."""
    clients = []
    if s["track"] == "tabular":
        for k in (1, 2, 3):
            cl = dp_fl.build_dp_client(k, make_config(s, seed), ROUNDS, EPOCHS, run_name="m4")
            clients.append((cl.dp, len(cl.y_train), C.BATCH_SIZE))
        model = C.build_model()
        tf.keras.utils.set_random_seed(seed)
    else:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)         # image_common sets no seed itself
        model = IC.build_model()
        for k in (1, 2, 3):
            node = ImageNode(k, s["mode"])
            trainer = dp_fl.DPTrainer(node, make_config(s, seed), ROUNDS, EPOCHS, k)
            n = len(node.y_train)
            clients.append((trainer, n, n if s["mode"] == "none_sgd" else 16))
    return clients, model


def evaluate(model, X, y):
    prob = model.predict(X, verbose=0)
    pred = prob.argmax(axis=1)
    kw = dict(average="macro", zero_division=0)
    return {"loss": float(tf.keras.losses.sparse_categorical_crossentropy(y, prob)
                          .numpy().mean()),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, **kw)),
            "recall": float(recall_score(y, pred, **kw)),
            "f1": float(f1_score(y, pred, **kw))}, \
        confusion_matrix(y, pred, labels=list(range(5))).tolist()


def run(s, seed):
    X, y = load_data(s["track"])
    clients, model = build_federation(s, seed)
    weights = model.get_weights()
    rounds, train_s = [], 0.0
    for r in range(1, ROUNDS + 1):
        t0 = time.time()
        results, losses = [], []
        for trainer, n, batch in clients:
            w, info = trainer.train_round(weights, EPOCHS, batch)
            results.append((w, n))
            losses.append(info["train_loss"])
        total = sum(n for _, n in results)           # FedAvg, weighted by n_train
        weights = [sum(w[i] * (n / total) for w, n in results)
                   for i in range(len(results[0][0]))]
        train_s += time.time() - t0
        model.set_weights(weights)
        m, cm = evaluate(model, X, y)
        eps = max(t.accountant.epsilon() for t, _, _ in clients)
        rounds.append({"run": run_name(s, seed), "round": r, "epsilon": eps,
                       "train_loss": float(np.mean(losses)), **m})
    z = clients[0][0].cfg.noise_multiplier
    final = {"run": run_name(s, seed), **s, "seed": seed,
             "epsilon_spent": rounds[-1]["epsilon"],
             "noise_multiplier": 0.0 if z is None else z,
             "n_params": int(model.count_params()), "train_seconds": round(train_s, 2),
             "train_loss": rounds[-1]["train_loss"], **m}
    return final, rounds, cm


def append(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["tabular", "image"], default=None)
    ap.add_argument("--max-seconds", type=float, default=INF, help="stop cleanly after this")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs_csv, cm_path = OUT / "runs.csv", OUT / "confusion.json"
    done = set()
    if runs_csv.exists():
        with open(runs_csv) as f:
            done = {r["run"] for r in csv.DictReader(f)}
    cms = json.loads(cm_path.read_text()) if cm_path.exists() else {}
    todo = [(s, seed) for seed in SEEDS for s in experiment_list()
            if (a.track in (None, s["track"])) and run_name(s, seed) not in done]
    start = time.time()
    for i, (s, seed) in enumerate(todo):
        if time.time() - start > a.max_seconds:
            break
        final, rounds, cm = run(s, seed)
        cms[final["run"]] = cm
        cm_path.write_text(json.dumps(cms))
        append(OUT / "rounds.csv", rounds)
        append(runs_csv, [final])
        print("DONE %3d/%d %s acc=%.3f f1=%.3f %.1fs" % (
            i + 1, len(todo), final["run"], final["accuracy"], final["f1"],
            final["train_seconds"]), flush=True)
    print("remaining:", sum(run_name(s, sd) not in cms for sd in SEEDS
                            for s in experiment_list() if a.track in (None, s["track"])))


if __name__ == "__main__":
    main()
