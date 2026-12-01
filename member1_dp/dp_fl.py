"""HW5 - Member 1: plug the DP mechanism (dp_core.py) into the FINAL HW4 Flower clients.

The final HW4 repo (Cyber_HW4, main) has three independent clients that all share
member2_client1/fl_common.py (same model, data split and hyper-parameters):
    Client 1: member2_client1/client1.py  -> MalwareClient(client_id=1)
    Client 2: member3_client2/client2.py  -> Client2()
    Client 3: member4_client3/client3.py  -> Client3()
and Member 4's FedAvg server (member4_server/server.py).

Only the LOCAL TRAINING inside each client's fit() changes; the server stays plain FedAvg.

    from dp_fl import make_dp_client, DPConfig
    DPClient2 = make_dp_client(Client2)                 # works for any of the 3 clients
    client = DPClient2(dp_config=DPConfig(mode="dpsgd", target_epsilon=8), rounds=20)

or from the command line (repo root):
    python member1_dp/dp_client.py --client-id 2 --server 127.0.0.1:8080 --target-epsilon 8

Each DP client:
  * trains with DP (mode "dpsgd": DP-SGD; mode "update": clip + noise the update),
  * keeps its own PrivacyAccountant and reports the epsilon spent so far as fit metric
    "epsilon" (the server logs it next to the accuracy),
  * sends ONLY the protected weights, n_train and non-sensitive metrics (epsilon, time).
"""
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np

import dp_core as D
from dp_core import DPConfig  # noqa: F401  (re-exported for convenience)

# ---- locate the HW4 code: the repo root that contains member2_client1/ ----------------
# Default: this folder sits in the repo root (repo/member1_dp/). Override with HW4_ROOT.
ROOT = Path(os.environ.get("HW4_ROOT", Path(__file__).resolve().parent.parent))
if not (ROOT / "member2_client1" / "fl_common.py").exists():
    raise SystemExit("HW4 code not found in %s: put member1_dp/ in the root of the Cyber_HW4 "
                     "repo or set HW4_ROOT=<path to the repo>" % ROOT)
sys.path.insert(0, str(ROOT / "member2_client1"))
import fl_common as C  # noqa: E402

RESULTS_DIR = Path(os.environ.get("HW5_RESULTS_DIR", ROOT / "results" / "member1_dp"))

# Where each final HW4 client lives: client id -> (folder, module, class name)
CLIENTS = {1: ("member2_client1", "client1", "MalwareClient"),
           2: ("member3_client2", "client2", "Client2"),
           3: ("member4_client3", "client3", "Client3")}


def load_client_class(client_id):
    """Import the final HW4 client class of client 1, 2 or 3."""
    folder, module, cls = CLIENTS[client_id]
    sys.path.insert(0, str(ROOT / folder))
    return getattr(importlib.import_module(module), cls)


class DPTrainer:
    """Does one round of DP local training for a client that has .model/.X_train/.y_train."""

    def __init__(self, client, cfg, rounds, local_epochs=C.LOCAL_EPOCHS, client_id=0):
        self.client, self.cfg = client, cfg
        n = len(client.y_train)
        # DP-SGD batch (0 = whole local training set -> sampling rate q = 1)
        batch_size = min(cfg.batch_size, n) if cfg.batch_size else n
        if cfg.seed is not None:
            cfg.seed = cfg.seed + 1000 * client_id          # different noise on every client
        # Choose the noise level for the WHOLE planned training (rounds x local epochs).
        D.calibrate(cfg, n, batch_size, local_epochs, rounds)
        self.accountant = D.PrivacyAccountant(cfg, n, batch_size)
        self.rng = np.random.default_rng(cfg.seed)
        self.dpsgd = (D.DPSGDTrainer(client.model, cfg, n, batch_size)
                      if cfg.mode == "dpsgd" else None)
        if cfg.mode != "none":
            q, steps, sens = D.schedule(cfg, n, batch_size, local_epochs, rounds)
            print("[client %d] DP %s: C=%g z=%.3f delta=%g q=%.3f planned steps=%d -> eps=%.2f"
                  % (client_id, cfg.mode, cfg.clip_norm, cfg.noise_multiplier, cfg.delta,
                     q, steps, D.compute_epsilon(q, cfg.noise_multiplier / sens, steps,
                                                 cfg.delta)), flush=True)

    def train_round(self, parameters, epochs, batch_size=C.BATCH_SIZE):
        """Global weights in -> DP-protected weights out (+ local training info)."""
        cl = self.client
        cl.model.set_weights(parameters)                      # start from the global model
        if self.cfg.mode == "dpsgd":
            info = self.dpsgd.train(cl.X_train, cl.y_train, epochs, self.accountant)
        else:                                                 # "update" or "none": HW4 training
            hist = cl.model.fit(cl.X_train, cl.y_train, epochs=epochs, batch_size=batch_size,
                                class_weight=cl.cw, shuffle=True, verbose=0)
            info = {"train_loss": float(hist.history["loss"][-1])}
        weights = cl.model.get_weights()
        if self.cfg.mode == "update":
            weights, extra = D.privatize_update(weights, parameters, self.cfg, self.rng)
            info.update(extra)
            self.accountant.step(1)                           # one Gaussian release per round
        eps = self.accountant.epsilon()
        info["epsilon"] = float(eps) if np.isfinite(eps) else -1.0   # -1 = no DP
        return weights, info


def make_dp_client(base_cls):
    """Return a subclass of an HW4 client class whose fit() sends DP-protected weights."""

    class DPClient(base_cls):
        def __init__(self, *args, dp_config=None, rounds=C.NUM_ROUNDS,
                     local_epochs=C.LOCAL_EPOCHS, run_name="dp",
                     use_class_weights=False, **kwargs):
            super().__init__(*args, **kwargs)                 # HW4 init: data, model, logging
            cid = int(getattr(self, "cid", 0) or base_cls.__module__[-1])
            self.cid = cid
            cfg = dp_config or D.DPConfig()
            if not use_class_weights and cfg.mode != "none":
                # HW4 "balanced" class weights are computed from the private labels; with DP
                # we use uniform weights so no un-noised statistic of the data is used.
                self.cw = None
            self.dp = DPTrainer(self, cfg, rounds, local_epochs, cid)
            self.log_path = RESULTS_DIR / run_name / ("client%d_rounds.csv" % cid)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

        def fit(self, parameters, config):
            """One FL round: global weights -> DP local training -> protected weights."""
            self.round = int(config.get("server_round", self.round + 1))
            epochs = int(config.get("local_epochs", C.LOCAL_EPOCHS))
            t0 = time.time()
            batch = int(config.get("batch_size", C.BATCH_SIZE))   # HW4 batch (non-DP training)
            weights, info = self.dp.train_round(parameters, epochs, batch)
            info["fit_seconds"] = round(time.time() - t0, 2)
            self._record(info)                                # local CSV only
            print("[client %d] round %d DP fit: loss=%.4f epsilon=%.2f"
                  % (self.cid, self.round, info["train_loss"], info["epsilon"]), flush=True)
            # train_loss is computed on private data without noise -> not sent to the server.
            return weights, len(self.y_train), {
                "epsilon": info["epsilon"], "fit_seconds": info["fit_seconds"],
                "noise_multiplier": float(self.dp.cfg.noise_multiplier or 0.0)}

    DPClient.__name__ = "DP" + base_cls.__name__
    return DPClient


def build_dp_client(client_id, cfg, rounds, local_epochs=C.LOCAL_EPOCHS, run_name="dp"):
    """Create the DP version of final HW4 client 1, 2 or 3."""
    cls = make_dp_client(load_client_class(client_id))
    args = (client_id,) if client_id == 1 else ()             # only Client 1 takes an id
    return cls(*args, dp_config=cfg, rounds=rounds, local_epochs=local_epochs,
               run_name=run_name)


def add_dp_args(ap):
    """DP command-line options shared by dp_client.py, demo_dp_fl.py and dp_sweep.py."""
    ap.add_argument("--mode", choices=["dpsgd", "update", "none"], default="dpsgd")
    ap.add_argument("--target-epsilon", type=float, default=8.0)
    ap.add_argument("--noise-multiplier", type=float, default=None,
                    help="set z directly instead of calibrating it from --target-epsilon")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0, help="clipping norm C")
    ap.add_argument("--noise-placement", choices=["local", "distributed"], default="local")
    ap.add_argument("--rounds", type=int, default=C.NUM_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=C.LOCAL_EPOCHS)
    ap.add_argument("--dp-batch-size", type=int, default=0,
                    help="expected DP-SGD batch, q = batch / n_train (0 = whole local set, q = 1)")
    ap.add_argument("--optimizer", choices=["sgd", "adam", "model"], default="sgd",
                    help="DP-SGD optimizer (model = the HW4 Adam 1e-3)")
    ap.add_argument("--lr", type=float, default=0.25, help="DP-SGD learning rate")
    ap.add_argument("--freeze", nargs="*", default=[],
                    help="layer names NOT trained with DP-SGD, e.g. --freeze dense_1")
    ap.add_argument("--seed", type=int, default=42, help="-1 = non-deterministic noise")
    return ap


def config_from_args(a):
    return D.DPConfig(mode=a.mode, clip_norm=a.clip, noise_multiplier=a.noise_multiplier,
                      target_epsilon=a.target_epsilon, delta=a.delta,
                      noise_placement=a.noise_placement, num_clients=3,
                      seed=None if a.seed == -1 else a.seed,
                      batch_size=a.dp_batch_size, optimizer=a.optimizer, learning_rate=a.lr,
                      frozen_layers=tuple(a.freeze))
