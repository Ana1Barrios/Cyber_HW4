"""HW5 - Member 1: Differential Privacy (DP) building blocks for our federated learning.

This file has NO Flower dependency and works with ANY Keras model (the HW4 MLP or Member 3's
CNN for malware images), because it only looks at lists of NumPy weight arrays or at the
model's trainable variables. Member 2 imports it from the Flower client (see dp_client.py).

Two DP mechanisms are provided. Both use the same two ingredients, CLIPPING and GAUSSIAN NOISE:

1. "dpsgd"  (DEFAULT, sample-level DP, Abadi et al. 2016 "Deep learning with DP")
   Every client trains with DP-SGD: in every local step each training example's gradient is
   clipped to L2 norm <= C, the clipped gradients are summed, Gaussian noise N(0, (z*C)^2) is
   added, and the result is averaged. Batches are drawn by Poisson sampling (each example is
   in a batch with probability q = batch_size / n_train), which is what the accountant assumes.
   Guarantee: whatever the client sends to the server during ALL rounds is (epsilon, delta)-DP
   with respect to adding/removing ONE malware sample of that client's dataset.

2. "update" (client-level DP on the model update, Wei et al. 2020 / DP-FedAvg)
   The client trains normally, then computes its update  delta_w = w_local - w_global,
   clips it to L2 norm <= C, adds Gaussian noise N(0, sigma^2) and sends w_global + noisy update.
   Guarantee: the update is (epsilon, delta)-DP with respect to changing the client's WHOLE
   dataset (local DP: the server is not trusted). With only 3 clients this needs a lot of noise.
   noise_placement="distributed" divides the noise among the K clients (each adds sigma/sqrt(K),
   the sum has sigma), as in the distributed DP of Kairouz et al. 2021; that is only valid
   when the server sees just the SUM (secure aggregation), which we simulate but do not implement.

Privacy accounting: Renyi DP (RDP) of the (subsampled) Gaussian mechanism (Mironov 2017,
Mironov et al. 2019), composed over all steps/rounds and converted to (epsilon, delta)
(Balle et al. 2020). The numbers agree with Google's dp_accounting library (see test_dp.py).
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import special

# Renyi orders alpha used by the accountant. Only INTEGER orders are used: for them the RDP
# of the sampled Gaussian has an exact closed form (Mironov et al. 2019, Sec. 3.3). Using
# fewer orders can only make the reported epsilon slightly larger (safe side), never smaller.
RDP_ORDERS = tuple(list(range(2, 65)) + [80, 96, 128, 192, 256, 512, 1024])


# ======================================================================================
# 1) Configuration
# ======================================================================================
@dataclass
class DPConfig:
    """All privacy parameters in one place (logged with every experiment).

    mode            "dpsgd" (per-example clipping + noise, sample-level DP),
                    "update" (clip + noise the whole model update, client-level DP),
                    "none" (no DP; HW4 baseline).
    clip_norm       C, the maximum L2 norm of one example's gradient ("dpsgd") or of one
                    client's update ("update"). Bounds how much one record/client can change
                    the result = the SENSITIVITY of the mechanism.
    noise_multiplier z, noise standard deviation = z * C (per coordinate). If None, it is
                    computed from target_epsilon for the planned training schedule.
    target_epsilon  privacy budget epsilon for the WHOLE training (all rounds).
    delta           probability that the epsilon guarantee fails; must be << 1/n.
    noise_placement "local" (each client adds all the noise) or "distributed" (each client adds
                    1/sqrt(K) of it; needs secure aggregation, "update" mode only).
    seed            seed of the noise generator; None = non-deterministic (use None for a real
                    deployment, a fixed seed only makes experiments reproducible).
    batch_size      expected DP-SGD batch size; q = batch_size / n_train. 0 (default) = the
                    whole local training set, q = 1: with ~57 samples per client, one big
                    batch per epoch gives the best signal-to-noise ratio (see the doc).
    optimizer       optimizer that applies the noisy gradient in DP-SGD: "sgd" (momentum 0.9,
                    default), "adam", or "model" (the model's own: Adam 1e-3 in HW4).
    learning_rate   learning rate for "sgd"/"adam". Optimizer choices do not change privacy.
    frozen_layers   names of layers that are NOT trained (kept at their public, seed-derived
                    initial weights). Fewer trained parameters = less total noise, because the
                    noise is added to every trained coordinate. Costs no privacy.
    """
    mode: str = "dpsgd"
    clip_norm: float = 1.0
    noise_multiplier: float = None
    target_epsilon: float = 8.0
    delta: float = 1e-5
    noise_placement: str = "local"
    num_clients: int = 3
    seed: int = None
    batch_size: int = 0
    optimizer: str = "sgd"
    learning_rate: float = 0.25
    frozen_layers: tuple = ()

    def as_dict(self):
        return asdict(self)


# ======================================================================================
# 2) Privacy accounting (RDP of the sampled Gaussian mechanism)
# ======================================================================================
def _log_add(logx, logy):
    """log(exp(logx) + exp(logy)) without overflow."""
    a, b = min(logx, logy), max(logx, logy)
    if a == -np.inf:
        return b
    return math.log1p(math.exp(a - b)) + b


def _log_a_int(q, sigma, alpha):
    """log(A_alpha) for an integer order alpha (Mironov et al. 2019, Sec. 3.3).

    A_alpha = sum_i binom(alpha, i) q^i (1-q)^(alpha-i) exp((i^2 - i) / (2 sigma^2)),
    and the RDP of one sampled-Gaussian step at order alpha is log(A_alpha) / (alpha - 1).
    """
    log_a = -np.inf
    for i in range(alpha + 1):
        log_coef = (math.log(special.binom(alpha, i)) + i * math.log(q)
                    + (alpha - i) * math.log(1 - q))
        log_a = _log_add(log_a, log_coef + (i * i - i) / (2 * sigma ** 2))
    return float(log_a)


def rdp_sampled_gaussian(q, noise_multiplier, steps, orders=RDP_ORDERS):
    """RDP epsilon(alpha) after `steps` runs of the Gaussian mechanism with sampling rate q.

    q = 1 means no subsampling (every record is used in every step): RDP = alpha / (2 z^2).
    RDP composes by simple addition, so the result is steps * RDP(one step).
    """
    z = float(noise_multiplier)
    out = []
    for a in orders:
        if z == 0:
            r = np.inf
        elif q == 0:
            r = 0.0
        elif q >= 1.0:
            r = a / (2 * z ** 2)
        else:
            r = _log_a_int(q, z, int(a)) / (a - 1)
        out.append(r * steps)
    return np.array(out)


def rdp_to_epsilon(rdp, delta, orders=RDP_ORDERS):
    """Convert RDP to (epsilon, delta)-DP (Balle et al. 2020, Thm. 21). Returns (eps, best alpha)."""
    best = (np.inf, None)
    for a, r in zip(orders, rdp):
        if a <= 1 or not np.isfinite(r):
            continue
        eps = r + math.log1p(-1 / a) - (math.log(delta) + math.log(a)) / (a - 1)
        if eps < best[0]:
            best = (max(eps, 0.0), a)
    return best


def compute_epsilon(q, noise_multiplier, steps, delta):
    """Epsilon spent after `steps` sampled-Gaussian steps (q = sampling rate)."""
    if noise_multiplier is None or noise_multiplier <= 0:
        return np.inf
    return rdp_to_epsilon(rdp_sampled_gaussian(q, noise_multiplier, steps), delta)[0]


def find_noise_multiplier(target_epsilon, q, steps, delta, lo=0.05, hi=500.0, tol=1e-3):
    """Smallest noise multiplier z with compute_epsilon(q, z, steps, delta) <= target_epsilon.

    Binary search: epsilon decreases monotonically when the noise grows.
    """
    if compute_epsilon(q, hi, steps, delta) > target_epsilon:
        raise ValueError("target epsilon %.3g is unreachable even with z=%g" % (target_epsilon, hi))
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if compute_epsilon(q, mid, steps, delta) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def schedule(cfg, n_train, batch_size, local_epochs, rounds):
    """Return (sampling rate q, total number of noisy steps, sensitivity factor) of a plan.

    dpsgd : q = batch/n, one noisy step per expected batch -> rounds*epochs*n/batch steps.
    update: one Gaussian release per round, no subsampling (q = 1), T = rounds.
            The update of a client can change by up to 2C when its data changes (replace one
            dataset by another), so the noise multiplier is measured against 2C.
    """
    if cfg.mode == "dpsgd":
        q = min(1.0, batch_size / float(n_train))
        steps = int(rounds * local_epochs * math.ceil(n_train / float(batch_size)))
        return q, steps, 1.0
    if cfg.mode == "update":
        return 1.0, int(rounds), 2.0
    raise ValueError("no schedule for mode " + cfg.mode)


def calibrate(cfg, n_train, batch_size, local_epochs, rounds):
    """Fill cfg.noise_multiplier from cfg.target_epsilon for the planned schedule (in place).

    In "update" mode the stored noise multiplier is relative to C (sigma = z * C) and already
    includes the factor 2 of the sensitivity.
    """
    if cfg.mode == "none" or cfg.noise_multiplier is not None:
        return cfg
    q, steps, sens = schedule(cfg, n_train, batch_size, local_epochs, rounds)
    cfg.noise_multiplier = sens * find_noise_multiplier(cfg.target_epsilon, q, steps, cfg.delta)
    return cfg


class PrivacyAccountant:
    """Keeps track of the privacy budget a client has spent so far (one per client).

    Call .step(k) after k noisy steps; .epsilon() gives the (epsilon, delta) spent until now.
    """

    def __init__(self, cfg, n_train, batch_size):
        self.cfg = cfg
        self.q, _, self.sens = schedule(cfg, n_train, batch_size, 1, 1) if cfg.mode != "none" \
            else (1.0, 0, 1.0)
        self.steps = 0

    def step(self, k=1):
        self.steps += k

    def epsilon(self):
        if self.cfg.mode == "none":
            return np.inf
        if self.steps == 0:
            return 0.0
        z = self.cfg.noise_multiplier / self.sens   # noise relative to the sensitivity
        return compute_epsilon(self.q, z, self.steps, self.cfg.delta)


# ======================================================================================
# 3) Clipping and noise on model UPDATES ("update" mode, client side)
# ======================================================================================
def global_l2_norm(arrays):
    """L2 norm of a list of arrays seen as one long vector."""
    return float(np.sqrt(sum(float(np.sum(np.square(a, dtype=np.float64))) for a in arrays)))


def clip_by_global_norm(arrays, clip_norm):
    """Scale all arrays together so that their joint L2 norm is <= clip_norm.

    Returns (clipped arrays, norm before clipping). Small updates are left unchanged.
    """
    norm = global_l2_norm(arrays)
    factor = min(1.0, clip_norm / (norm + 1e-12))
    return [a * factor for a in arrays], norm


def add_gaussian_noise(arrays, std, rng):
    """Add i.i.d. N(0, std^2) noise to every coordinate of every array."""
    return [(a + rng.normal(0.0, std, size=a.shape)).astype(a.dtype) for a in arrays]


def privatize_update(new_weights, global_weights, cfg, rng):
    """Turn locally trained weights into DP-protected weights to send to the server.

        delta_w = new - global                      (what the client learned this round)
        delta_w = delta_w * min(1, C / ||delta_w||) (clipping: bounds the sensitivity)
        delta_w = delta_w + N(0, sigma^2 I)         (Gaussian noise, sigma = z*C)
        return global + delta_w

    With noise_placement="distributed" each of the K clients only adds sigma/sqrt(K).
    Returns (weights to send, info dict with the update norm before clipping).
    """
    update = [n.astype(np.float64) - g for n, g in zip(new_weights, global_weights)]
    clipped, norm = clip_by_global_norm(update, cfg.clip_norm)
    std = cfg.noise_multiplier * cfg.clip_norm
    if cfg.noise_placement == "distributed":
        std = std / math.sqrt(cfg.num_clients)
    noisy = add_gaussian_noise(clipped, std, rng)
    out = [(g + u).astype(n.dtype) for g, u, n in zip(global_weights, noisy, new_weights)]
    return out, {"update_norm": norm, "clipped": float(norm > cfg.clip_norm), "noise_std": std}


# ======================================================================================
# 4) DP-SGD local training for a Keras model ("dpsgd" mode)
# ======================================================================================
class DPSGDTrainer:
    """DP-SGD (Abadi et al. 2016) for a compiled Keras model with a softmax output.

    One noisy step:
        batch  = Poisson sample of the local training set (each example with prob. q)
        g_i    = gradient of the loss of example i              (per-example gradients)
        g_i    = g_i * min(1, C / ||g_i||)                       (per-example clipping)
        g      = (sum_i g_i + N(0, (z*C)^2 I)) / (q * n)         (noise, then average)
        apply g with the optimizer (Adam or SGD)                 (post-processing: free)
    The privacy guarantee only depends on C, z, q and the number of steps, not on the model.
    """

    def __init__(self, model, cfg, n_train, batch_size):
        import tensorflow as tf  # imported here so the accountant also works without TF
        self.tf, self.model, self.cfg = tf, model, cfg
        self.n, self.batch = n_train, batch_size
        self.q = min(1.0, batch_size / float(n_train))
        self.steps_per_epoch = int(math.ceil(n_train / float(batch_size)))
        self.rng = np.random.default_rng(cfg.seed)          # Poisson sampling
        self.noise_gen = (tf.random.Generator.from_seed(cfg.seed) if cfg.seed is not None
                          else tf.random.Generator.from_non_deterministic_state())
        if cfg.optimizer == "sgd":
            self.opt = tf.keras.optimizers.SGD(cfg.learning_rate or 0.1, momentum=0.9)
        elif cfg.optimizer == "adam":
            self.opt = tf.keras.optimizers.Adam(cfg.learning_rate or 1e-3)
        else:
            self.opt = model.optimizer
        # Variables that DP-SGD trains (frozen layers keep their initial weights).
        self.vars = [v for v in model.trainable_variables
                     if not any("/%s/" % f in "/" + v.path + "/" for f in cfg.frozen_layers)]
        self._step = tf.function(self._noisy_step, reduce_retracing=True)

    def _per_example_grads(self, x, y):
        """Gradient of every single example's loss (vectorised over the batch)."""
        tf, model = self.tf, self.model

        def one(args):
            xi, yi = args
            with tf.GradientTape() as tape:
                prob = model(xi[None], training=True)             # dropout stays active
                loss = tf.reduce_mean(
                    tf.keras.losses.sparse_categorical_crossentropy(yi[None], prob))
            return tape.gradient(loss, self.vars), loss

        return tf.vectorized_map(one, (x, y), fallback_to_while_loop=True)

    def _noisy_step(self, x, y):
        tf, C = self.tf, self.cfg.clip_norm
        grads, losses = self._per_example_grads(x, y)            # each: [batch, *shape]
        # Per-example L2 norm over ALL layers together, then clip.
        sq = tf.add_n([tf.reduce_sum(tf.reshape(g, [tf.shape(g)[0], -1]) ** 2, axis=1)
                       for g in grads])
        factor = tf.minimum(1.0, C / (tf.sqrt(sq) + 1e-12))
        noisy = []
        for g in grads:
            shape = tf.concat([[-1], tf.ones(tf.rank(g) - 1, tf.int32)], 0)
            s = tf.reduce_sum(g * tf.reshape(factor, shape), axis=0)       # sum of clipped
            s = s + self.noise_gen.normal(tf.shape(s), stddev=self.cfg.noise_multiplier * C)
            noisy.append(s / (self.q * self.n))                             # expected batch
        self.opt.apply_gradients(zip(noisy, self.vars))
        return tf.reduce_mean(losses), tf.reduce_mean(tf.cast(factor < 1.0, tf.float32))

    def train(self, X, y, epochs, accountant=None):
        """Run `epochs` local epochs of DP-SGD. Returns a dict of training metrics."""
        tf = self.tf
        losses, clip_frac, sizes = [], [], []
        for _ in range(epochs):
            for _ in range(self.steps_per_epoch):
                idx = np.flatnonzero(self.rng.random(self.n) < self.q)     # Poisson sampling
                if len(idx) == 0:
                    # Empty batch: only noise is applied (still one step for the accountant).
                    zero = [tf.zeros_like(v) for v in self.vars]
                    noise = [self.noise_gen.normal(tf.shape(v),
                                                   stddev=self.cfg.noise_multiplier
                                                   * self.cfg.clip_norm) / (self.q * self.n)
                             for v in zero]
                    self.opt.apply_gradients(zip(noise, self.vars))
                else:
                    l, c = self._step(tf.constant(X[idx]), tf.constant(y[idx]))
                    losses.append(float(l))
                    clip_frac.append(float(c))
                sizes.append(len(idx))
                if accountant is not None:
                    accountant.step(1)
        return {"train_loss": float(np.mean(losses[-self.steps_per_epoch:] or [np.nan])),
                "clipped_fraction": float(np.mean(clip_frac or [0.0])),
                "mean_batch": float(np.mean(sizes))}
