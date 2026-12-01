"""HW5 - Member 1: sanity tests for dp_core.py (python test_dp.py, about 20 seconds).

1. clipping really bounds the L2 norm by C and leaves small updates untouched,
2. the added noise has the configured standard deviation,
3. the accountant matches the closed form of the plain Gaussian mechanism,
4. the accountant matches Google's dp_accounting library (only if it is installed),
5. calibration returns a noise multiplier that reaches the target epsilon,
6. one DP-SGD step clips every per-example gradient and changes the weights.
"""

import numpy as np

import dp_core as D


def test_clipping():
    rng = np.random.default_rng(0)
    big = [rng.normal(size=(50, 20)), rng.normal(size=(20,))]
    clipped, norm = D.clip_by_global_norm(big, 1.0)
    assert norm > 1.0 and abs(D.global_l2_norm(clipped) - 1.0) < 1e-9
    small = [a * 1e-3 for a in big]
    same, _ = D.clip_by_global_norm(small, 1.0)
    assert all(np.allclose(a, b) for a, b in zip(small, same))
    print("ok  clipping: norm %.2f -> %.2f, small update unchanged" % (norm, D.global_l2_norm(clipped)))


def test_noise_std():
    rng = np.random.default_rng(1)
    zeros = [np.zeros((400, 500), dtype=np.float32)]
    noisy = D.add_gaussian_noise(zeros, 0.7, rng)[0]
    assert abs(noisy.std() - 0.7) < 0.01 and abs(noisy.mean()) < 0.01
    print("ok  noise: empirical std %.4f (target 0.7)" % noisy.std())


def test_gaussian_closed_form():
    # Without subsampling the RDP of the Gaussian mechanism is alpha * T / (2 z^2).
    z, T = 2.0, 10
    rdp = D.rdp_sampled_gaussian(1.0, z, T)
    assert np.allclose(rdp, np.array(D.RDP_ORDERS) * T / (2 * z ** 2))
    print("ok  Gaussian RDP closed form, eps(z=2, T=10, delta=1e-5) = %.3f"
          % D.compute_epsilon(1.0, z, T, 1e-5))


def test_against_dp_accounting():
    try:
        import dp_accounting
        from dp_accounting.rdp import rdp_privacy_accountant as rdp
    except ImportError:
        print("skip dp_accounting not installed (pip install dp-accounting to run this check)")
        return
    for q, z, steps in [(16 / 57, 1.1, 356), (0.01, 1.0, 10000), (1.0, 5.0, 20), (0.3, 3.0, 50)]:
        acc = rdp.RdpAccountant(list(D.RDP_ORDERS))
        ev = dp_accounting.PoissonSampledDpEvent(q, dp_accounting.GaussianDpEvent(z))
        acc.compose(dp_accounting.SelfComposedDpEvent(ev, steps))
        ref = acc.get_epsilon(1e-5)
        ours = D.compute_epsilon(q, z, steps, 1e-5)
        assert abs(ours - ref) / ref < 1e-3, (q, z, steps, ours, ref)
        print("ok  q=%.3f z=%.2f steps=%5d: eps ours %.4f vs dp_accounting %.4f" % (q, z, steps, ours, ref))


def test_calibration():
    q, steps, delta = 16 / 57, 360, 1e-5
    for target in (1.0, 4.0, 8.0):
        z = D.find_noise_multiplier(target, q, steps, delta)
        eps = D.compute_epsilon(q, z, steps, delta)
        assert eps <= target and eps > target * 0.98
        print("ok  calibration: target eps %.1f -> z = %.3f (eps %.3f)" % (target, z, eps))


def test_dpsgd_step():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(0)
    model = tf.keras.Sequential([tf.keras.Input((8,)), tf.keras.layers.Dense(4, activation="softmax")])
    model.compile(optimizer=tf.keras.optimizers.SGD(0.1), loss="sparse_categorical_crossentropy")
    cfg = D.DPConfig(mode="dpsgd", clip_norm=0.5, noise_multiplier=1.0, seed=0)
    tr = D.DPSGDTrainer(model, cfg, n_train=32, batch_size=8)
    X = np.random.default_rng(0).normal(size=(8, 8)).astype("float32") * 10   # big gradients
    y = np.arange(8) % 4
    grads, _ = tr._per_example_grads(tf.constant(X), tf.constant(y))
    norms = np.sqrt(sum(np.sum(g.numpy().reshape(8, -1) ** 2, axis=1) for g in grads))
    w0 = [w.copy() for w in model.get_weights()]
    loss, frac = tr._step(tf.constant(X), tf.constant(y))
    assert any(not np.allclose(a, b) for a, b in zip(w0, model.get_weights()))
    assert float(frac) == float(np.mean(norms > 0.5))
    print("ok  DP-SGD step: per-example grad norms %s, clipped fraction %.2f"
          % (np.round(norms, 2).tolist(), float(frac)))


if __name__ == "__main__":
    test_clipping()
    test_noise_std()
    test_gaussian_closed_form()
    test_against_dp_accounting()
    test_calibration()
    test_dpsgd_step()
    print("\nall DP tests passed")
