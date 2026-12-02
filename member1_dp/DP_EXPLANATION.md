# HW5 – Member 1: Differential Privacy in our federated malware classifier

This document explains the DP concepts we use, how they are implemented in `member1_dp/`, and
which privacy configuration we chose and why. Numbers come from runs on the final HW4 code
(Cyber_HW4 `main`: Client 1/2/3, Member 4's FedAvg server, `fl_common.py`), 20 rounds × 5 local
epochs, evaluated on `global_test.csv` (n = 54).

## 1. Why DP on top of federated learning?

In HW4 no client sends raw data: only model weights go to the server. That is not a privacy
guarantee. Model updates can leak training data: membership inference ("was sample X in client 2's
data?") and gradient inversion attacks can recover information about individual samples from the
weights. Differential privacy bounds that leakage mathematically, whatever the attacker knows.

## 2. The definition: (ε, δ)-differential privacy

A randomised algorithm M is (ε, δ)-DP if for any two datasets D and D′ that differ in one record,
and for any set of outputs S:

  P[M(D) ∈ S] ≤ e^ε · P[M(D′) ∈ S] + δ

In plain words: what an observer sees is almost equally likely whether or not one particular
sample was used for training, so the observer cannot tell whether it was.

- **ε (epsilon), the privacy budget.** Smaller means stronger privacy. ε = 1 is strong, ε ≈ 8 is
  commonly used in practice for deep learning (Abadi et al. 2016 report ε = 2–8), and ε ≥ 50 is
  weak. ε adds up over training: every round "spends" part of it.
- **δ (delta)**, the probability that the ε bound fails. It must be much smaller than 1/n. Each
  client has n ≈ 57 training samples, so 1/n ≈ 0.018; we use **δ = 10⁻⁵**.
- **"One record"** decides what is protected. In our default (DP-SGD) it is **one malware sample**
  of a client (sample-level DP). In the alternative "update" mode it is a client's **whole
  dataset** (client-level DP).

## 3. The two ingredients: clipping and Gaussian noise

**Clipping bounds the sensitivity.** Noise only hides a record if we know the most that one record
can change the result. We force this bound by clipping: a vector g is scaled down to L2 norm C if it
is longer,

  g ← g · min(1, C / ‖g‖₂)

so one record can move the (summed) result by at most C. C is the **clipping norm**; it is the
sensitivity of the mechanism.

**The Gaussian mechanism hides the record.** We add noise N(0, σ²I) to every coordinate, with
σ = z · C. z is the **noise multiplier**. For a fixed number of steps, ε depends only on z (and
the sampling rate), not on C or on the model: larger z gives smaller ε and noisier training.

**Post-processing is free.** Anything computed from a DP output (the optimizer step, FedAvg on
the server, evaluation) keeps the same (ε, δ). That is why the server does not change at all.

## 4. What we implemented (`dp_core.py`)

### Mode `dpsgd` (default): DP-SGD on every client (Abadi et al. 2016)

In every local step, client k:

1. draws a batch by Poisson sampling (each sample is included with probability q = batch/n),
2. computes the gradient of **each sample separately** (per-example gradients, vectorised with
   `tf.vectorized_map`),
3. clips every per-example gradient to L2 norm ≤ C (over all layers together),
4. sums them, adds Gaussian noise N(0, (zC)²I), divides by the expected batch size q·n,
5. applies the noisy gradient with the optimizer (SGD with momentum 0.9).

The weights sent to the server after a round are therefore (ε, δ)-DP with respect to any single
sample of that client. Because every round is accounted for, the guarantee covers **everything the
client sends during the whole training**, and an honest-but-curious server learns nothing more.

### Mode `update`: clip and noise the whole model update (Wei et al. 2020 / DP-FedAvg)

The client trains normally, then privatises the update before sending it:

  Δ = w_local − w_global, Δ ← clip(Δ, C), Δ ← Δ + N(0, σ²I), send w_global + Δ

This protects a client's whole dataset (client-level DP). Changing the dataset can change Δ by up
to 2C, so the accountant uses sensitivity 2C. With `--noise-placement distributed`, each of the K = 3
clients adds σ/√K, so that the **sum** has noise σ. This is the idea of the distributed DP paper
suggested in the assignment (Kairouz et al. 2021). It is only valid if the server sees only the sum
(secure aggregation), which Flower supports but we do not implement, so we treat it as a simulation.

### Privacy accounting

We track the budget with **Rényi DP** (Mironov 2017). The RDP of one step of the sampled Gaussian
mechanism has a closed form for integer orders α (Mironov et al. 2019). RDP composes by addition
over steps, and is then converted to (ε, δ) (Balle et al. 2020):

  ε = min over α of [ RDP(α) + log(1 − 1/α) − (log δ + log α)/(α − 1) ]

`find_noise_multiplier()` binary-searches the smallest z that reaches the target ε for the planned
schedule (rounds × local epochs × steps per epoch). Each client keeps a `PrivacyAccountant`
and reports the ε spent so far after every round as the fit metric `epsilon`. `test_dp.py` checks that our ε
matches Google's `dp_accounting` library to 4 decimals.

## 5. The chosen privacy configuration

| Parameter | Value | Why |
|---|---|---|
| Mechanism | DP-SGD (`--mode dpsgd`) | Protects each malware sample. Client-level DP needs many clients; with 3 it is unusable (§6). |
| Target ε | **8** | Usual "meaningful but practical" value for deep learning. The privacy/accuracy curve is in §6. |
| δ | 10⁻⁵ | ≪ 1/n ≈ 0.018 |
| Clipping norm C | 1.0 | Per-example gradients are larger than 1, so almost all are clipped (`clipped_fraction` ≈ 1 in the logs); C = 0.2 and 5 gave no better results |
| Noise multiplier z | **6.38** (computed from ε) | σ = 6.38 per coordinate on the summed gradient; 0.11·C after averaging over 57 samples |
| Batch | whole local training set (q = 1) | With only 57 samples per client, one large batch per epoch gives the best signal-to-noise ratio. Batch 16 (q = 0.28) needed 4× more steps and did worse. |
| Optimizer | SGD, lr 0.25, momentum 0.9 | Adam (HW4) amplified the noise in rarely-used coordinates and stayed near chance |
| Schedule | 20 rounds × 5 local epochs = 100 noisy steps per client | Same as HW4 |
| Class weights | off | HW4's balanced weights are computed from the private labels; families are nearly balanced anyway |
| Noise RNG | seeded (42 + 1000·client) for reproducibility | For a real deployment use `--seed -1` (non-deterministic) |

ε spent after each round with this configuration (`results/member1_dp/epsilon_per_round_default.csv`):
round 1: 1.46, round 5: 3.59, round 10: 5.32, round 20: 8.00.

Noise needed for other budgets (`results/member1_dp/privacy_table.csv`, same schedule):

| target ε | 1 | 2 | 4 | 8 | 16 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| z, DP-SGD q = 1 (default) | 40.5 | 21.5 | 11.6 | 6.38 | 3.66 | 1.58 |
| z, DP-SGD batch 16 (q = 0.28) | 22.8 | 12.2 | 6.60 | 3.70 | 2.21 | 1.09 |
| z, update mode (relative to C) | 36.2 | 19.2 | 10.4 | 5.71 | 3.28 | 1.42 |

## 6. First results (for Member 4 to extend)

Macro-F1 on the global test set. The DP-SGD rows are the mean of 3 noise seeds (min–max in brackets):

| Configuration | ε | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| FL without DP (HW4, reproduced exactly) | ∞ | 0.704 | 0.704 |
| Clipping only, no noise | ∞ | 0.611 | 0.610 |
| DP-SGD | 50 | 0.531 | 0.515 [0.48–0.55] |
| DP-SGD | 16 | 0.420 | 0.387 [0.35–0.44] |
| **DP-SGD (default)** | **8** | 0.383 | **0.360** [0.34–0.38] |
| DP-SGD | 4 | 0.253 | 0.225 [0.18–0.29] |
| DP-SGD | 1 | 0.198 | 0.144 [0.10–0.19] |
| Update mode (client-level) | 8 / 50 / 1000 | 0.20 / 0.22 / 0.43 | 0.15 / 0.17 / 0.36 |

![macro-F1 vs epsilon](../results/member1_dp/figures/f1_vs_epsilon.png)

Flower demo over gRPC with the default configuration (`demo_dp_fl.py`): accuracy 0.444, macro-F1
0.395, ε = 8.00 for every client.

**How to read this:**
- DP costs accuracy, and the cost grows as ε shrinks: this is the privacy–utility trade-off.
- Clipping alone already costs about 0.09 F1. Most of the remaining loss comes from the noise.
- Our setting is close to the worst case for DP. Each client has only ~57 samples, while the
  model has 141,829 parameters and noise is added to every one of them. DP works best with many
  samples per client. With 10× more data, the same ε needs about 10× less noise per averaged
  gradient.
- Client-level DP ("update" mode) needs noise that dominates the update of a single client,
  because with 3 clients one client is a third of the federation. It only works with hundreds
  of clients, which is why we do not use it.
- With n = 54 test samples, differences of a few points are noise (see Member 5's CIs from HW4).
- The global test loss is high (≈ 8) because the noisy model is over-confident. Accuracy and
  F1 are the metrics to compare.

## 7. Limitations and honest notes

- The guarantee covers the **model weights a client sends**. The validation metrics each client
  reports in `evaluate()` (accuracy and F1 on its local 20 %) are computed without noise and are
  outside the guarantee. We keep them for the experiment, but a real deployment would not send them.
  `fit()` only sends ε, time and z; the training loss stays in the local CSV.
- The number of training samples n_k that FedAvg needs is sent in clear, as in HW4.
- The model has no BatchNorm (BatchNorm mixes samples within a batch, so per-example clipping
  would no longer bound one sample's influence). If Member 3's image CNN uses it, replace it by
  GroupNorm/LayerNorm or none.
- `noise_placement="distributed"` is only a simulation without secure aggregation.

## References

- M. Abadi et al., "Deep learning with differential privacy," ACM CCS 2016 (DP-SGD, moments accountant).
- K. Wei et al., "Federated learning with differential privacy: algorithms and performance analysis," IEEE TIFS 15, 2020.
- P. Kairouz, Z. Liu, T. Steinke, "The distributed discrete Gaussian mechanism for federated learning with secure aggregation," ICML 2021.
- H. B. McMahan et al., "Learning differentially private recurrent language models," ICLR 2018 (DP-FedAvg).
- I. Mironov, "Rényi differential privacy," CSF 2017; I. Mironov, K. Talwar, L. Zhang, "Rényi differential privacy of the sampled Gaussian mechanism," 2019.
- B. Balle et al., "Hypothesis testing interpretations and Rényi differential privacy," AISTATS 2020.
