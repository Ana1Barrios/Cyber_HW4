# HW5 – Member 1: Differential Privacy module for our federated learning

Adds differential privacy (DP) to the **final HW4 code** (Cyber_HW4 `main`: `member2_client1/`,
`member3_client2/`, `member4_client3/`, `member4_server/`). The three clients and the server
keep working as they are. Only the local training inside each client's `fit()` is replaced by DP
training, and each client reports the privacy budget ε it has spent.

The concepts and the chosen privacy configuration are explained in **[DP_EXPLANATION.md](DP_EXPLANATION.md)**.

## Put it in the repo

Copy this folder into the repo root, next to `member2_client1/`:
```
Cyber_HW4 (or the HW5 repo)/
  data/clients/...            member2_client1/fl_common.py ...
  member3_client2/  member4_client3/  member4_server/
  member1_dp/                 <- this folder
  results/member1_dp/         <- written by the scripts here
```
If the folder lives elsewhere, set `HW4_ROOT=<path to the repo>`.
Same environment as HW4 (Python 3.11, `pip install -r member2_client1/requirements-fl.txt`).
Nothing new is needed; `dp-accounting` is optional and only used by `test_dp.py` as a cross-check.

## Run (from the repo root)
```bat
python member1_dp/test_dp.py                          :: unit tests (clipping, noise, accountant)
python member1_dp/demo_dp_fl.py                       :: Flower server + 3 DP clients, eps = 8 (~15 s)
python member1_dp/demo_dp_fl.py --mode none           :: same without DP = HW4 result (0.704)
python member1_dp/demo_dp_fl.py --target-epsilon 50   :: weaker privacy
python member1_dp/privacy_table.py                    :: noise needed for each epsilon
python member1_dp/dp_sweep.py --epsilons 1 4 8 16 50 inf --seed 1   :: fast in-process sweep
python member1_dp/plot_dp.py                          :: figures from the sweep
```

## Files

| File | What it does |
|---|---|
| `dp_core.py` | **The DP mechanism.** `DPConfig` (all privacy parameters), clipping, Gaussian noise, `DPSGDTrainer` (per-example clipping + noise for any Keras model), `privatize_update` (clip + noise a model update), RDP `PrivacyAccountant`, `find_noise_multiplier` (ε → z). No Flower dependency. |
| `dp_fl.py` | **Integration with the HW4 clients.** `make_dp_client(ClientClass)` returns a DP version of any of the three final HW4 clients; `build_dp_client(k, cfg, rounds)` builds client 1, 2 or 3. |
| `dp_client.py` | Starts one DP client: `python member1_dp/dp_client.py --client-id 2 --server IP:8080 --target-epsilon 8` |
| `demo_dp_fl.py` | Demo: Member 4's FedAvg server (unchanged strategy) + the 3 DP clients over gRPC on localhost, logs ε per round |
| `dp_sweep.py` | Same algorithm without the network (FedAvg in one process), to compare many ε / C settings quickly |
| `privacy_table.py`, `plot_dp.py` | Privacy configuration table and figures for the report |
| `test_dp.py` | Sanity tests, incl. our ε vs Google's `dp_accounting` |
| `DP_EXPLANATION.md` | DP concepts, implementation, chosen configuration, first results |

## Using it in code (Member 2)

```python
import sys; sys.path.insert(0, "member1_dp")
import flwr as fl
from dp_fl import make_dp_client, load_client_class, DPConfig
Client2 = load_client_class(2)                    # = member3_client2/client2.py: Client2

DPClient2 = make_dp_client(Client2)
client = DPClient2(dp_config=DPConfig(mode="dpsgd", target_epsilon=8.0, delta=1e-5,
                                      clip_norm=1.0), rounds=20, local_epochs=5)
fl.client.start_client(server_address="127.0.0.1:8080", client=client.to_client(), insecure=True)
```
The server needs no change. Optionally add `epsilon` to the logged fit metrics (the HW4
`weighted_average` already does it, as `clients_epsilon`).
**All clients must use the same DP options and the same planned `rounds`/`local_epochs` as the
server**, because the noise is calibrated so that ε is reached exactly after the planned training.

## DP options (all scripts)

| Option | Default | Meaning |
|---|---|---|
| `--mode` | `dpsgd` | `dpsgd` = per-sample DP (DP-SGD), `update` = clip + noise the whole update (client-level DP), `none` = HW4 |
| `--target-epsilon` | 8 | privacy budget for the whole training |
| `--delta` | 1e-5 | δ |
| `--clip` | 1.0 | clipping norm C |
| `--noise-multiplier` | from ε | set z directly instead (0 = clipping only) |
| `--rounds`, `--local-epochs` | 20, 5 | planned schedule (used to calibrate the noise) |
| `--dp-batch-size` | 0 = whole local set (q = 1) | expected DP-SGD batch |
| `--optimizer`, `--lr` | sgd, 0.25 | optimizer that applies the noisy gradient |
| `--noise-placement` | local | `distributed` = each client adds σ/√3 (simulated secure aggregation, update mode) |
| `--seed` | 42 | noise seed; `-1` = non-deterministic (real deployment) |

## Outputs (`results/member1_dp/`)

| Path | Content |
|---|---|
| `demo_<mode>_eps<E>/server_rounds.csv` | per round: global-test metrics, `clients_epsilon_max`, `clients_noise_multiplier` |
| `demo_<mode>_eps<E>/final_metrics.json` | final model on global test + DP configuration + ε spent |
| `demo_<mode>_eps<E>/client<k>_rounds.csv` | local log per client: train loss, fraction of clipped gradients, ε |
| `sweep/summary.csv` | ε sweep (3 seeds); `dp_sweep.py` also writes per-run logs to `sweep/<run>/` (not committed) |
| `privacy_table.csv`, `epsilon_per_round_default.csv` | privacy configuration tables |
| `figures/f1_vs_epsilon.png`, `figures/epsilon_per_round.png` | figures |

## Results so far (global test, n = 54)

| | ε | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| FL without DP (= HW4) | ∞ | 0.704 | 0.704 |
| FL + DP-SGD, demo run | 8 | 0.444 | 0.395 |
| FL + DP-SGD, mean of 3 seeds | 8 | 0.383 | 0.360 |
| FL + DP-SGD, mean of 3 seeds | 50 | 0.531 | 0.515 |

See DP_EXPLANATION.md §6 for the full ε curve and why DP costs this much here: each client has
only ~57 samples, but the model has 142k parameters.
