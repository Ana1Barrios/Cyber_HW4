"""HW5 - Member 1: privacy configuration table (pure accounting, no training, ~10 s).

For the planned HW5 schedule (20 rounds x 5 local epochs, ~57 training samples per client)
it prints which noise multiplier z is needed for each target epsilon, and how epsilon grows
round by round. Written to results/member1_dp/privacy_table.csv for the report.

    python member1_dp/privacy_table.py
"""
import csv
import os
from pathlib import Path

import dp_core as D

ROOT = Path(os.environ.get("HW4_ROOT", Path(__file__).resolve().parent.parent))
OUT = Path(os.environ.get("HW5_RESULTS_DIR", ROOT / "results" / "member1_dp"))
N_TRAIN, ROUNDS, EPOCHS, DELTA = 57, 20, 5, 1e-5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode, batch in (("dpsgd", N_TRAIN), ("dpsgd", 16), ("update", None)):
        cfg = D.DPConfig(mode=mode)
        q, steps, sens = D.schedule(cfg, N_TRAIN, batch or 16, EPOCHS, ROUNDS)
        for eps in (1, 2, 4, 8, 16, 50):
            z = D.find_noise_multiplier(eps, q, steps, DELTA) * sens
            # noise std on the AVERAGED gradient/update, in units of C
            avg_std = z / (q * N_TRAIN) if mode == "dpsgd" else z
            rows.append({"mode": mode, "q": round(q, 3), "noisy_steps": steps,
                         "target_epsilon": eps, "delta": DELTA,
                         "noise_multiplier_z": round(z, 3),
                         "noise_std_per_coordinate_over_C": round(avg_std, 4)})
            print("%-6s q=%.3f steps=%4d  eps=%4g -> z=%7.3f (avg noise std %.4f C)"
                  % (mode, q, steps, eps, z, avg_std))
    with open(OUT / "privacy_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # epsilon after every round for the default configuration (DP-SGD, q = 1, eps = 8)
    cfg = D.calibrate(D.DPConfig(), N_TRAIN, N_TRAIN, EPOCHS, ROUNDS)
    with open(OUT / "epsilon_per_round_default.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "epsilon"])
        for r in range(1, ROUNDS + 1):
            w.writerow([r, round(D.compute_epsilon(1.0, cfg.noise_multiplier,
                                                   r * EPOCHS, DELTA), 3)])
    print("default config: z = %.3f; tables written to %s" % (cfg.noise_multiplier, OUT))


if __name__ == "__main__":
    main()
