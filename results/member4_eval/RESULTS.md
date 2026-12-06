# HW5 Member 4: testing and evaluation

3 clients, FedAvg, 20 rounds × 5 local epochs, global test set, δ = 1e-5, C = 1 unless stated.
Mean over 5 seeds. Full tables: [TABLES.md](TABLES.md) and `tables/*.csv`.

## 1. FL without DP vs FL with DP-SGD

| Track | Configuration | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|
| Tabular (HW4) | No DP | 0.704 | 0.717 | 0.697 | 0.702 |
| Tabular | DP, ε = 50 | 0.541 | 0.586 | 0.533 | 0.529 |
| Tabular | DP, ε = 8 | 0.370 | 0.344 | 0.362 | 0.328 |
| Image | No DP (same code, DP off) | 0.362 | 0.305 | 0.387 | 0.321 |
| Image | DP, ε = 50 | 0.329 | 0.296 | 0.342 | 0.267 |
| Image | DP, ε = 8 | 0.208 | 0.058 | 0.198 | 0.086 |

![privacy-utility](figures/fig1_privacy_utility.png)

## 2. Findings

- **Privacy costs utility.** Tabular macro-F1 falls from 0.70 to 0.53 (ε = 50), 0.33 (ε = 8)
  and 0.15 (ε = 1, below the 0.20 random-guess level).
- **Noise causes most of the loss.** Clipping alone gives 0.61 on the tabular model (−0.09);
  adding noise for ε = 8 removes another 0.28. On the image model clipping alone costs nothing
  measurable (0.33 vs 0.32).
- **Image model with ε ≤ 8 does not learn.** Accuracy is about 0.19–0.21; always predicting
  the largest test family would give 0.25. Even without DP the model is weak.
- **Clipping norm C (0.2–5) and δ (1e-3 to 1e-7)** change macro-F1 by less than about one
  standard deviation from the default. Smaller δ needs more noise (z = 5.22, 6.38, 7.38).
- **DP-SGD beats update mode** (0.33 vs 0.15 at ε = 8). Update mode still reaches only 0.34 at
  ε ≈ 1000. The two protect different units (one sample vs a client's whole dataset), so the
  same ε is not the same guarantee.

![parameters](figures/fig4_parameters.png)

## 3. Training performance

- Without DP the tabular model levels off around round 12. At ε = 8 and ε = 1 the training
  loss grows over the rounds: the noise dominates the updates.
- **Time:** DP showed no measurable slowdown at this scale (image: about 20–21 s with or
  without DP). The tabular DP runs are faster (4.8 s vs 16.7 s) only because the code paths
  differ (one full-batch compiled step per epoch vs Keras mini-batches). Do not report this as
  a DP speed-up.
- **Communication:** unchanged by DP (141,829 parameters per update for tabular, 1,957 for image).

![convergence](figures/fig2_convergence.png)

## 4. Per-family behaviour

At ε = 8, lokibot (smallest test family) drops most on the tabular model (F1 0.63 to 0.13);
amadey stays the easiest (0.91 to 0.51). On the image model amadey drops from 0.68 to 0.00.
See table T6.

![confusion](figures/fig3_confusion.png)

## 5. Checks against teammates' runs

- Over the real Flower/gRPC network: no DP gives accuracy 0.704, F1 0.702; DP ε = 8 (seed 42)
  gives 0.444 / 0.395, matching Member 2.
- **Report 5-seed means, not single runs.** Member 2's seed 42 gives F1 0.395 at ε = 8 and
  0.475 at ε = 50; the means are 0.328 and 0.529.
- **Image baseline.** Member 3's "matched" non-DP run uses SGD without momentum, while the DP
  pipeline uses momentum 0.9. The like-for-like reference is the DP code with noise and
  clipping off (F1 0.321, not 0.193).
- `image_common.build_model()` sets no seed, so Member 3's single runs are not exactly
  reproducible. This evaluation sets the seed from outside; Member 3's files are unchanged.
- Member 2's "update mode + noise" figures (0.147 / 0.201) are the distributed-noise variant.

## 6. Limitations (for the report)

- Very small test sets: 95 % interval for accuracy is about 0.57–0.81 (tabular, no DP) and
  0.24–0.50 (image, no DP). The ± values cover seed variation only, not test-sample uncertainty.
- About 50–60 training samples per client is close to the worst case for DP.
- No separate tuning set; comparing settings on the test set is not counted in ε.
- Secure aggregation is not implemented; "distributed noise" is a simulation.
- ε is per client for the model weights; seeded noise is for reproducibility, not deployment.

## Conclusion

The integrated FL + DP system works, but with this amount of data a meaningful budget (ε = 8)
costs more than half of the tabular macro-F1 and leaves the image model at chance level.
ε = 50 keeps more utility but is a weak guarantee. More samples per client is the first thing
to try.
