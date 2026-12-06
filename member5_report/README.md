# HW5 – Member 5: integration, report and submission

This folder holds the integration and documentation work for Homework 5.
Run everything from the repository root (Python 3.11, see `member2_client1/requirements-fl.txt`).

## What was integrated

| Part | Source | State in this branch |
|---|---|---|
| Member 1 – DP module | `member1_dp/` | merged via main (PR #4) |
| Member 2 – FL + DP integration runs | `results/member1_dp/` | merged via main (PR #4) |
| Member 3 – malware image model | `image_*.py`, `malware_images/` | merged via main (PR #5) |
| Member 4 – testing and evaluation | `member4_eval/`, `results/member4_eval/` | branch `hw5member4/evaluation`, this branch starts from it |
| Member 5 – this folder | `member5_report/`, `reports/`, `results/member5_integration/` | this branch |

## Changes to teammates' files

- `image_*.py`, `malware_images/scripts/prepare_malware_images.py`: comments and docstrings
  added (the assignment requires commented code). No code line changed, except:
- `image_client.py`, two integration fixes marked `[Member 5 integration fix]`:
  `self.cw = None` (DPTrainer reads the class weights in `--mode none/update`) and
  `info.get("clipped_fraction", 0.0)` (only DP-SGD reports it). Before the fix,
  `python image_demo.py --mode none` crashed and the server waited forever. DP runs are unaffected.

## Files

| File | Purpose |
|---|---|
| `make_workflow_diagram.py` | system workflow figure → `reports/figures_hw5/workflow.png` |
| `make_sample_images.py` | one malware image per family → `reports/figures_hw5/sample_images.png` |
| `build_report.js` | generated the first version of `reports/Papois_HW5_Report.docx` (needs `npm install docx@9`; re-running overwrites manual edits) |
| `build_zip.py` | builds `Papois_HW5.zip` for Moodle |

## Integration check (`results/member5_integration/`)

Unit tests and four end-to-end Flower runs on the merged code; full console logs in `logs/`,
metrics in `runs/`.

| Check | Result |
|---|---|
| `member1_dp/test_dp.py` | all passed; with `dp-accounting` installed the accountant matches Google's library to 4 decimals (`logs/01b_…`) |
| `member1_dp/demo_dp_fl.py --mode none` | acc 0.704, macro-F1 0.704 (= HW4) |
| `member1_dp/demo_dp_fl.py` (ε = 8, seed 42) | acc 0.444, macro-F1 0.395, ε = 8.00 (= Member 2) |
| `image_demo.py --mode none` | acc 0.354, macro-F1 0.332 (single unseeded run) |
| `image_demo.py` (ε = 8) | acc 0.229, macro-F1 0.154, ε = 8.00 (single unseeded run) |

The image numbers differ from Member 4's 5-seed means because `image_common.build_model()` sets
no seed. The report uses Member 4's seeded means.

## Rebuild figures and the ZIP

```bash
python member5_report/make_workflow_diagram.py
python member5_report/make_sample_images.py
python member5_report/build_zip.py        # -> Papois_HW5.zip (without *.keras models and HW4 report)
```
