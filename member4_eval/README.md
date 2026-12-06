# HW5 - Member 4: testing and evaluation

Compares FL without DP against FL with DP (tabular HW4 model and Member 3's image CNN).
Uses the team's code unchanged. Results and analysis: `results/member4_eval/RESULTS.md`.

Run from the repository root (Python 3.11):
```bash
pip install -r member2_client1/requirements-fl.txt pillow
python member4_eval/run_experiments.py   # 145 runs, about 40 min on 2 CPU cores; resumes
python member4_eval/make_report.py       # tables and figures
```
The results are already committed. `run_experiments.py` skips runs listed in
`results/member4_eval/runs.csv`; delete `results/member4_eval/` first to repeat everything.
