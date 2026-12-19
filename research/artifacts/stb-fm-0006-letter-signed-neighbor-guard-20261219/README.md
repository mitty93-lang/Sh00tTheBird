# STB-FM-0006: signed-neighbor corroboration

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Non-promoted OCR engineering checkpoint. A recovery candidate is considered only if the same letter remains corroborated by both spline predictors after one upward and one downward step on a fixed sparse descriptor support. The cutoff is chosen only on the 2,146 development rows (27 eligible candidates); all historical held splits are fixed. A held record is never used to choose the gate.

Compared with the existing tiebreak, the safeguard discards two correct recoveries in each of the sparse-down dropout regimes and retains all of their erroneous recoveries (complete 14/2, dense 4/1, mild 6/1 correct/wrong). It does not solve the failure, and the original defaults and weights are unchanged. All historical aggregates remain exactly matched. Stress variants reuse the same held pairs.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0 with David Slate's UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. Aggregate results and original replay code only.
