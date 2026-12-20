# STB-FM-0006: matched OOF contender coalescing
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers first-party source. Applicable executable distributions require full license and exact launch attribution. No weights, binaries, raw data or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Average duplicate OOF training feature vectors only when the original identity, synthetic dose, nominated letter, and rival letter all agree. Do not conflate different role predictions. Weight each original training identity to one total unit after coalescing. Keep the same symmetric score, original disjoint development cutoff and support 20 at 90% per dose. Held labels evaluate only; each held perturbation reuses identities. No defaults, weights or promotion.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [43, 7], "-2": [59, 9], "0": [25, 6], "1": [43, 7], "2": [57, 9]}, "dense": {"-1": [8, 3], "-2": [17, 3], "0": [4, 3], "1": [10, 3], "2": [20, 5]}, "mild": {"-1": [32, 3], "-2": [39, 5], "0": [19, 3], "1": [33, 5], "2": [41, 7]}}, "threshold": 0.8075071646534433, "train_side_calibration": {"cross_regime_merge": {"after": 1527, "before": 1589, "matched_groups": 62}, "dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1217, "fit_identities": 1044, "fit_rows": 1527, "negative_fit_weight": 190.01666666666665, "positive_fit_weight": 853.9833333333333, "support_ceiling": 20, "total_fit_weight": 1044.0}}`
