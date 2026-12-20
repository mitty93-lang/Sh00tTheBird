# STB-FM-0006: monotone worst-dose contested ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable distribution requires full license and exact launch credit. No binaries, weights, data or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Fit one of 15 fixed nonnegative three-axis weight vectors on the same identity-disjoint development fold, maximizing worst-dose pair ordering with exact ties. Favor specialist and B confidence relative to A's identified rival, and penalize A's rival advantage. Select cutoff separately on non-fitting development identities with unchanged support 20 and precision 90% at each dose. Held identities are only evaluated after fitting and selection; doses share identities. No serving defaults or weights changed.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "identity_disjoint_rank_calibration": {"calibration_identities": 64, "fit_identities": 35, "fit_worst_auc": 0.8125, "rows_by_calibration_dose": [27, 21, 39], "rows_by_fit_dose": [15, 18, 16], "support_ceiling": 1, "weights": [2, 0, 2]}, "threshold": null}`
