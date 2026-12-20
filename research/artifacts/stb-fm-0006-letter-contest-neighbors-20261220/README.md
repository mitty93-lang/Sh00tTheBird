# STB-FM-0006: identity-balanced five-neighbor calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch credit. No data, binaries, weights or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Fit one median feature representative per fitting development identity, labeling it correct only if every eligible observed dose classification was correct. Normalize by fitting representative scale; fixed five nearest identities vote, ties ordered by original identity. Select a shared cutoff only on non-fitting development identities with unchanged support 20 and precision 90% per dose. Frozen held labels are evaluation-only and doses reuse identities. No defaults, weights or promotion.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "identity_balanced_neighborhood_calibration": {"calibration_identities": 64, "calibration_rows_by_dose": [27, 21, 39], "fit_identities": 35, "positive_fit_identities": 31, "support_ceiling": 0}, "threshold": null}`
