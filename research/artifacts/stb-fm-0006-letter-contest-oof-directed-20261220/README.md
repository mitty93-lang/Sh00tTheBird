# STB-FM-0006: directed confusion-role calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch credit. No weights, data, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Add a regularized directed contrast to each unordered confusion-pair offset. Reversing nominated and rival letters negates the contrast without changing their shared offset. This tests a structural assumption about the out-of-fold fitting population, not a response to held labels. Preserve the original disjoint development cutoff of 20 decisions and precision 90% per dose. Held decisions evaluate only and synthetic doses reuse identities; no defaults or weight change.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [37, 5], "-2": [54, 7], "0": [23, 6], "1": [39, 8], "2": [55, 7]}, "dense": {"-1": [7, 3], "-2": [14, 2], "0": [3, 4], "1": [7, 3], "2": [19, 3]}, "mild": {"-1": [28, 2], "-2": [34, 5], "0": [17, 4], "1": [28, 4], "2": [37, 5]}}, "threshold": 0.809135857050995, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 653, "fit_identities": 610, "fit_rows": 835, "support_ceiling": 21}}`
