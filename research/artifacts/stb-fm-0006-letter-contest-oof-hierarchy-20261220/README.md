# STB-FM-0006: leave-confusion-out hierarchical posterior
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch credit. No weights, binaries, data or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Construct each confusion-pair posterior from the appropriate nominee and rival parent roles, excluding observations from that pair in their respective roles before shrinkage, then add the unordered pair evidence once. The tenth-percentile posterior and original four-feature score are pooled equally. Fit solely on the same OOF training identities, choose cutoff solely on disjoint original development using support 20 and precision 90% per dose, and evaluate untouched held outcomes. Synthetic doses reuse identities. No model/default/weights promotion.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 653, "fit_identities": 610, "fit_rows": 835, "support_ceiling": 19}}`
