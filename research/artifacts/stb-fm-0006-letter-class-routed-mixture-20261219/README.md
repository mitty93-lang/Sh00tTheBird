# STB-FM-0006: class-routed specialist mixture

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Offline view-A letter OCR engineering checkpoint. At inference, the repeated-clean specialist's predicted letter chooses one of three fixed signed-specialist probabilities: 0, 0.3, or 0.6. A per-class route is permitted only if its clean-development group retains at least the baseline correct accepts and no more incorrect accepts. Minimum development count 25 in each perturbation cell; model weights and incumbent margin already fixed. Only development data choose the routes. The class means predicted category, not true held label.

On the same 3,597 held identities and common margin, routing improves correct accepted counts and does not increase wrong accepts against the repeated-clean specialist at all five doses. Clean 2,903/120→2,913/120, -2 2,306/207→2,365/190, +2 2,343/201→2,398/179 (correct/wrong). Against the fixed 0.6 mixture at the same margin, it is better on clean but does not match strong-drift reach. This is a specialist-level benchmark, not full release eligibility. No defaults, deployed weights or promotion; all prior aggregate evidence retained exactly.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0 and original David Slate UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. Original code and aggregate outcomes only.
