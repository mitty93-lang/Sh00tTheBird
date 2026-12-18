# STB-FM-0006: minimum constituent support for letter estimates
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fix the weighted pooled winner, but use the least constituent tree vote
support for that class as acceptance confidence; this is distinct from
pooled raw or normalized top-two margin. Use clean development only to
match prior unanimity coverage, then compare on exact held letter pairs.
Cutoff 13 of 48, with boundary ties. No test-derived thresholds.

Independent training/development/held sizes: 12,925/2,146/3,597. Dense
jitter2 baseline raw margin 720 correct/6 wrong, minimum-view support
707/11. Complete zero jitter falls from 3,132/20 to 3,083/36. Mild
jitter2 falls from 1,851/11 to 1,800/20. The minimum-support method fails
this comparative gate. No defaults or fitted model weights exported.
Clock perturbations are simulated; source rows not included.

David Slate, UCI Letter Recognition CC BY 4.0. Original archive fingerprint
in transfer.py; Python with NumPy 2.3.5 and scikit-learn 1.8.0. Use
python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
