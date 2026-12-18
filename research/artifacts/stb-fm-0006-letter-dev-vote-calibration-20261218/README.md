# STB-FM-0006: development-only class vote calibration
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit three matched ExtraTrees models on the same 12,925 training IDs, then
calibrate on only the disjoint 2,146 development IDs. Two proposed policies:
one global support cutoff, or one cutoff per merged predicted class.
Fixed rule: smallest quorum 1, 2, or 3 yielding at least 98% measured
development accuracy on at least 40 accepted rows. A class cohort below
40 falls back to the global rule; no qualifying cutoff means abstain.
Clean dev does not represent the simulated clock or row-loss conditions.

Exact chronological 3,597 held IDs evaluated after the policy is fixed.
Global chose unanimity, reproducing prior dense jitter2 702 correct and
8 wrong in 710 accepted. Class-specific selected policy gave 601 correct,
14 wrong in 615 accepted. Complete no-jitter control also regressed
3,079/36 to 2,588/59. The class-specific approach is not promoted.
No test thresholds selected, defaults modified, input rows or weights
exported. Accuracy and pairing identity are recorded separately.

David Slate, UCI Letter Recognition CC BY 4.0, original ZIP pin in transfer.py.
Python NumPy 2.3.5/scikit-learn 1.8.0. Replay python -B evaluate.py ZIP;
tests python -B -m unittest -q.
