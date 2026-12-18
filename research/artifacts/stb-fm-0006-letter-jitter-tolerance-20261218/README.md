# STB-FM-0006: two regimes with per-record capture jitter
Adam Joseph Rivers, Synthicsoft Labs LLC.

The previous dual regime model uses exact times. This cycle introduces fixed
±2 row-unit tolerance around candidate shifts, only accepting a unique best
correspondence set (different centers producing the same set are equivalent).
Up to two greedy disjoint rounds; it stops if top edge sets differ. Two
underlying phases (+17 and -24) change halfway through each simulated capture
block; a deterministic label-independent per-record perturbation uses fixed
magnitudes 0, 1, 2, and 5. Individual row IDs are used for synthetic time
construction and evaluation, never pairing. Block tags are shared metadata.

Actual frozen UCI Letter held rows and fresh matched ExtraTrees:
under dense dropout and perturbation magnitude 2, 759 pairs with 723
correct classifications versus exact timing 174 pairs with 167 correct.
Zero detected mispairs in both. Without jitter, exact timing retained all
1,213 while the tolerant candidate retained 759. This clean-control
regression means the candidate is not a default replacement. Magnitude 5
yielded 182 pairs versus zero; the policy did not infer arbitrary drift.

Read source David Slate, UCI Letter Recognition (CC BY 4.0) original ZIP at
https://archive.ics.uci.edu/static/public/59/letter+recognition.zip and pin
in transfer.py. Use NumPy 2.3.5, sklearn 1.8.0; replay `python -B evaluate.py ZIP`;
test `python -B -m unittest -q`. No rows or weights included.
