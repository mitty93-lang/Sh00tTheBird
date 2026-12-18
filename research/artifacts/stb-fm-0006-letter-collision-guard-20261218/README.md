# STB-FM-0006: descriptor-collision guard for letter pairing
Adam Joseph Rivers, Synthicsoft Labs LLC.

When a shared descriptor key has multiple observations in either stream
within a capture block, retain a nonconflicting proposal only if both
exact and jitter-tolerant routines propose the same endpoint pair.
Unique keys retain the nonconflicting reconciliation. This fixed
structural rule does not depend on positive labels, fitted thresholds
or row identities. The two proposal methods share input and need not
have independent errors, so agreement is not an identity proof.

Same exact UCI Letter split and fresh fixed ExtraTrees; simulated
clock jitter and original held replay, not equipment time evidence.
In mild dropout at magnitude 5, reconciliation paired 357 with one
mispair. The guard paired 356 with zero mispairs, 335 correct class
predictions in both. At dense magnitude 2 it gave up one correctly
paired row (831 -> 830); zero-jitter dense control unchanged at 1,213.
No held-label selection, weights, raw rows, defaults or full promotion.

Data: David Slate, UCI Letter Recognition (CC BY 4.0). Exact archive
pin in transfer.py. NumPy 2.3.5, sklearn 1.8.0. Replay:
python -B evaluate.py ORIGINAL_ZIP. Test: python -B -m unittest -q.
