# STB-FM-0006: reconcile exact and jitter-tolerant letter pairs
Adam Joseph Rivers, Synthicsoft Labs LLC.

This fixed reconciliation keeps a proposed pair if neither method supplies
a competing endpoint. Shared duplicates are counted once. It is not a
proof that a single unchallenged edge is correct. No calibration or
selection from held labels. Same original UCI Letter split and freshly
fit 48-tree model, same fixed synthetic capture blocks and perturbation.

Dense loss, jitter magnitude 2: exact 174 pairs, tolerant 759, reconciled
831 (792 correctly classified and zero detected mispairs). Zero jitter:
reconciled restores exact's 1,213 pairs versus tolerant's 759. Mild loss,
magnitude 5: one detected mispair among 357 reconciled pairs. No default
or full-model promotion. Original row index simulates time and scores
identity; not runtime sensor data. David Slate, UCI Letter Recognition,
CC BY 4.0, archive hash in transfer.py. With NumPy 2.3.5 and sklearn 1.8.0:
python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
