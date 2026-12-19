# STB-FM-0006: agreed specialist abstention rescue

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This offline study tests whether the signed-training specialist can rescue abstentions from the repeated-clean specialist without changing accepted labels. A rescue is eligible only if both specialists predict the same letter and the repeated-clean specialist abstained. Candidates are ranked by their smaller top-two margin. The development rule is fixed at a minimum of 20 retained source-condition observations and at least 90% observed correctness; ties at a proposed threshold are retained together. The 2,146 development identities are evaluated at -1, 0, and +1, so the 6,438 source-condition observations are not independent.

Of 714 eligible development observations, no threshold met both requirements. Rescue therefore remained off before any held decisions; the frozen held split has zero added predictions at all five tested doses. The acceptance result is a failed gate, not evidence of recovery against a full-model baseline. Defaults, trained weights and the previous evidence are unchanged.

Replay with Python, NumPy 2.3.5 and scikit-learn 1.8.0 using original UCI Letter Recognition archive (David Slate, CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Run `python -B -m unittest -q` then `python -B evaluate.py path/to/uci.zip`. Original code and aggregate outcomes only.
