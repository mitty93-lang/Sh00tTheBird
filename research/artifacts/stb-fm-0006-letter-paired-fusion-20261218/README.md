# Complementary descriptor fusion versus frozen label agreement
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

When two partial measurements come from the same held row and have complementary availability, merge exact descriptors before inference or retain only decisions both existing specialists admit and agree upon. The exact merge refuses conflicting overlapping values rather than guessing. This experiment uses synthetic masking of real pinned UCI Letter rows, not real synchronized devices.

On 3,597 held rows, the merge reconstructed every complete descriptor vector and reproduced 3,438 correct, 159 wrong, and zero withheld. Label agreement used the independently calibrated and exactly reproduced A/B confidence bin thresholds 19/11, returning 2,838 correct, 23 wrong, and 736 withheld. The experiment demonstrates a measured coverage-versus-errors choice, not new population evidence, and assumes correct same-row matching. No weights, data, or default promotion.

Data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Reproduce with python fusion.py UCI_ZIP and the pins in RESULT.json. Independent conflict rules: python -m unittest -v.
