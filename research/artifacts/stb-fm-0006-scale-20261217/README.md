# Preserve relative MFCC trajectories when coefficient gains change
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

A per-utterance coefficient trajectory is centered and divided by its root-mean-square variation, then scaled by the median training-set variation for that coefficient. Constant columns return zero. This deliberately discards original coefficient means and scales. The experiment compares the newly fitted temporal head with the frozen centered temporal head and a same-fit standardized sequence RBF. Model selection uses only the official training partition; the new condition is deterministic bounded positive gains and offsets on the same previously measured official held speakers, not a new population, recording device or physical waveform test.

Spoken Arabic Digit, Bedda and Hammami, UCI Machine Learning Repository, https://doi.org/10.24432/C52C9Q (CC BY 4.0). This research source bundle needs the inherited STB local checkpoint; it includes no learned weights, corpus records or raw utterances. Existing default inference and full-model release status remain unchanged.
