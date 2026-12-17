# Per-coefficient temporal centering for spoken-digit inference
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Subtracting each coefficient's mean across frames removes an utterance-wide additive offset before the learned temporal head and the frozen shared acoustic features. It removes real mean information too: on clean reference inputs the prior was slightly better. This is not audio-space noise removal or evidence of camera/speaker generalization.

The pinned original Specialized UCI Spoken Arabic Digit corpus by Bedda and Hammami is CC BY 4.0 (https://doi.org/10.24432/C52C9Q). The official held speaker set was previously measured. The 13-column signed-offset condition is a new deterministic feature-space diagnostic on those same speakers, not an independent population. Fit/calibration use official train rows only. This remains an experimental checkpoint and does not change the default.
