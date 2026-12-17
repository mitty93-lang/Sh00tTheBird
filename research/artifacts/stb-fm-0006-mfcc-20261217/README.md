# Sh00tTheBird spoken digit research source
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This source release accompanies the [14:53 UTC STB-FM-0006 missing-feature receipt](../../cycles/STB-FM-0006-20261217T145321Z.json). It does not promote a complete model, a production inference service, or a frontier result. No pretrained, inherited, optimizer, or newly fitted weights are distributed; no private records, corpus input, audio, or MFCC utterance files are distributed. No new software license is asserted by this source-history checkpoint.

- Original author-written Arabic MFCC and missing-feature scripts plus their matching aggregate results are preserved byte-for-byte. The archived scripts reference earlier model components and states not distributed here.
- The self-contained experiment is independently trainable without those components. It uses fresh original temporal weights and learns solely from the official public feature dataset. The prior held partition is shown as a reproducible retrospective comparison, not a new independent cohort or a substitute for the earlier model.
- The supplied regression checks use generated bounded feature arrays. No raw samples or pretrained weights are needed for those checks.

Data source: Mouldi Bedda and Nacereddine Hammami, Spoken Arabic Digit, UCI Machine Learning Repository, DOI https://doi.org/10.24432/C52C9Q, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. The data license is not a grant of new rights in project code. Obtain the official publisher archive separately at https://archive.ics.uci.edu/static/public/195/spoken+arabic+digit.zip and preserve its exact SHA-256.

Replay with local Python 3.12, NumPy and PyTorch CPU: run python -B stb_arabic_experimental.py fit PUBLISHER_ZIP OUTPUT_DIR in an existing empty output directory. The diagnostic labels one of ten digit contents in an already segmented 13-coefficient feature window. To replay local inference after fitting, put your resulting audio-weights.npz next to a working copy of the script and run its infer subcommand. Run test_public_audio.py to verify the synthetic parsing, boundary and transformation tests without any trained weights.
