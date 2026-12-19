# STB-FM-0006: cellwise two-view rescue gate

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

The benchmark tests a shared rescue threshold satisfying 90% observed precision and minimum support 20 independently on each of three development drift doses. It keeps previously accepted OCR decisions unchanged. Eligible counts 273/240/282; development-only cutoff 0.075. At full held roster, -2/clean/+2 add 381/55, 224/46 and 378/49 correct/wrong respectively; all three miss the 90% held benchmark. No prior metrics, weights or defaults changed. Stress simulations reuse the same fixed 3,597 held identities.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0. UCI Letter Recognition, David Slate, CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter). Run python -B -m unittest -q and python -B evaluate.py path/to/uci.zip. Original files and aggregate results only.
