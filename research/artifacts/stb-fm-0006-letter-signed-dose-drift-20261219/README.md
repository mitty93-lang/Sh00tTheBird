# STB-FM-0006: signed sparse descriptor dose, view A

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This offline letter recognition engineering checkpoint uses fixed signed descriptor steps on exactly the view A sparse support from the previous single-view experiment. Original pairing identities and view B descriptors are unchanged. It adds 12 cells (four doses by three dropout regimes), including zero-dose controls that must reproduce every matched aggregate. The -1 dose is the existing one-view A comparator; ±1 and ±2 share the same label-free row/descriptor support; clipping at 0 and 15 is intentional.

The zero-dose controls matched every existing guarded result. Minus two reopened 26/8/16 correct and zero wrong across complete/dense/mild, but harmonic itself added 8/3/5 errors compared with zero, so the combined outcomes are worse on errors. Plus two opened 20/5/12 correct and 1/0/0 wrong; plus one opened 8/1/6 correct and zero wrong. The prior minus-one error is not monotonic in signed magnitude. No promotion.

These stress cells reuse the same held UCI rows and are simulated, not independent datasets. Thresholds, classifier defaults and weights were not changed. Only original engineering code and aggregate results are packaged.

UCI Letter Recognition (David Slate, CC BY 4.0): https://archive.ics.uci.edu/dataset/59/letter. Python with NumPy 2.3.5/scikit-learn 1.8.0. Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`.
