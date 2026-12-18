# Coarse capture-window pairing under stream phase error
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

We applied three predeclared bucket widths, 16, 64, and 256 row-index units, to exact UCI Letter complementary held views. Each compares synchronized windowing to a fixed right-stream shift of eight units. Row indices stand in for timing metadata; no physical timing, deployments or production identity are certified. Dropout assignments and layout choices use no held labels.

For dense dropout, the raw overlap joined 1,171 pairs with 7 mispairs. Width 16 synchronized joined 1,213 with zero mispairs; the same width shifted joined 603 with zero. Width 256 synchronized joined 1,211 with one mispair. For mild dropout the width-64 shift induced 1 mispair compared with zero synchronized. A narrow bucket can tighten matching if grids align, but an offset can cut coverage sharply. The experiment did not select a default.

David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Source, synthetic checks and aggregate evidence only, without data or weights. Reproduce with python phase.py UCI_ZIP, pinned deps in RESULT.json, and python -m unittest -v.
