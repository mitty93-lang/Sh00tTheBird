# Cross-layout letter specialist routing
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Two fresh ExtraTrees specialists have identical training settings and use 12 observed descriptors per known layout. Both train on the same 12,925 unique grouped training rows and are compared on the same 3,597 previously held rows. The mismatch cells deliberately force the wrong specialist and zero any unavailable expected descriptor; the actual routing helper rejects unsupported layouts. No held result selected a model or a route.

Rows are actual layouts, columns are dispatched specialists. Correct counts: A→A 3,204; A→B 589; B→A 608; B→B 3,357. The complete-input control repeated 3,438 correct. This is controlled known-layout evidence, not coverage of unknown layouts or a deployment claim. No weights or data distributed; no defaults changed.

Original data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Run python cross_layout.py UCI_ZIP with RESULT.json's exact pin and dependencies, and python -m unittest -v for the exhaustive routing and independent projection checks.
