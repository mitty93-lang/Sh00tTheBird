# Layout-conditioned letter specialist
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

A known, documented sensor layout may justify a dedicated head instead of feeding placeholders to the clean head. This comparison freshly fits a specialist that sees only the twelve present UCI Letter descriptors, using the same 12,925 training rows, ExtraTrees configuration and exact 3,597 held rows as the matched previous study. The dedicated head is fitted without held labels. Its supported mask is exactly {11,12,13,14}; unsupported layouts are held by the supplied routing checker. This is known-mask specialization, not generalization to an unseen mask.

The matched clean route reproduced 3,438 correct of 3,597. On the known four-loss layout, the matched zero-filled clean head returned 1,054 correct versus the dedicated specialist's 3,204. No release or default change. Independent routing checks cover every subset of the sixteen features, not model performance across those subsets.

David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. No data or weights redistributed. Run python specialist.py UCI_ZIP on the archive pinned in RESULT.json, and python -m unittest -v for source checks. NumPy and scikit-learn versions are recorded.
