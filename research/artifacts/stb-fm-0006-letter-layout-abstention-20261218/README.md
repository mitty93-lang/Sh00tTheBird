# Pooled versus layout-specific abstention calibration
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Two exact matched ExtraTrees specialists train on 12,925 deduplicated UCI Letter rows. The separate 2,146 development rows are used only to select empirical 95% precision cutoffs, either pooled across the two layouts or selected independently, using confidence binned downward on a grid of 49 levels and preserving ties. The untouched evaluation partition has 3,597 rows reused from earlier comparisons. No held outcome selects a threshold.

Pooled development precision met target overall while layout A missed it. On held A, pooled returned 3,027 correct/199 wrong and separate returned 2,902/134. On held B these counts were 3,224/126 and 3,336/209. Separate held A met 95%, while separate held B missed it. Always-answer controls exactly reproduced 3,204 and 3,357 correct. These are empirical tradeoffs, not a guarantee for deployment.

Data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. No weights or dataset included. Run python calibrate.py UCI_ZIP with the dependencies and input pin in RESULT.json and python -m unittest -v for qualification.
