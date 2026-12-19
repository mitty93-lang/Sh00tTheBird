# STB-FM-0006: exact clean-development acceptance floor

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Offline letter OCR engineering checkpoint. Eleven fixed specialist weights use only clean development margins and must admit at least as many correct and at most as many incorrect clean development labels as the repeated-clean specialist. Among qualifying weights select lowest worst log loss across clean and ±1 development shifts. This selects 0.6 signed-training weight, rather than 0.9 from the prior loss-only contract. Controls are fixed before examining the 3,597 frozen held identities.

Across four nonzero held doses, accepted correct improves and accepted wrong falls, but the clean holdout still shows accepted wrong 120→129 and correct 2,903→2,901. Strongest negative/positive dose accepted correct 2,306→2,481 and 2,343→2,511; wrong 207→190 and 201→166. Development acceptance constraints did not guarantee clean held non-regression. No weight release, default or promotion; prior exact aggregates preserved.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0 and original David Slate UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Use `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. Package includes original source and aggregates, no dataset or trained weights.
