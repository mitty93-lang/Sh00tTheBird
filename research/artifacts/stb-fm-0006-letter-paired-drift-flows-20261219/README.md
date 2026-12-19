# STB-FM-0006: paired drift outcome attribution

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This engineering checkpoint adds paired transitions from unchanged view A to each of five fixed signed doses on the same held UCI roster. It distinguishes an existing correct prediction becoming wrong, an existing prediction abstaining, and a previously skipped pair becoming accepted. It does not calibrate or promote a model.

Across complete/dense/mild cohorts at minus two, the incumbent abstained on 211/58/138 formerly correct pairs, while the version with tiebreak abstained on 195/53/128. Neither converted an existing correct prediction directly to wrong in those three cells; new mistakes came from formerly skipped pairs. The tiebreak reopened cases without recovering the full losses. All zero-dose transitions were diagonal and all margins matched the prior frozen aggregates.

Source replay: Python, NumPy 2.3.5, scikit-learn 1.8.0; UCI Letter Recognition (David Slate, CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. Aggregates only; no corpus or weights are redistributed. Stress conditions overlap and are not independent datasets.
