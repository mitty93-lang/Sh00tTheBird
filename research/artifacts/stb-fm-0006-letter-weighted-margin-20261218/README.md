# STB-FM-0006: confidence margin for weighted letter fusion
Adam Joseph Rivers, Synthicsoft Labs LLC.

Keep the development-only weighted class prediction unchanged, but compare
acceptance by top two class scores' difference versus the top score alone.
Both cutoffs match the same unanimous acceptance count on 2,146 independent
development rows; fixed tie rule retains boundary ties. Margin cutoff 69/288.
The 3,597 original held letter rows are scored only after freezing the rule.

On actual pinned held UCI Letter experiment, complete zero jitter:
weighted top 3,100 correct/32 wrong, margin 3,132/20. Dense jitter2
weighted top 718/10, margin 720/6. Mild jitter2 weighted top 1,826/20,
margin 1,851/11. There are coverage tradeoffs: dense jitter5 accepted
166 with top score and 163 with margin; one vs zero incorrect.
These are bounded synthetic clock conditions on a frozen split, no
universal confidence claim or promotion. Exact training 12,925 IDs.

UCI Letter Recognition by David Slate, CC BY 4.0. Exact original archive
pin in transfer.py; with NumPy 2.3.5/scikit-learn 1.8.0 run
python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
