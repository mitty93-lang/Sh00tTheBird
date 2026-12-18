# STB-FM-0006: within-class tied covariance letter mixture
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit a separate four-component classwise mixture; each class shares one
matrix across its components. Other fixed choices match the previous
full covariance fit. Same pinned 12,925 training, 2,146 independent
development for coverage, and frozen 3,597 held. No held tuning.
Dense jitter2 tied 666 correct/51 wrong versus full 716/6 and weighted
720/6. Clean tied 2937/194 versus full 3093/33 and weighted 3132/20.
Reject this tied configuration, no default or weights promoted.
Only aggregate evidence, never raw glyph rows. Capture jitter is simulated.
David Slate, UCI Letter Recognition CC BY 4.0; exact pin in transfer.py.
Python evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
