# STB-FM-0006: equal density-tree score pooling
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit weighted tree views and full-covariance four-component densities on
the same 12,925 training IDs. Blend aligned class scores at a fixed 50/50
ratio, with coverage-matched cutoff selected only on 2,146 development
IDs. Apply the frozen rule to guarded proposals on 3,597 held IDs.
Dense jitter2 pool 709 correct/4 wrong versus weighted 720/6 and density
716/6. Clean pool 3091/13, weighted 3132/20, density 3093/33. Lower wrong
counts come with lower coverage; no automatic upgrade or promotion.
No raw training samples, weights or defaults. Simulated timing jitter.
David Slate, UCI Letter Recognition CC BY 4.0; original pin transfer.py.
Run python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
