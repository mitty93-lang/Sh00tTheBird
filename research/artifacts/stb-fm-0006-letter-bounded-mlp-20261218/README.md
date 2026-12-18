# STB-FM-0006: bounded hidden-layer model on frozen letters
Adam Joseph Rivers, Synthicsoft Labs LLC.

New fixed-seed 64-ReLU-unit classifier, capped at 110 Adam epochs. This
fit hit the iteration limit without satisfying optimizer convergence.
Same pinned 12,925 training, independent 2,146 development coverage
cutoff, and 3,597 held letter IDs. Held dense jitter2 neural 609 correct/
121 wrong versus weighted 720/6; complete clean 2619/525 vs 3132/20.
No promotion, weights or raw rows. Simulated capture jitter.
David Slate, UCI Letter Recognition CC BY 4.0; source pin transfer.py.
NumPy 2.3.5/sklearn 1.8.0. Run python -B evaluate.py ORIGINAL_ZIP
and python -B -m unittest -q.
