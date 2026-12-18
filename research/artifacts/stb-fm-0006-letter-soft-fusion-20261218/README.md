# STB-FM-0006: coverage-matched soft vote fusion
Adam Joseph Rivers, Synthicsoft Labs LLC.

Sum aligned leaf-class vote vectors from merged and two masked ExtraTrees
models, keeping the selected class with maximum pooled vote count.
Set confidence cutoff from clean development only, matching development
unanimous coverage as closely as the discrete confidence grid permits
and keeping boundary ties. Development unanimity accepted 1,884 of
2,146 and the 59/144 pooled cutoff accepted 1,886.

On identical guarded held proposals, complete zero-jitter unanimity
3,079 correct / 36 wrong versus pooled 3,087 / 30. Dense jitter2
unanimity 702 / 8 versus pooled 712 / 10; mild jitter5 unanimity 298 / 6
versus pooled 299 / 4. This conditional gain-and-regression profile
does not qualify a default change. No held threshold selection, raw
records, weights or unsupported launch. The model inputs are UCI
Letter Recognition David Slate CC BY 4.0; original ZIP SHA in transfer.py.
Frozen 12,925 train/2,146 dev/3,597 held IDs. Run with Python,
NumPy 2.3.5, sklearn 1.8.0: python -B evaluate.py ORIGINAL_ZIP and
python -B -m unittest -q.
