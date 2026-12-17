# Frozen letter consensus across nested descriptor loss
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

The exact pre-existing confidence-margin rule is evaluated, without tuning, at 0, 2, 4, 6 and 8 missing descriptors along eight nested feature-removal paths. Each path keeps the exact previous four-descriptor mask at its midpoint. The missingness count is an ordinal stress level, not a new population.

Pooled correct/wrong admissions by level: 13,672/16; 8,886/16; 3,001/22; 2,341/44; 2,208/102. Across path steps, 13,385 admissions became withheld, 1,121 previously issued labels reappeared after at least one held level, and zero pairs of consecutive issued labels changed label. Thus admission is not monotone as descriptors are lost. The same 3,597 held rows repeat across paths, including identical clean views. No threshold, defaults or weights changed.

David Slate, UCI Letter Recognition (CC BY 4.0): https://archive.ics.uci.edu/dataset/59/letter. Source, aggregates and synthetic tests only. Exact replay: python ladder_replay.py PARENT_DIRECTORY UCI_ZIP; model and source pins in RESULT.json. Synthetic checks: python -m unittest -v.
