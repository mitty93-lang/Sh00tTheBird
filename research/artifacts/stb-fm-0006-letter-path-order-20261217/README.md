# Prefix-reopening depends on the order of missing letter features
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Two fixed nested descriptor-loss paths share the same clean, midpoint and terminal feature sets. Only the order of losses at intermediate points changes; the score, calibration and causal reopening policy all remain frozen. Across eight paths and 3,597 reused held rows, the original terminal path returned 1,668 correct and 76 wrong; the reordered path returned 1,750 correct and 77 wrong. Admissions exclusive to each path numbered 281 and 364 respectively. Accepting only matching outputs from both paths yielded 1,389 correct and 74 wrong. This shows path dependence at an identical terminal input set, not new-population qualification or a recommendation to run hypothetical alternate paths in production.

David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. No weights or data rows. Exact replay: python order_replay.py PARENT_DIRECTORY UCI_ZIP with the source pins in RESULT.json; synthetic checks: python -m unittest -v.
