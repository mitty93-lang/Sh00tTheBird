# STB-FM-0006: independent-view corroboration of abstentions

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Offline two-view OCR engineering checkpoint. Preserve incumbent accepted decisions. A previously skipped pair can reopen only if the routed candidate agrees with independently fitted view B, and both margin signals satisfy the shared development cutoff. Minimum 20 development source-condition observations and 90% observed precision; 795 eligible among 6,438 observations over 2,146 unique development rows. The 3,597 held identities and dropout sub-rosters remain frozen. Pair identities are assumed known for this benchmark.

The fitted gate adds 388 correct/57 wrong at -2 dose and 227/48 on clean input. These held rescue precisions do not meet 90%; thresholds were not adjusted after held evaluation. No weight, default or model release. Prior aggregate outputs preserved exactly. Dropped cohorts and dose cells overlap in identities.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0 with David Slate's UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. Original replay source and aggregates only.
