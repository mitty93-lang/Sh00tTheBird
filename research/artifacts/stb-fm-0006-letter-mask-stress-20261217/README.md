# Frozen confidence-margin gate across eight descriptor-loss masks
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

The split-calibrated rules from the previous cycle are reproduced exactly, then applied unchanged to eight prespecified four-feature masks built from two distinct balanced partitions. Each descriptor is removed twice. Calibration sees none of these eight masks or held labels. The same 3,597 previously evaluated UCI Letter rows are reused, so 28,776 row-mask exposures are not independent people or samples.

The mixed rule issued 3,001 correct and 22 incorrect labels versus 2,933 correct and 22 incorrect for the confidence rule. It issued more correct labels on every mask (4–12 additional), with no increase in the error count on any mask. The original held mask reproduced 175 correct/3 incorrect versus 168/3. This establishes replay behavior only, not new-population validation. No change to defaults or weights.

Data: David Slate, UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Source, aggregate statistics and synthetic tests only. Reproduce with the exact model/source pins in RESULT.json using Python with NumPy, PyTorch and scikit-learn: python stress_replay.py PARENT_DIRECTORY UCI_ZIP. Run python -m unittest -v for synthetic tests.
