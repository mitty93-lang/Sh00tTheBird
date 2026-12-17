# Prefix-only re-admission under nested uppercase descriptor loss
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

When more descriptors disappear in the same tracked case, a frozen classifier can admit a label after previously withholding. Compare two fixed safeguards: irrevocably latch after the first admitted-to-held transition, or permit a label only after two consecutive equal admitted baseline outputs following the first loss. Each uses only the current prefix and neither changes the underlying score or its independently fitted cutoff. The safeguards are analytical alternatives, not deployed behavior.

At eight missing features, baseline produced 2,208 correct and 102 wrong; latch 1,404 and 75; confirmation 1,668 and 76. Confirmation regained 264 correct labels over latch for one additional wrong label but did not recover baseline coverage. The fixed cohort and eight paths reuse the same 3,597 held rows. Neither safeguard was selected on held outcomes; no policy/default or weights changed.

Original data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Source, aggregates and synthetic tests only. Reproduce with python reopen_replay.py PARENT_DIRECTORY UCI_ZIP using the pins in RESULT.json. Run python -m unittest -v.
