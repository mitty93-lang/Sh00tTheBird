# STB-FM-0006: clock-skew-tolerant descriptor pairing
Adam Joseph Rivers, Synthicsoft Labs LLC.

Two complementary views of a glyph can lose different fields and rows. This
experiment compares fixed 16-row capture buckets with interval matching on
the eight shared descriptor values. The new rule emits a pair only when both
rows see each other as their single candidate within the fixed absolute skew
bound. It sees neither original row identity nor class labels when pairing.
Original indices are used to construct simulated capture times and score
pairing errors. The right stream is reversed before matching.

The same documented frozen split (12,925 fit, 2,146 development reserved,
3,597 chronological held) and a freshly fit 48-tree model are used on the
original pinned UCI Letter Recognition data. No configuration was estimated
from held labels. Fixed synthetic phases are 0, +8 and -8 row units, and
interval bounds are 0, 8 and 16 units. Data source: David Slate, UCI Letter
Recognition, CC BY 4.0; original archive SHA-256 is in the replay.

At +8, the dense-dropout 16-row grid paired 603 rows; the 8-unit interval
paired 1,213, matching the original-ID reference, with zero detected
mispairs in both. Correct classifications among these merged rows rose
from 575 to 1,162. Mild-dropout pairing rose from 1,226 to 2,471; complete
pairing rose from 1,787 to 3,597. The original-ID reference is for evaluation
only. Out-of-bound and ambiguous cases are independently exercised by the
test suite. These are controlled clock and row-loss effects on letter data,
not a claim about clock drift, arbitrary reorderings, or field hardware.
No underlying weights/defaults were released or promoted.

Run with Python, NumPy 2.3.5 and scikit-learn 1.8.0; put the exact original
https://archive.ics.uci.edu/static/public/59/letter+recognition.zip outside
the folder and pass it to `python -B evaluate.py ORIGINAL_ZIP`. Use
`python -B -m unittest -q` for the independent pairing checks.
