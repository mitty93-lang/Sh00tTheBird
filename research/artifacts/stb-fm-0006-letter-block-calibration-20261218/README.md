# STB-FM-0006: label-free capture-block offset calibration
Adam Joseph Rivers, Synthicsoft Labs LLC.

When complementary descriptor streams carry shared capture-block tags but
their clocks differ, find the unique shift with the most reciprocal exact
descriptor-and-time matches, requiring at least three supports. Fixed grid
{-96,-24,-8,0,8,24,96}, unique best score only, no training or label selection.
Block tags are simulated shared metadata from 64-row capture segments, not
individual row identities. Raw row IDs only generate the fixture and score it.

On the same frozen original UCI Letter Recognition split (David Slate,
CC BY 4.0, 12,925 fit / 2,146 development / 3,597 held), dense dropout and
alternating ±24 yielded 63/63 correct inferred block shifts and 1,213 correct
pairs with 1,162 correct classifications. The fixed wide interval returned
1,212 pairs with one mispair. Alternating ±96 also yielded 63/63 correct
offsets and zero mispairs: fixed wide accepted 1,211 with one mispair.
Alternating ±17 outside the declared grid returned no offsets and no pairs;
fixed-wide obtained 1,213 correct pairs there. No physical clock claim,
weights, original records, defaults or model promotion.

Replay with Python, NumPy 2.3.5 and scikit-learn 1.8.0: use
`python -B evaluate.py ORIGINAL_ZIP` with the UCI source archive
https://archive.ics.uci.edu/static/public/59/letter+recognition.zip whose
exact pin is in transfer.py. Run `python -B -m unittest -q`.
