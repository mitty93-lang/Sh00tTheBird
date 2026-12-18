# STB-FM-0006: four-mode letter prototypes
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit four fixed-seed K-means prototypes per letter from the same 12,925
training identifiers. Near-prototype distance scores use fixed scaling;
confidence coverage uses only the same 2,146 development IDs, then replay
unchanged 3,597 held IDs. Dense jitter2 531 correct/189 wrong versus
previous median prototype 414/315 and weighted baseline 720/6. Complete
clean 2310/797 versus previous median 1771/1372 and weighted 3132/20.
No defaults or fitted weights published. Synthetic timing conditions.
Source: David Slate, UCI Letter Recognition CC BY 4.0; pin transfer.py.
Run python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
