# Paired letter descriptor identity stress
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Exact overlap is not proof that two partial records came from the same source row. On the 3,597 pinned UCI held rows, this offline test compares preference for the left view, strict overlap consistency, and strict overlap plus exact fixture row identity. Mispaired inputs are created by a fixed neighboring-row rotation and a cyclic rotation within groups sharing every overlapping descriptor. Grouping uses only observed features, never the label.

The correctly paired control reproduced 3,438 correct and 159 wrong. The neighboring rotation mispaired all 3,597; strict overlap held them all. In the equal-overlap rotation, strict overlap admitted all 173 mispaired rows, producing 183 total errors compared with 159 on the intact control. The identity gate withheld all 173; it assumes row IDs came from the same trusted fixture, not that arbitrary matching IDs are authenticated. No production, defaults, weights or model release.

Original data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Reproduce python stress_pair.py UCI_ZIP with dependencies and exact pin in RESULT.json. Python unittest verifies collision and identity routing. No data or weights included.
