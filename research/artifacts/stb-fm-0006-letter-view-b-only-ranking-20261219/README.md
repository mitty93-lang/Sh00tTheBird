# STB-FM-0006: view-B-only rescue ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers applicable first-party source. Applicable redistributed executables must display the required launch attribution and retain the full license. No binaries, weights or source data included. Dependency grants remain separate. UCI Letter Recognition by David Slate (CC BY 4.0): https://archive.ics.uci.edu/dataset/59/letter.

This engineering study preserves triple agreement eligibility but ranks using clean view-B confidence only rather than the minimum of multiple margins. Development-only per-dose gating derives a common cutoff 0.0416666667 on 251 eligible source-condition observations, with support ≥20 and observed precision ≥90% independently in each development condition. Frozen full held correct/wrong at -2/-1/0/+1/+2: 123/20, 106/24, 93/20, 123/15, 122/16. More predictions than prior three-head ranking, but all five miss 90%. No promotion/default changes. Same held identities recur across stress doses.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
