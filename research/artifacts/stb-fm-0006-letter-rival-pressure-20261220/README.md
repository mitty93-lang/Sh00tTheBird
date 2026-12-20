# STB-FM-0006: two-rival confidence ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable binary redistributions require the full license and exact launch attribution. No binary, data, weight or dependencies redistributed; upstream grants remain separate. UCI Letter Recognition by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

The score compares each source winner to the mean probability of its two next-best letters, then ranks by the weakest developmental percentile. The shared development-only cutoff .02516309412861137 was selected over 251 eligible source-condition observations. Fixed full-held correct/wrong additions across -2/-1/0/+1/+2: 105/14,82/18,82/16,110/13,102/12. All five miss 90%; no promotion/default/weights. Earlier numeric evidence is unchanged. Held doses share identities.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
