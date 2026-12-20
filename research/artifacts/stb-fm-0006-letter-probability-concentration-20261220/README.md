# STB-FM-0006: source probability concentration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) governs original source. Applicable binary distributions display exact author credit at launch and retain the full license. No binary, weights, dependencies or original dataset included. David Slate UCI Letter Recognition CC BY 4.0 https://archive.ics.uci.edu/dataset/59/letter. Third-party grants remain separate.

Instead of top-two margins, measure squared probability concentration over all letters, with uniform set to zero and certain set to one. Rank candidate rescues by weakest development-normalized concentration, preserving existing label constraints. Dev-only threshold .03821062441752097. Full fixed held additions correct/wrong -2/-1/0/+1/+2:75/12,68/15,65/11,80/10,65/8. All miss 90%. No model promotion, defaults or weights. Held stress conditions repeat identities and earlier evidence is unchanged.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
