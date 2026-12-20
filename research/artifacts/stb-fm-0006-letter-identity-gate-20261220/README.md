# STB-FM-0006: identity-balanced rescue gate
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable binary redistribution retains entire license and exact launch attribution. No binaries, weights, dataset or third-party libraries included. David Slate UCI Letter Recognition is separately CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter.

For each development threshold, an eligible identity contributes only once; any wrong accepted perturbation makes that identity unsuccessful. At least 25 retained identities and 90% identity success are required. 251 eligible observations map to 156 unique development identities. Held full correct/wrong additions at -2,-1,0,+1,+2 were 127/24,115/27,98/25,132/19,123/17. All miss 90% observed precision; no weight/default/promotion. No identities appear in aggregate output. Earlier evidence unchanged.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
