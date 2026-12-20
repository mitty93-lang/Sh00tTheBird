# STB-FM-0006: distinct-identity calibration validation
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION). Applicable binaries retain exact license and launch attribution; no binary, weights, corpus or dependencies are distributed. Dataset terms separate: David Slate UCI Letter Recognition CC BY 4.0 https://archive.ics.uci.edu/dataset/59/letter.

Fit a rescue threshold on even development identities and check disjoint odd development identities, treating any accepted wrong perturbation as one failed identity. Feature normalization is label-free and shared across development. Threshold .07642124883504194 passes fit, but validation reaches 26/29, below 90%. Gate stays off across all frozen held cells. Defaults, weights and prior evidence remain unchanged.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
