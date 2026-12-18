# Terminal reopening ambiguity certificate
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Given a set of possible classifier outcomes at each observed prefix stage, certify every terminal outcome of the existing causal reopening guard without enumerating full histories at runtime. A certificate can show one invariant admitted label, possible abstention, or several possible labels. Input stage sets describe independent possibilities; the certificate is conservative when real histories couple choices across stages. This analysis imports the previously published guard as an exact reference and uses invented sequences only. No model inference, held-label selection, data or weights are included.

Run python -m unittest -v for the independent full-path oracle; the public Python API is envelope.certificate.
