# STB-FM-0006: cross-view model consensus
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit three distinct ExtraTrees models on identical original training IDs:
one full reconstructed descriptor model and two models fitted separately
on the A and B masked descriptor columns. On accepted guard proposals,
publish held coverage and classification errors at fixed support levels
1/2/3 (merged model by itself, merged plus one specialist, all three).
No calibration or test selection. Original UCI Letter: 12,925 train, 2,146
development reserved, 3,597 held; model config constant. Specialist
predictions use their own original view, not the other half of the pair.
Correctness scored against the intended left row. Class agreement and
correspondence validity are separate measures; classifiers share training
data and their errors can correlate.

Dense jitter magnitude 2: guard 791 correct/39 wrong from 830; unanimous
702 correct/8 wrong from 710. Mild magnitude 5 guard: 335 correct/21 wrong
from 356; unanimous 298 correct/6 wrong from 304. The zero-jitter complete
control goes from 3,438 correct/159 wrong to 3,079/36 at unanimity.
No production behavior, defaults or weights promoted.

UCI Letter Recognition David Slate CC BY 4.0; exact original ZIP pin
in transfer.py. Use Python with NumPy 2.3.5 and sklearn 1.8.0. Run
python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
