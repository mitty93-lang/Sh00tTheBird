"""Seeded bounded one-hidden-layer classifier for benign letter glyphs."""
from sklearn.neural_network import MLPClassifier

def fit(x,y):
    return MLPClassifier(hidden_layer_sizes=(64,),activation='relu',solver='adam',
           max_iter=110,early_stopping=False,tol=0.001,n_iter_no_change=8,
           random_state=12321).fit(x,y)
