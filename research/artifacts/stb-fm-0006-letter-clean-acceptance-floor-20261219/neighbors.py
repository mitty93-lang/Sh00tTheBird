"""Fixed seven-neighbor distance comparator, benign numerical descriptors."""
from sklearn.neighbors import KNeighborsClassifier
def fit(x,y):
    return KNeighborsClassifier(n_neighbors=7,algorithm='kd_tree',weights='distance',
                                metric='euclidean',n_jobs=1).fit(x,y)
