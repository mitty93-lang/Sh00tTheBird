import unittest
from fractions import Fraction
from unittest.mock import patch
import itertools
import numpy as np
from contested_pair_prior import PairPrior,beta_prob
class PairPriorTest(unittest.TestCase):
    def test_group_shrinkage_against_literal(self):
        for g in itertools.product(range(3),repeat=4):
            for y in itertools.product(range(2),repeat=4):
                want=[float(Fraction(sum(v for i,v in zip(g,y) if i==j)+6,g.count(j)+12)) for j in range(4)]
                np.testing.assert_array_equal(beta_prob(np.asarray(g),y,4,.5,12),want)
    def test_predictions_do_not_refit_counts(self):
        class Base:
            def fit(self,x,y):self.shape=x.shape;return self
            def predict_proba(self,x):return np.tile((.4,.6),(len(x),1))
        train=np.zeros((2,407));train[:,[4,30,56]]=1
        query=np.zeros((1,407));query[:,[5,31,57]]=1
        with patch('contested_pair_prior.LogisticRegression',return_value=Base()):
            m=PairPrior().fit(train,np.array([0,1]))
        self.assertEqual(m.model.shape,(2,4))
        np.testing.assert_allclose(m.predict_proba(query),[[.45,.55]])
