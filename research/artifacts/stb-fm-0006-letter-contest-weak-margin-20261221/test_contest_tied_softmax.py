import unittest
import numpy as np
from contest_tied_softmax import likelihood,basis,TiedSoftmax,logits
from contest_joint_roles import reverse

class TiedTests(unittest.TestCase):
    def test_exact_logit_equivariance_and_categorical_cancellation(self):
        x=np.random.default_rng(1).normal(size=(9,814))
        q,d=basis(x);rq,rd=basis(reverse(x))
        np.testing.assert_array_equal(q,rq)
        np.testing.assert_array_equal(d,-rd)
        w=np.random.default_rng(2).normal(size=q.shape[1]+d.shape[1])
        np.testing.assert_array_equal(logits(q,d,w),logits(rq,rd,w)[:,[0,2,1]])
        x[:,-1]+=1
        np.testing.assert_array_equal(d,basis(x)[1])

    def test_analytic_gradient_against_independent_centered_difference(self):
        r=np.random.default_rng(3); q=r.normal(size=(11,5));d=r.normal(size=(11,4))
        y=np.arange(11)%3; mass=r.uniform(.1,1,size=11);w=r.normal(size=9)
        _,grad=likelihood(w,q,d,y,mass)
        ref=[(likelihood(w+e,q,d,y,mass)[0]-likelihood(w-e,q,d,y,mass)[0])/2e-5 for e in np.eye(9)*1e-5]
        np.testing.assert_allclose(grad,ref,rtol=1e-8,atol=1e-8)

    def test_shrinkage_only_on_letter_roles_and_commutes_with_reverse(self):
        from contest_tied_softmax import role_shrinkage
        x=np.arange(1.,815)[None,:]
        expected=x.copy()
        for k in range(814):
            if 4<=k%407<56:expected[0,k]/=2
        np.testing.assert_array_equal(expected,role_shrinkage(x))
        np.testing.assert_array_equal(reverse(expected),role_shrinkage(reverse(x)))

    def test_pair_only_shrinkage_preserves_preference_and_roles(self):
        from contest_tied_softmax import pair_shrinkage
        x=np.arange(1.,815)[None,:]
        expected=x.copy()
        for k in range(814):
            if k%407>=56:expected[0,k]/=2
        np.testing.assert_array_equal(expected,pair_shrinkage(x))
        np.testing.assert_array_equal(reverse(expected),pair_shrinkage(reverse(x)))
        np.testing.assert_array_equal(basis(x)[1],basis(expected)[1])

    def test_brier_gradient_and_probability_regret(self):
        from contest_tied_softmax import brier_objective
        r=np.random.default_rng(225)
        q=r.normal(size=(13,4));d=r.normal(size=(13,3)); w=r.normal(size=7)
        y=np.arange(13)%3; mass=r.uniform(.1,1,size=13)
        _,grad=brier_objective(w,q,d,y,mass)
        ref=[(brier_objective(w+e,q,d,y,mass)[0]-brier_objective(w-e,q,d,y,mass)[0])/2e-5 for e in np.eye(7)*1e-5]
        np.testing.assert_allclose(grad,ref,rtol=1e-8,atol=1e-8)
        known,_=brier_objective(np.zeros(7),q,d,y,mass)
        self.assertAlmostEqual(known,2/3*mass.sum())

    def test_spherical_gradient_and_uniform_probability(self):
        from contest_tied_softmax import spherical_objective
        r=np.random.default_rng(226)
        q=r.normal(size=(13,4));d=r.normal(size=(13,3));w=r.normal(size=7)
        y=np.arange(13)%3;mass=r.uniform(.1,1,size=13)
        _,grad=spherical_objective(w,q,d,y,mass)
        ref=[(spherical_objective(w+e,q,d,y,mass)[0]-spherical_objective(w-e,q,d,y,mass)[0])/2e-5 for e in np.eye(7)*1e-5]
        np.testing.assert_allclose(grad,ref,rtol=1e-8,atol=1e-8)
        known,_=spherical_objective(np.zeros(7),q,d,y,mass)
        self.assertAlmostEqual(known,(1-1/np.sqrt(3))*mass.sum())

    def test_smoothing_preserves_neither_and_contender_permutation(self):
        from contest_tied_softmax import contender_targets,smoothed_objective
        np.testing.assert_array_equal(contender_targets(np.array([0,1,2])),[[1,0,0],[0,.95,.05],[0,.05,.95]])
        r=np.random.default_rng(227)
        q=r.normal(size=(13,4));d=r.normal(size=(13,3));w=r.normal(size=7)
        y=np.arange(13)%3;mass=r.uniform(.1,1,size=13)
        _,grad=smoothed_objective(w,q,d,y,mass)
        ref=[(smoothed_objective(w+e,q,d,y,mass)[0]-smoothed_objective(w-e,q,d,y,mass)[0])/2e-5 for e in np.eye(7)*1e-5]
        np.testing.assert_allclose(grad,ref,rtol=1e-8,atol=1e-8)

    def test_preference_ridge_leaves_coverage_unchanged_and_reversal_exact(self):
        x=np.random.default_rng(228).normal(size=(5,814))
        base_q,base_d=basis(x)
        m=TiedSoftmax(preference_ridge=True)
        q,d=m.features(x)
        np.testing.assert_array_equal(q,base_q)
        np.testing.assert_array_equal(d,.5*base_d)
        np.testing.assert_array_equal(m.features(reverse(x))[1],-d)

    def test_coverage_ridge_preserves_preference_and_intercept(self):
        x=np.random.default_rng(229).normal(size=(5,814))
        base_q,base_d=basis(x)
        m=TiedSoftmax(coverage_ridge=True)
        q,d=m.features(x)
        np.testing.assert_array_equal(q[:,0],np.ones(len(q)))
        np.testing.assert_array_equal(q[:,1:],.5*base_q[:,1:])
        np.testing.assert_array_equal(d,base_d)
        np.testing.assert_array_equal(m.features(reverse(x))[0],q)

    def test_symmetric_head_disagreement_modulates_only_signed_preference(self):
        x=np.random.default_rng(230).uniform(size=(7,814))
        q,d=basis(x)
        m=TiedSoftmax(disagreement_interaction=True)
        mq,md=m.features(x)
        np.testing.assert_array_equal(mq,q)
        np.testing.assert_array_equal(md[:,:-3],d)
        for j in range(len(x)):
            for k in range(3):
                self.assertAlmostEqual(md[j,-3+k],(x[j,k]-x[j,407+k])*(x[j,3]+x[j,410]))
        np.testing.assert_array_equal(m.features(reverse(x))[1],-md)
        x[:,[3,410]]=0
        np.testing.assert_array_equal(m.features(x)[1][:,-3:],0)

    def test_signed_margin_products_enter_only_invariant_coverage_block(self):
        x=np.random.default_rng(231).normal(size=(7,814))
        a=TiedSoftmax(disagreement_interaction=True)
        b=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True)
        q,d=b.features(x)
        old_q,old_d=a.features(x)
        np.testing.assert_array_equal(q[:,:-3],old_q)
        np.testing.assert_array_equal(d,old_d)
        delta=(x[:,:3]-x[:,407:410])/2
        expected=np.array([[v[0]*v[1],v[0]*v[2],v[1]*v[2]] for v in delta])
        np.testing.assert_array_equal(q[:,-3:],expected)
        rq,rd=b.features(reverse(x))
        np.testing.assert_array_equal(q,rq)
        np.testing.assert_array_equal(d,-rd)

    def test_maximum_disagreement_preserves_role_symmetry_and_equal_case(self):
        x=np.random.default_rng(232).uniform(size=(8,814))
        a=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True)
        b=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True,max_disagreement=True)
        q,d=b.features(x)
        aq,ad=a.features(x)
        np.testing.assert_array_equal(q,aq)
        np.testing.assert_array_equal(d[:,:-3],ad[:,:-3])
        expected=np.array([[2*(r[j]-r[407+j])*max(r[3],r[410]) for j in range(3)] for r in x])
        np.testing.assert_array_equal(d[:,-3:],expected)
        np.testing.assert_array_equal(b.features(reverse(x))[1],-d)
        x[:,410]=x[:,3]
        np.testing.assert_array_equal(a.features(x)[1],b.features(x)[1])

    def test_spread_features_vanish_for_equal_disagreements(self):
        x=np.random.default_rng(233).uniform(size=(8,814))
        a=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True)
        b=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True,spread_interaction=True)
        q,d=b.features(x)
        aq,ad=a.features(x)
        np.testing.assert_array_equal(q,aq)
        np.testing.assert_array_equal(d[:,:-3],ad)
        expected=np.array([[(r[j]-r[407+j])*abs(r[3]-r[410]) for j in range(3)] for r in x])
        np.testing.assert_array_equal(d[:,-3:],expected)
        np.testing.assert_array_equal(b.features(reverse(x))[1],-d)
        x[:,410]=x[:,3]
        np.testing.assert_array_equal(b.features(x)[1][:,-3:],0)

    def test_disagreement_spread_into_coverage_not_preference(self):
        x=np.random.default_rng(234).uniform(size=(8,814))
        a=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True)
        b=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True,coverage_spread=True)
        q,d=b.features(x)
        aq,ad=a.features(x)
        np.testing.assert_array_equal(q[:,:-1],aq)
        np.testing.assert_array_equal(d,ad)
        np.testing.assert_array_equal(q[:,-1],[abs(r[3]-r[410]) for r in x])
        np.testing.assert_array_equal(b.features(reverse(x))[0],q)
        x[:,410]=x[:,3]
        np.testing.assert_array_equal(b.features(x)[0][:,-1],0)

    def test_weakest_corroborator_only_enters_shared_coverage(self):
        x=np.random.default_rng(235).uniform(size=(8,814))
        a=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True,coverage_spread=True)
        b=TiedSoftmax(disagreement_interaction=True,coverage_interaction=True,coverage_spread=True,coverage_weak_margin=True)
        q,d=b.features(x)
        aq,ad=a.features(x)
        np.testing.assert_array_equal(q[:,:-2],aq[:,:-1])
        np.testing.assert_array_equal(q[:,-1],aq[:,-1])
        np.testing.assert_array_equal(d,ad)
        np.testing.assert_array_equal(q[:,-2],[min(abs(r[1]-r[408]),abs(r[2]-r[409]))/2 for r in x])
        np.testing.assert_array_equal(b.features(reverse(x))[0],q)
        x[:,408]=x[:,1]
        np.testing.assert_array_equal(b.features(x)[0][:,-2],0)
