"""Final invariants: feedback semantics, finite-support identities, and local state."""
import unittest
import numpy as np
from srja import Config, Observation, Feedback, SRJA, known_costs, estimate_losses


class SRJAChecks(unittest.TestCase):
    def moments(self, model):
        config=Config(); p=np.array([.1,.25,.65]); known=known_costs(1,0,config)
        values=[]; probabilities=[]
        for primitive in range(3):
            for idle,pi in [(False,.3),(True,.7)]:
                for success,py in [(False,.3),(True,.7)]:
                    busy=None if primitive==0 else not idle
                    ack=success if primitive==1 and idle else None
                    values.append(estimate_losses(p,np.array([model]),known,primitive,busy,ack,config)[1])
                    probabilities.append(p[primitive]*pi*py)
        mean=np.dot(probabilities,values)
        variance=np.dot(probabilities,(np.array(values)-mean)**2)
        return mean,variance,(known[1]+.7*(1-2*.7))/config.loss_scale

    def test_unbiased_with_deliberately_wrong_model(self):
        for model in [-1,.4,1]:
            mean,_,truth=self.moments(model)
            self.assertAlmostEqual(mean,truth,places=14)

    def test_exact_variance_identity(self):
        for model in [-1,-.4,.4,1]:
            _,var,_=self.moments(model); _,zero,_=self.moments(0)
            expected=.7/Config().loss_scale**2*(1/.25-1/.9)*((model+.4)**2-.4**2)
            self.assertAlmostEqual(var-zero,expected,places=13)

    def test_missing_ack_is_not_failure(self):
        p=np.array([.1,.25,.65]); known=known_costs(1,0,Config())
        for primitive,busy,ack in [(1,False,None),(1,True,False),(2,False,True),(0,None,False)]:
            with self.assertRaises(ValueError):
                estimate_losses(p,np.array([0.]),known,primitive,busy,ack,Config())
        loss=estimate_losses(p,np.array([0.]),known,1,True,None,Config())
        np.testing.assert_array_equal(loss,known/Config().loss_scale)

    def test_estimates_are_not_clipped(self):
        p=np.array([.1,.001,.899]); known=known_costs(1,0,Config())
        loss=estimate_losses(p,np.array([0.]),known,1,False,True,Config())
        self.assertLess(loss[1],-100)

    def test_backoff_preserves_sensing(self):
        c=SRJA(2); c.weights=np.array([.1,.2,.3,.15,.25]); p=c.distribution()
        for b in range(9):
            c.backoff_level=b; current=c.distribution()
            np.testing.assert_allclose(p[1:3]+p[3:],current[1:3]+current[3:],atol=1e-15)
            self.assertAlmostEqual(current.sum(),1.)
            self.assertTrue((current>=c.config.epsilon/5).all())

    def test_private_lease_freezes_search_without_fake_ack(self):
        c=SRJA(2,Config(epsilon=1e-8),seed=0)
        c.weights=np.array([.01,.96,.01,.01,.01])
        self.assertEqual(c.act(Observation(0,1,1)),(1,True))
        c.update(Feedback(0,1,False,True,True)); self.assertEqual(c.lease_channel,0)
        remembered=c.weights.copy()
        for slot in range(1,5):
            action,_=c.act(Observation(slot,1,1))
            c.update(Feedback(slot,action,True,False,None))
            np.testing.assert_array_equal(c.weights,remembered)
        self.assertIsNone(c.lease_channel); self.assertEqual(c.ack_observations,1)

    def test_clock_gap_ages_memory_and_clears_short_evidence(self):
        c=SRJA(2); c.successes[:]=[10,20]; c.last_clock=3999
        c.lease_channel=1; c.lease_failures=1; c.busy_runs[:]=3
        w=c.weights.copy(); c.begin_evaluation(42000,123)
        self.assertEqual(c.lease_channel,1); self.assertEqual(c.lease_failures,0)
        self.assertEqual(c.busy_runs.sum(),0)
        c.act(Observation(0,1,1))
        np.testing.assert_allclose(c.successes,np.array([10,20])*c.config.ack_decay**38001)
        np.testing.assert_array_equal(c.weights,w)

    def test_contract_rejects_privileged_and_misaligned_inputs(self):
        c=SRJA(2)
        with self.assertRaises((TypeError,AttributeError)): c.act({'slot':0,'occupancy':[0,0]})
        action,intent=c.act(Observation(0,1,0))
        with self.assertRaises(RuntimeError): c.act(Observation(1,1,0))
        with self.assertRaises(ValueError): c.update(Feedback(1,action,None,False,None))


if __name__=='__main__': unittest.main()
