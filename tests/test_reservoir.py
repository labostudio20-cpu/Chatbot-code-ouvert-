from __future__ import annotations
import unittest

from brainhub.reservoir import (
    ReservoirConfig, SparseEchoStateNetwork, ReservoirIntentClassifier,
    build_seeded_reservoir_router, estimate_reservoir_resources,
)

class ReservoirComputingTests(unittest.TestCase):
    def test_sparse_reservoir_has_real_recurrent_edges(self):
        model=SparseEchoStateNetwork(ReservoirConfig(neurons=128,fanout=4,input_dim=32))
        self.assertEqual(model.sources.shape,(128,4))
        self.assertEqual(model.recurrent_weights.shape,(128,4))
        self.assertEqual(model.targets.size,512)
        self.assertEqual(model.state.shape,(128,))
        state=model.encode("bonjour monde")
        self.assertEqual(state.shape,(128,))
        self.assertTrue((state!=0).any())

    def test_fixed_reservoir_trains_only_readout(self):
        clf=ReservoirIntentClassifier(("fr","en"),ReservoirConfig(neurons=64,fanout=4,input_dim=32))
        before=clf.reservoir.recurrent_weights.copy()
        clf.train_one("bonjour", "fr")
        self.assertEqual(clf.examples_seen,1)
        self.assertEqual(clf.parameter_count,64*2+2)
        self.assertTrue((before==clf.reservoir.recurrent_weights).all())

    def test_seeded_router_uses_thirteen_existing_agent_ids(self):
        router=build_seeded_reservoir_router()
        self.assertEqual(len(router.labels),13)
        self.assertIn(router.predict("dessine une voiture")[0],router.labels)
        self.assertGreater(router.examples_seen,0)

    def test_billion_neuron_size_is_only_estimated(self):
        estimate=estimate_reservoir_resources(1_000_000_000,fanout=8,input_dim=96,classes=13)
        self.assertFalse(estimate["allocation_performed"])
        self.assertEqual(estimate["recurrent_synapses"],8_000_000_000)
        self.assertGreater(estimate["total_gib"],100)

    def test_actual_allocation_cap_prevents_oom(self):
        with self.assertRaises(ValueError):
            SparseEchoStateNetwork(ReservoirConfig(neurons=1_000_000_000))

if __name__=="__main__":
    unittest.main()
