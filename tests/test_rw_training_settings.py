"""The optimizer, learning rate and class weight chosen on the server are used by the real-world clients."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from MEDfl.rw.client import FlowerClient
from MEDfl.rw.strategy import Strategy


class TrainingSettingsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        data = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
        data["y"] = (data["a"] > 0.5).astype(int)
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "data.csv")
        data.to_csv(self.path, index=False)

    def tearDown(self):
        self.folder.cleanup()

    def client(self, **settings):
        client = FlowerClient("127.0.0.1:1", data_path=self.path)
        client._lazy_init_from_server_config({"features": "a,b,c", "target": "y", "val_fraction": 0.1, "test_fraction": 0.2, **settings})
        return client

    def test_chosen_settings(self):
        client = self.client(optimizer="Adam", learning_rate=0.002, pos_weight=3.0)
        self.assertIsInstance(client.optimizer, torch.optim.Adam)
        self.assertEqual(client.optimizer.param_groups[0]["lr"], 0.002)
        logits, target = torch.tensor([0.3, -0.2]), torch.tensor([1.0, 0.0])
        expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=torch.tensor([3.0, 1.0]))
        self.assertAlmostEqual(client.criterion(logits, target).item(), expected.item(), places=6)

    def test_defaults_of_an_older_server(self):
        client = self.client()
        self.assertIsInstance(client.optimizer, torch.optim.SGD)
        self.assertEqual(client.optimizer.param_groups[0]["lr"], 0.01)
        self.assertEqual(client.criterion.pos_weight.item(), 1.0)

    def test_unknown_optimizer(self):
        with self.assertRaises(ValueError):
            self.client(optimizer="unknown")

    def test_strategy_sends_the_settings(self):
        strategy = Strategy(features="a,b,c", target="y", optimizer_name="RMSprop", learning_rate=0.003, pos_weight=2)
        strategy.create_strategy()
        for config_fn in (strategy.strategy_object.on_fit_config_fn, strategy.strategy_object.on_evaluate_config_fn):
            config = config_fn(1)
            self.assertEqual((config["optimizer"], config["learning_rate"], config["pos_weight"]), ("RMSprop", 0.003, 2.0))

    def test_invalid_weight(self):
        for weight in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                Strategy(pos_weight=weight)


if __name__ == "__main__":
    unittest.main()
