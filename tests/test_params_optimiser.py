"""The grid search classifier trains on logits (one sigmoid only) and thresholds probabilities."""
import unittest

import numpy as np
import torch
from sklearn.metrics import recall_score, roc_auc_score

from MEDfl.LearningManager.params_optimiser import CustomPyTorchClassifier, GRID_SEARCH_SCORERS, ParamsOptimiser


class GridSearchClassifierTest(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(0).normal(size=(200, 3)).astype("float32")
        self.y = (self.X[:, 0] > 0).astype("float32")

    def test_training_is_plain_logistic_training(self):
        torch.manual_seed(0)
        classifier = CustomPyTorchClassifier(hidden_dim=4, lr=0.01, pos_weight=2, max_epochs=1, batch_size=200).fit(self.X, self.y)

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        y = torch.from_numpy(self.y)
        probabilities = torch.sigmoid(model(torch.from_numpy(self.X)).view(-1))
        (-(2 * y * probabilities.log() + (1 - y) * (1 - probabilities).log()).mean()).backward()
        optimizer.step()
        for trained, expected in zip(classifier.model.parameters(), model.parameters()):
            self.assertTrue(torch.allclose(trained, expected, atol=1e-5))

    def test_predictions_threshold_the_probability(self):
        classifier = CustomPyTorchClassifier(th=0.7, max_epochs=20, lr=0.01).fit(self.X, self.y)
        with torch.no_grad():
            probabilities = torch.sigmoid(classifier.model(torch.from_numpy(self.X)).view(-1)).numpy()
        np.testing.assert_array_equal(classifier.predict(self.X), (probabilities > 0.7).astype("float32"))

    def test_auc_metric_scores_the_probabilities(self):
        classifier = CustomPyTorchClassifier(max_epochs=1).fit(self.X, self.y)
        with torch.no_grad():
            logits = classifier.model(torch.from_numpy(self.X)).view(-1).numpy()
        for metric in ("auc", "roc_auc"):
            self.assertAlmostEqual(GRID_SEARCH_SCORERS[metric](classifier, self.X, self.y), roc_auc_score(self.y, logits), places=4)
        self.assertAlmostEqual(GRID_SEARCH_SCORERS["recall"](classifier, self.X, self.y), recall_score(self.y, classifier.predict(self.X)))

    def test_grid_search_metric(self):
        optimiser = ParamsOptimiser(self.X, self.y, self.X, self.y)
        grid = {"max_epochs": [20], "lr": [0.01], "th": [1.0]}  # no positive prediction: recall is 0, not the AUC
        self.assertGreater(optimiser.perform_grid_search(grid, "AUC", verbose=0).best_score_, 0.8)
        self.assertEqual(optimiser.perform_grid_search(grid, "recall", verbose=0).best_score_, 0)
        with self.assertRaises(ValueError):
            optimiser.perform_grid_search(grid, "unknown")


if __name__ == "__main__":
    unittest.main()
