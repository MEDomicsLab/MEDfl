Changelog
=========

2.0 (development)
-----------------

Explainability and evaluation (August to November 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Federated holdout testing** (:mod:`MEDfl.rw.holdout`). The final global
  model is tested on every client's private holdout CSV. The server pools
  confusion matrices for exact metrics, and score histograms for a pooled ROC
  curve and AUC. See :doc:`user_guide/holdout`.
- **Federated threshold optimization**. Youden's J or a target sensitivity,
  chosen on the pooled learning sets (train + validation + test) and validated
  on the holdout.
- **Federated SHAP** (:mod:`MEDfl.LearningManager.shap`) for neural networks
  (gradient and deep explainers) and XGBoost (tree explainer), in both modes.
  See :doc:`user_guide/shap`.
- **Federated XGBoost** (``FedXgbBagging``) for binary, multiclass and
  regression tasks, in real-world (:mod:`MEDfl.rw.xgboost`) and simulation
  (:mod:`MEDfl.LearningManager.xgboost`) mode. Client trees are weighted by
  their sample share, so the global model adds the average correction. See
  :doc:`user_guide/xgboost`.
- **Budget-calibrated differential privacy in simulation**
  (:class:`MEDfl.LearningManager.dp.DPConfig`). The noise is calibrated
  once from a total ``(epsilon, delta)`` for the whole training, and
  ``server.dp_report`` reports it. ``FlowerServer`` accepts ``local_epochs``.
- **Client naming with** ``MEDFL_AGENT_ID`` so that several clients can run on
  one machine.

Real-world mode (2025)
~~~~~~~~~~~~~~~~~~~~~~

- New :mod:`MEDfl.rw` package: ``FederatedServer``, ``Strategy``,
  ``FlowerClient``, configurable ``Net``.
- Server-enforced schema (``features``, ``target``) pushed to clients.
- Global and per-client splits, and ID-based test sets.
- Optional client-side DP, client properties reporting, and checkpoints every
  *N* rounds.
- First Read the Docs documentation.

0.2.0 (July 2024)
-----------------

- Switched the simulation database to **SQLite** (no server setup).
- Benchmarks and node configuration utilities.

0.1.0 (2023)
------------

- First release: NetManager and LearningManager simulation framework on top
  of Flower and Opacus.
