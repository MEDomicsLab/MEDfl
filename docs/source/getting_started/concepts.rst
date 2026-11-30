Core concepts
=============

This page explains how MEDfl is organized and how a federated experiment runs.
Read it once before the tutorials.

Federated learning in one paragraph
-----------------------------------

In federated learning, a **server** holds a global model and several **clients**
hold private data. In each **round**, the server sends the current global model
to the clients. Each client trains it locally for a few epochs (or boosting
rounds) and sends back only the updated parameters. The server **aggregates**
the updates (for example with ``FedAvg``) into a new global model. Patient
records never leave the clients.

.. image:: ../figures/Images/FL_gen.png
   :alt: Federated learning overview
   :align: center
   :width: 70%

Package layout
--------------

.. code-block:: text

   MEDfl/
   ├── rw/                  Real-world deployment
   │   ├── server.py        FederatedServer
   │   ├── client.py        FlowerClient, DPConfig (PyTorch)
   │   ├── strategy.py      Strategy: config push, logging, checkpointing
   │   ├── model.py         Configurable MLP (Net)
   │   ├── holdout.py       Federated holdout test and threshold optimization
   │   └── xgboost/         XGBoostStrategy, XGBoostFlowerClient, XGBoostConfig
   ├── LearningManager/     Simulation: models, strategies, server, pipelines, plots, HPO
   │   ├── dp.py            Budget-calibrated differential privacy (simulation)
   │   ├── shap/            SHAPConfig, local explainers, federated aggregation (both modes)
   │   └── xgboost/         Federated XGBoost (simulation)
   ├── NetManager/          Simulation: networks, nodes, datasets, FL setups, database
   └── scripts/             Database creation utilities

Simulation mode vs. real-world mode
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Simulation
     - Real-world
   * - Packages
     - ``MEDfl.NetManager``, ``MEDfl.LearningManager``
     - ``MEDfl.rw``
   * - Where clients run
     - Virtual clients on one machine (Flower + Ray)
     - One process per site, on separate machines
   * - Data
     - A master CSV split into nodes, stored in SQLite
     - Each client reads its own local CSV
   * - Who configures the experiment
     - Your script
     - The server, which pushes the configuration to clients
   * - Results
     - Stored in the database, plotted with ``AccuracyLossPlotter``
     - Logged by the server, checkpoints on disk, results on the server object
   * - Typical use
     - Benchmarks, method comparison
     - Multi-institution deployments

The server owns the configuration (real-world mode)
---------------------------------------------------

In real-world mode, the experiment is defined **once, on the server**, in a
:class:`~MEDfl.rw.strategy.Strategy` (or
:class:`~MEDfl.rw.xgboost.XGBoostStrategy`):

- the **schema**: ``features`` and ``target`` columns;
- the **splits**: validation/test fractions, globally or per client;
- the **training hyperparameters**: local epochs or boosting rounds, threshold,
  XGBoost parameters;
- the **post-training analyses**: SHAP and holdout configuration.

At every round, the server sends this configuration to the clients. A client
only needs the server address and the path to its CSV. All sites therefore use
the same features in the same order, and a site cannot silently train on a
different schema. A missing column raises an explicit error on that client.

Lifecycle of a real-world experiment
------------------------------------

#. **Start the server.** It waits until ``min_available_clients`` clients are
   connected.
#. **Start the clients.** Each one connects, reports its properties (hostname,
   number of samples, label distribution, CPU/GPU), and receives the
   configuration on its first ``fit``. It then builds its train/validation/test
   split and its model.
#. **Training rounds.** For ``num_rounds`` rounds: local training, aggregation,
   then evaluation on each client's test split. Per-client and aggregated
   metrics are logged.
#. **Checkpoints.** Every ``saveOnRounds`` rounds, and at the last round, the
   global model is written to ``savingPath``.
#. **Final round.** If enabled, each client computes **SHAP** summaries and
   runs the **holdout test** on the final global model. The server aggregates
   them into ``server.federated_shap_result`` and
   ``server.federated_holdout_result``.

Client identity
---------------

A client is identified by the **hostname** of its machine. If the environment
variable ``MEDFL_AGENT_ID`` is set, its value is used instead. This lets several
clients run on the same machine. The server uses this name to apply per-client
split settings and to label per-client results.

.. code-block:: bash

   export MEDFL_AGENT_ID=hospital-a
   python run_client.py

Data never leaves the site
--------------------------

The following table lists what each client sends to the server:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Phase
     - Sent by the client
   * - Training
     - Model parameters (or new XGBoost trees), sample count, aggregate metrics
       (loss, accuracy, AUC).
   * - Properties
     - Hostname, OS, number of samples and features, label counts, hardware.
   * - Federated SHAP
     - Per-feature sums, squared sums and sign counts of SHAP values.
   * - Holdout test
     - Confusion matrix, local metrics, and two probability histograms.
   * - Optimized threshold
     - Two probability histograms of the learning set.

Raw rows, individual predictions and individual SHAP values are never sent.
