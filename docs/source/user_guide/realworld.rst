Real-world deployment
=====================

Real-world mode (:mod:`MEDfl.rw`) runs a federated experiment across
physically separate machines. It has one **server** (the orchestrator) and one
**client** per participating site. Every site keeps its data in a local CSV
file.

.. image:: ../figures/Images/rw_files.png
   :alt: Files of a real-world deployment
   :align: center
   :width: 30%

Components
----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Role
   * - :class:`~MEDfl.rw.server.FederatedServer`
     - Starts the Flower server, tracks connected clients, and collects the
       final SHAP and holdout results.
   * - :class:`~MEDfl.rw.strategy.Strategy`
     - Wraps any Flower aggregation strategy (``FedAvg``, ``FedAdam``,
       ``FedYogi``, ``FedProx``, ...). Pushes the configuration to clients, logs
       metrics and saves checkpoints.
   * - :class:`~MEDfl.rw.client.FlowerClient`
     - PyTorch client. Loads the CSV, applies the server schema and splits,
       trains the shared MLP and runs the final analyses.
   * - :class:`~MEDfl.rw.client.DPConfig`
     - Optional client-side differential privacy (Opacus).
   * - :class:`~MEDfl.rw.model.Net`
     - The configurable MLP used by the PyTorch client.
   * - :mod:`MEDfl.rw.xgboost`
     - The XGBoost equivalents. See :doc:`xgboost`.

Preparing client data
---------------------

Each client reads one CSV file. All clients must contain:

- the **feature columns** listed in the strategy (the CSV can contain more
  columns, which are ignored);
- the **target column**, binary ``0``/``1`` for classification with the
  PyTorch client;
- optionally an **ID column**, required only if you select test rows by ID
  (see :doc:`data_splits`).

.. code-block:: text

   id,age,bmi,glucose,blood_pressure,label
   1001,63,31.2,148,72,1
   1002,41,26.6,85,66,0
   ...

.. note::

   The real-world clients do **not** impute or scale the data. Clean and
   normalize your CSV files the same way on every site before training. With
   the PyTorch client, every feature must be numeric and non-missing.

Server
------

.. code-block:: python

   # run_server.py
   from MEDfl.rw.server import FederatedServer
   from MEDfl.rw.strategy import Strategy

   strategy = Strategy(
       name="FedAvg",
       fraction_fit=1.0,
       fraction_evaluate=1.0,
       min_fit_clients=3,
       min_evaluate_clients=3,
       min_available_clients=3,
       local_epochs=5,
       threshold=0.5,
       features="age,bmi,glucose,blood_pressure",
       target="label",
       val_fraction=0.10,
       test_fraction=0.20,
       savingPath="./checkpoints",
       saveOnRounds=5,
   )

   server = FederatedServer(
       host="0.0.0.0",      # listen on all interfaces
       port=8080,
       num_rounds=20,
       strategy=strategy,
   )

   if __name__ == "__main__":
       server.start()

``Strategy`` parameters
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - Parameter
     - Default
     - Description
   * - ``name``
     - ``"FedAvg"``
     - Name of any strategy class in ``flwr.server.strategy``.
   * - ``fraction_fit`` / ``fraction_evaluate``
     - ``1.0``
     - Fraction of connected clients sampled for training / evaluation.
   * - ``min_fit_clients`` / ``min_evaluate_clients``
     - ``2``
     - Minimum clients per training / evaluation round.
   * - ``min_available_clients``
     - ``2``
     - The server waits for this many clients before round 1.
   * - ``local_epochs``
     - ``1``
     - Local epochs per round, sent to every client.
   * - ``threshold``
     - ``0.5``
     - Decision threshold sent to clients.
   * - ``features``
     - ``""``
     - Comma-separated feature columns. Empty: all columns except the target.
   * - ``target``
     - ``""``
     - Target column. Empty: the last column of each CSV.
   * - ``val_fraction`` / ``test_fraction``
     - ``0.10`` / ``0.10``
     - Default validation and test fractions on each client.
   * - ``split_mode``
     - ``"global"``
     - ``"global"`` or ``"per_client"``. See :doc:`data_splits`.
   * - ``client_fractions``
     - ``None``
     - Per-client split overrides, keyed by client name.
   * - ``id_col``
     - ``"id"``
     - ID column used to match ``test_ids``.
   * - ``savingPath``
     - ``""``
     - Directory for checkpoints. Empty: no checkpoint is saved.
   * - ``saveOnRounds``
     - ``3``
     - Save the global model every *N* rounds (and always at the last round).
   * - ``shap_config``
     - ``None``
     - :class:`~MEDfl.LearningManager.shap.SHAPConfig`. See :doc:`shap`.
   * - ``holdout_config``
     - ``None``
     - :class:`~MEDfl.rw.holdout.HoldoutConfig`. See :doc:`holdout`.
   * - ``learning_rate`` / ``optimizer_name``
     - ``0.01`` / ``"SGD"``
     - Sent to the clients in the round configuration. The built-in PyTorch
       client currently trains with SGD at a learning rate of 0.01 regardless
       of these values.

``FederatedServer`` parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - Parameter
     - Default
     - Description
   * - ``host`` / ``port``
     - ``"0.0.0.0"`` / ``8080``
     - Address the server listens on.
   * - ``num_rounds``
     - ``3``
     - Number of federated rounds. It also sets the strategy's final round,
       the round on which SHAP and holdout run.
   * - ``strategy``
     - ``Strategy()``
     - A :class:`~MEDfl.rw.strategy.Strategy` or
       :class:`~MEDfl.rw.xgboost.XGBoostStrategy`.
   * - ``certificates``
     - ``None``
     - Optional TLS certificates ``(ca_cert, server_cert, server_key)`` as
       bytes, passed to Flower.
   * - ``shap_config``
     - ``None``
     - Enables final-round federated SHAP.
   * - ``holdout_config``
     - ``None``
     - Enables the final-round holdout test. When ``None``, the strategy's own
       ``holdout_config`` is used.

After ``start()`` returns, the server exposes:

- ``server.federated_shap_result``: aggregated global feature importance;
- ``server.local_shap_results``: per-client SHAP summaries;
- ``server.federated_holdout_result``: pooled holdout metrics and ROC curve;
- ``server.connected_clients``: Flower IDs of the clients that connected.

Client
------

.. code-block:: python

   # run_client.py
   from MEDfl.rw.client import FlowerClient

   client = FlowerClient(
       server_address="SERVER_IP:8080",
       data_path="data/site_data.csv",
       seed=42,
   )

   if __name__ == "__main__":
       client.start()

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - Parameter
     - Default
     - Description
   * - ``server_address``
     - required
     - ``"host:port"`` of the server, as reachable from this client.
   * - ``data_path``
     - ``"data/data.csv"``
     - Local CSV file.
   * - ``dp_config``
     - ``None``
     - :class:`~MEDfl.rw.client.DPConfig` to enable differential privacy. See
       :doc:`differential_privacy`.
   * - ``holdout_path``
     - ``None``
     - Local holdout CSV, never used for training. See :doc:`holdout`.
   * - ``val_frac`` / ``test_frac``
     - ``None``
     - Client-side overrides of the server's split fractions.
   * - ``id_col`` / ``test_ids``
     - ``None``
     - Client-side ID-based test selection. See :doc:`data_splits`.
   * - ``seed``
     - ``42``
     - Random seed of the train/validation/test split.

Running the experiment
----------------------

#. Start the server: ``python run_server.py``.
#. Start a client on each site: ``python run_client.py``.
#. Training starts as soon as ``min_available_clients`` clients are connected.

During training, the server logs:

- each client's training metrics (hostname, loss, accuracy, AUC, effective
  features and split fractions);
- the aggregated training metrics, weighted by number of samples;
- each client's evaluation metrics on its test split, and their aggregate.

Checkpoints
-----------

If ``savingPath`` is set, the global parameters are written every
``saveOnRounds`` rounds and at the last round:

.. code-block:: text

   checkpoints/
   ├── round_5_model.npz
   ├── round_10_model.npz
   └── round_20_final_model.npz

Load a PyTorch checkpoint into the MLP:

.. code-block:: python

   import numpy as np
   import torch
   from MEDfl.rw.model import Net

   arrays = np.load("checkpoints/round_20_final_model.npz")
   model = Net(input_dim=4)
   state = dict(zip(model.state_dict().keys(),
                    (torch.tensor(arrays[k]) for k in arrays.files)))
   model.load_state_dict(state)
   model.eval()

Securing the connection
-----------------------

- Use a private overlay network such as Tailscale between the server and
  clients (see :doc:`networking`).
- Or pass TLS certificates to ``FederatedServer(certificates=...)``.
- Never expose the server port directly on the public Internet without one of
  the two.
