Federated XGBoost
=================

Gradient-boosted trees are often the strongest models on tabular clinical
data. MEDfl trains **XGBoost** models federatedly with a **bagging** scheme
(``FedXgbBagging``) in both real-world and simulation mode.

How it works
------------

At every round:

#. The server sends the current global booster to the clients. In the first
   round, the booster is empty.
#. Each client boosts ``local_num_boost_round`` **new trees** on its own
   training split, starting from the global model.
#. The server keeps only the new trees of each client. It **weights** them by
   the client's share of training samples (each tree's leaf values are scaled
   by that share) and appends them to the global booster.

Weighting means the global model adds the *average* of the clients'
corrections, not their sum. Without it, every client would apply the same
correction once more, and the model would overshoot as the number of clients
grows.

Only serialized trees are exchanged. No gradients, histograms or rows leave a
client.

Supported tasks
---------------

.. list-table::
   :header-rows: 1
   :widths: 20 30 25 25

   * - ``task``
     - Default objective / metric
     - Federated SHAP
     - Holdout test
   * - ``"binary"``
     - ``binary:logistic`` / ``auc``
     - yes
     - yes
   * - ``"regression"``
     - ``reg:squarederror`` / ``rmse``
     - yes (``model_output="raw"``)
     - no
   * - ``"multiclass"``
     - ``multi:softprob`` / ``mlogloss``
     - no
     - no

All tasks default to ``tree_method="hist"``, ``max_depth=6``, ``eta=0.1``,
``subsample=1.0`` and ``colsample_bytree=1.0``. Any key in ``xgb_params``
overrides these defaults. For ``"multiclass"``, set ``num_classes``.

Real-world mode
---------------

Server:

.. code-block:: python

   from MEDfl.rw.server import FederatedServer
   from MEDfl.rw.xgboost import XGBoostStrategy

   strategy = XGBoostStrategy(
       task="binary",
       xgb_params={"max_depth": 4, "eta": 0.05},
       local_num_boost_round=10,
       features="age,bmi,glucose,blood_pressure",
       target="label",
       val_fraction=0.10,
       test_fraction=0.20,
       min_fit_clients=3,
       min_evaluate_clients=3,
       min_available_clients=3,
       savingPath="./checkpoints",
       saveOnRounds=5,
   )

   FederatedServer(host="0.0.0.0", port=8080, num_rounds=20, strategy=strategy).start()

Client:

.. code-block:: python

   from MEDfl.rw.xgboost import XGBoostFlowerClient

   XGBoostFlowerClient(
       server_address="SERVER_IP:8080",
       data_path="data/site.csv",
       holdout_path="data/site_holdout.csv",   # optional
   ).start()

``XGBoostStrategy`` accepts the same schema, split, checkpoint, SHAP and
holdout arguments as the PyTorch :class:`~MEDfl.rw.strategy.Strategy` (see
:doc:`realworld` and :doc:`data_splits`). It adds the following arguments:

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - Parameter
     - Default
     - Description
   * - ``task``
     - ``"binary"``
     - ``"binary"``, ``"regression"`` or ``"multiclass"``.
   * - ``num_classes``
     - ``None``
     - Number of classes, required for ``"multiclass"``.
   * - ``xgb_params``
     - ``None``
     - Native XGBoost parameters, merged over the task defaults.
   * - ``local_num_boost_round``
     - ``10``
     - New trees built by each client per round.
   * - ``mode``
     - ``"bagging"``
     - Federation scheme. Only ``"bagging"`` is available.
   * - ``saveOnRounds``
     - ``1``
     - Checkpoint frequency. Models are saved as ``.ubj`` files.

``XGBoostFlowerClient`` takes ``server_address``, ``data_path``,
``holdout_path``, ``val_frac``, ``test_frac``, ``id_col``, ``test_ids`` and
``seed``, with the same meaning as for the PyTorch client.

.. note::

   XGBoost handles missing values natively, so rows with empty feature cells
   are kept, including in the holdout file.

Load a saved model:

.. code-block:: python

   import xgboost as xgb

   booster = xgb.Booster()
   booster.load_model("checkpoints/round_20_final_model.ubj")
   probabilities = booster.predict(xgb.DMatrix(X, feature_names=feature_names))

Simulation mode
---------------

In simulation, use :mod:`MEDfl.LearningManager.xgboost` with a federated
dataset built by the NetManager (see :doc:`../simulation/tutorial`):

.. code-block:: python

   from MEDfl.LearningManager.xgboost import (
       XGBoostSimulationServer,
       XGBoostSimulationStrategy,
   )
   from MEDfl.LearningManager.shap import SHAPConfig

   fl_dataset = fl_setup.create_federated_dataset(output="label", task_type="binary")

   strategy = XGBoostSimulationStrategy(
       task="binary",
       xgb_params={"max_depth": 4, "eta": 0.05},
       local_num_boost_round=10,
       min_fit_clients=2,
       min_evaluate_clients=2,
       min_available_clients=2,
       total_rounds=10,
       savingPath="./checkpoints",
       save_on_rounds=5,
   )
   strategy.create_strategy()          # required before building the server

   server = XGBoostSimulationServer(
       strategy=strategy,
       num_rounds=10,
       fed_dataset=fl_dataset,
       task="binary",
       xgb_params=strategy.xgb_params,
       local_num_boost_round=10,
       feature_names=feature_names,
       client_resources={"num_cpus": 1.0, "num_gpus": 0.0},
       shap_config=SHAPConfig(enabled=True, explainer="tree"),   # optional
   )
   server.run()

   print(server.shap_results)          # federated SHAP, if enabled

The simulation strategy records ``round_history``, ``client_fit_history`` and
``client_evaluation_history`` for analysis.
