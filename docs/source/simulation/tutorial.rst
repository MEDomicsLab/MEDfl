Simulation tutorial
===================

This tutorial runs a complete simulated federation of three hospitals for a
diabetes prediction task. Two hospitals train the model; the third is a
**test-only** hospital used to measure generalization to an unseen site.

You will:

#. create the experiment database;
#. build a network, nodes and a federated dataset;
#. define a model and an aggregation strategy;
#. train with optional differential privacy and SHAP;
#. plot the training curves and test every hospital.

.. note::

   The scenario: a researcher must design a federated system between several
   hospitals that trains a deep learning model while preserving patient
   privacy. The project needs federated learning, differential privacy and
   systematic experiment tracking, which is what simulation mode provides
   before any real deployment.

Prerequisites
-------------

- MEDfl installed (:doc:`../getting_started/installation`).
- A master CSV and one CSV per hospital, all with the same columns. Here:
  ``data/master_dataset.csv`` and ``data/h1.csv``, ``data/h2.csv``,
  ``data/h3.csv``, with 8 numeric features and a binary ``diabetes`` target.

1. Imports
----------

.. code-block:: python

   import torch.nn as nn
   import torch.optim as optim

   from MEDfl.LearningManager.utils import set_db_config
   from MEDfl.NetManager.database_connector import DatabaseManager
   from MEDfl.NetManager.network import Network
   from MEDfl.NetManager.node import Node
   from MEDfl.NetManager.flsetup import FLsetup

   from MEDfl.LearningManager.dynamicModal import DynamicModel
   from MEDfl.LearningManager.model import Model
   from MEDfl.LearningManager.strategy import Strategy
   from MEDfl.LearningManager.server import FlowerServer
   from MEDfl.LearningManager.flpipeline import FLpipeline
   from MEDfl.LearningManager.plot import AccuracyLossPlotter
   from MEDfl.LearningManager.dp import DPConfig
   from MEDfl.LearningManager.shap import SHAPConfig

2. Database
-----------

.. code-block:: python

   set_db_config("./medfl_database.db")

   db = DatabaseManager()
   db.connect()
   db.create_MEDfl_db(path_to_csv="data/master_dataset.csv")

See :doc:`configuration` for details.

3. Network and master dataset
-----------------------------

.. code-block:: python

   net = Network("diabetes_net")
   net.create_network()
   net.create_master_dataset("data/master_dataset.csv")

4. FL setup
-----------

.. code-block:: python

   fl_setup = FLsetup(name="setup_1", description="Diabetes study", network=net)
   fl_setup.create()

   FLsetup.list_allsetups()

5. Nodes
--------

.. code-block:: python

   for name, path, train in [
       ("hospital_1", "data/h1.csv", 1),
       ("hospital_2", "data/h2.csv", 1),
       ("hospital_3", "data/h3.csv", 0),   # test-only hospital
   ]:
       node = Node(name=name, train=train)
       net.add_node(node)
       node.upload_dataset(name, path)

   net.list_allnodes()

6. Federated dataset
--------------------

.. code-block:: python

   fl_dataset = fl_setup.create_federated_dataset(
       output="diabetes",        # target column
       fill_strategy="mean",     # imputation of missing values
       fit_encode=[],            # categorical columns to encode
       to_drop=["diabetes"],     # columns removed from the inputs
       val_frac=0.2,
       test_frac=0.15,
       train_batch_size=8,
       task_type="binary",
   )

   print(fl_dataset.size)

The federated dataset holds one train and validation loader per training node,
and one test loader per node.

7. Model
--------

.. code-block:: python

   torch_model = DynamicModel().create_model(
       model_type="Binary Classifier",
       params_dict={"input_dim": 8, "hidden_dims": [16, 32], "output_dim": 1},
   )

   global_model = Model(
       torch_model,
       optim.SGD(torch_model.parameters(), lr=1e-3),
       nn.BCELoss(),
   )

See :doc:`models` for every available architecture.

8. Aggregation strategy
-----------------------

.. code-block:: python

   strategy = Strategy(
       "FedAdam",
       fraction_fit=1.0,
       fraction_evaluate=1.0,
       min_fit_clients=2,
       min_evaluate_clients=2,
       min_available_clients=2,
       initial_parameters=global_model.get_parameters(),
   )
   strategy.create_strategy()

Any Flower strategy name works: ``FedAvg``, ``FedAdam``, ``FedYogi``,
``FedProx``, ...

9. Server
---------

.. code-block:: python

   server = FlowerServer(
       global_model,
       strategy=strategy,
       num_rounds=10,
       num_clients=len(fl_dataset.trainloaders),
       fed_dataset=fl_dataset,
       local_epochs=2,
       client_resources={"num_cpus": 1.0, "num_gpus": 0.0},

       # optional: differential privacy with a total budget for the training
       diff_privacy=True,
       dp_config=DPConfig(epsilon=5.0, delta=1e-5, max_grad_norm=1.0),

       # optional: federated SHAP on the final model
       shap_config=SHAPConfig(enabled=True, explainer="gradient", data_split="validation"),
   )

See :doc:`../user_guide/differential_privacy` and :doc:`../user_guide/shap`.

10. Train
---------

.. code-block:: python

   pipeline = FLpipeline(
       name="pipeline_1",
       description="FedAdam, eps=5",
       server=server,
   )
   history = pipeline.server.run()

   print(server.dp_report)               # noise and budget per client
   print(server.federated_shap_result)   # global feature importance

11. Plot
--------

.. code-block:: python

   plotter = AccuracyLossPlotter({
       ("FedAdam, eps=5", "accuracy"): server.accuracies,
       ("FedAdam, eps=5", "loss"): server.losses,
   })
   plotter.plot_accuracy_loss()

Put several runs in the same dictionary to compare configurations on one
figure. ``AccuracyLossPlotter`` also provides
``plot_global_confusion_matrix(pipeline_name)``,
``plot_confusion_Matrix_by_node(node_name, pipeline_name)`` and
``plot_classification_report(pipeline_name)`` from the stored results.

12. Test every hospital
-----------------------

.. code-block:: python

   results = pipeline.auto_test()

``auto_test`` evaluates the final model on the test loader of **every node**,
including the test-only ``hospital_3``. It stores the results in the database.
For each node, it reports the confusion matrix, accuracy,
sensitivity/recall, specificity, PPV/precision, NPV, F1-score, false and true
positive rates, and AUC.

Going further
-------------

- **Hyperparameter tuning**: use
  :class:`~MEDfl.LearningManager.params_optimiser.ParamsOptimiser` for grid
  search (``perform_grid_search``), Optuna studies (``optuna_optimisation``)
  or federated tuning (``federated_params_iptim``).
- **Trees instead of networks**: see the simulation section of
  :doc:`../user_guide/xgboost`.
- **Deploy it**: move the validated configuration to
  :doc:`../user_guide/realworld`.
