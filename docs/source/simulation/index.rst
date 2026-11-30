Simulation mode overview
========================

Simulation mode runs a whole federation on **one machine** with virtual clients
(Flower + Ray). Every artefact of an experiment is stored in a database:
networks, nodes, datasets, setups, pipelines and results. Experiments are
therefore reproducible and easy to compare. Use it to benchmark strategies,
privacy budgets or models before a real deployment.

.. image:: ../figures/Images/MEDfl_Diagramm.png
   :alt: MEDfl simulation architecture
   :align: center
   :width: 85%

Simulation mode has two sub-packages.

NetManager: build the federation
--------------------------------

:mod:`MEDfl.NetManager` turns CSV files into a simulated federation:

.. image:: ../figures/Images/NetManager_Diagramm.png
   :alt: NetManager workflow
   :align: center
   :width: 70%

#. **Network**: a named federation (:class:`~MEDfl.NetManager.network.Network`).
#. **Master dataset**: the reference CSV that defines the columns.
#. **Nodes**: one per simulated hospital
   (:class:`~MEDfl.NetManager.node.Node`), each with its own dataset. A node
   is either a **training** node (``train=1``) or a **test-only** node
   (``train=0``).
#. **FL setup**: a federated configuration of the network
   (:class:`~MEDfl.NetManager.flsetup.FLsetup`).
#. **Federated dataset**: per-node train/validation/test data loaders
   (:class:`~MEDfl.LearningManager.federated_dataset.FederatedDataset`), with
   imputation, encoding and splitting.

LearningManager: train and evaluate
-----------------------------------

:mod:`MEDfl.LearningManager` trains a model on the federated dataset and
stores the results:

.. image:: ../figures/Images/LearningManager.png
   :alt: LearningManager workflow
   :align: center
   :width: 50%

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Role
   * - :class:`~MEDfl.LearningManager.dynamicModal.DynamicModel`
     - Builds PyTorch models from a type name and parameters. See
       :doc:`models`.
   * - :class:`~MEDfl.LearningManager.model.Model`
     - Wraps a model, its optimizer and its loss.
   * - :class:`~MEDfl.LearningManager.strategy.Strategy`
     - Selects and configures the Flower aggregation strategy.
   * - :class:`~MEDfl.LearningManager.server.FlowerServer`
     - Runs the simulation, with optional DP and SHAP.
   * - :class:`~MEDfl.LearningManager.flpipeline.FLpipeline`
     - Links a server run to the database and runs the final tests.
   * - :class:`~MEDfl.LearningManager.plot.AccuracyLossPlotter`
     - Plots training curves, confusion matrices and reports.
   * - :class:`~MEDfl.LearningManager.params_optimiser.ParamsOptimiser`
     - Grid search and Optuna tuning, including federated tuning.
   * - :mod:`MEDfl.LearningManager.xgboost`
     - Federated XGBoost simulation. See :doc:`../user_guide/xgboost`.

Testing phases
--------------

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - Phase
     - Data
     - Purpose
   * - Per-round evaluation
     - Validation loaders of training nodes
     - Follow convergence during training.
   * - Final test (``auto_test``)
     - Test loaders of every node, including test-only nodes
     - Measure generalization to each hospital and to unseen hospitals.

Transfer learning
-----------------

A site or the server often already has a **pre-trained model**. Starting
federated training from it, instead of from random weights, improves
performance and shortens training. This especially helps sites with little
data. In MEDfl, load the pre-trained weights into the PyTorch model before
wrapping it in :class:`~MEDfl.LearningManager.model.Model`. The initial
parameters sent to clients are then the pre-trained ones.

.. image:: ../figures/Images/FTL_comp.png
   :alt: Federated transfer learning compared with training from scratch
   :align: center
   :width: 70%

Notebooks
---------

Step-by-step notebooks are available in ``notebooks/tutorial/`` in the
repository: database, NetManager, transfer learning, LearningManager, results,
model choice and hyperparameter optimization.
