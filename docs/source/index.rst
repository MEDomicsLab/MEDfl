MEDfl
=====

.. image:: figures/Images/medfl_logo.png
   :align: center
   :width: 220px
   :alt: MEDfl logo

.. raw:: html

   <div class="medfl-hero"><div class="tagline">
   A collaborative framework for privacy-preserving federated learning in medicine
   </div></div>

**MEDfl** is an open-source Python framework for **federated learning (FL)** in
healthcare. Several institutions (hospitals, research centres, clinics) train a
shared model **without moving patient data off-site**: only model updates and
aggregate statistics leave each site.

MEDfl is built on `Flower <https://flower.ai>`_ and covers the whole clinical
machine-learning workflow: training, **differential privacy**, **federated
XGBoost**, **federated SHAP explainability**, and **federated holdout
evaluation** with decision-threshold optimization. None of these steps requires
centralizing data.

.. code-block:: bash

   pip install medfl

Two modes, one workflow
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Mode
     - What it does
     - Use it for
   * - :doc:`Simulation <simulation/index>`
     - All clients run on one machine. Networks, nodes, datasets, pipelines and
       results are stored in a database (SQLite by default).
     - Benchmarking, prototyping, methodological research.
   * - :doc:`Real-world <user_guide/realworld>`
     - A central server and remote clients communicate over the network. Each
       client reads its own local CSV file.
     - Multi-institution studies and production deployments.

.. image:: figures/Images/medfl_workflow.png
   :alt: From idea to experiment, validation and real-world deployment
   :align: center
   :width: 85%

Key features
------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Area
     - Capability
   * - **Neural networks**
     - Configurable MLP (:class:`~MEDfl.rw.model.Net`) with binary, multiclass,
       multilabel and regression heads. In simulation,
       :class:`~MEDfl.LearningManager.dynamicModal.DynamicModel` also builds
       logistic/linear regressors, CNNs, RNNs, LSTMs and autoencoders.
   * - **Federated XGBoost**
     - Bagging-based federated gradient-boosted trees for binary, multiclass and
       regression tasks, in both modes. See :doc:`user_guide/xgboost`.
   * - **Aggregation strategies**
     - Any Flower strategy by name (``FedAvg``, ``FedAdam``, ``FedYogi``,
       ``FedProx``, ...) plus ``FedXgbBagging`` for trees.
   * - **Differential privacy**
     - DP-SGD with `Opacus <https://opacus.ai>`_. In simulation, the noise is
       calibrated from a total ``(epsilon, delta)`` budget for the whole training.
       See :doc:`user_guide/differential_privacy`.
   * - **Federated SHAP**
     - Global feature importance computed from per-client summary statistics,
       without sharing raw SHAP values. See :doc:`user_guide/shap`.
   * - **Federated holdout testing**
     - The final model is tested on every client's private holdout file. Pooled
       sensitivity, specificity, PPV, NPV, F1 and a pooled ROC curve/AUC are
       rebuilt on the server. See :doc:`user_guide/holdout`.
   * - **Threshold optimization**
     - Decision threshold chosen with Youden's J or a target sensitivity on the
       pooled learning sets, then validated on the holdout.
   * - **Flexible data splits**
     - Global or per-client validation/test fractions, or explicit test IDs per
       client. See :doc:`user_guide/data_splits`.
   * - **Experiment tracking**
     - Simulation networks, setups, pipelines and results stored in SQLite.
   * - **Hyperparameter optimization**
     - Grid search and `Optuna <https://optuna.org>`_-based tuning, including
       federated tuning.
   * - **Checkpointing**
     - Global model saved every *N* rounds (``.npz`` for neural networks,
       ``.ubj`` for XGBoost).

Where to start
--------------

- New to MEDfl? Read :doc:`getting_started/concepts`, then run the
  :doc:`getting_started/quickstart` on your own machine.
- Deploying across institutions? Follow :doc:`user_guide/realworld` and
  :doc:`user_guide/networking`.
- Running benchmarks? Go to the :doc:`simulation/tutorial`.
- Looking for a class or argument? See the :doc:`api/index`.

.. image:: figures/Images/medfl_integration.png
   :alt: MEDfl integrated in the MEDomicsLab desktop application
   :align: center
   :width: 75%

MEDfl is also integrated into **MEDomicsLab**, a desktop application that lets
clinicians and researchers build and run federated pipelines without writing
code.

.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   getting_started/installation
   getting_started/concepts
   getting_started/quickstart

.. toctree::
   :maxdepth: 2
   :caption: Real-world mode
   :hidden:

   user_guide/realworld
   user_guide/data_splits
   user_guide/networking

.. toctree::
   :maxdepth: 2
   :caption: Features
   :hidden:

   user_guide/xgboost
   user_guide/differential_privacy
   user_guide/shap
   user_guide/holdout

.. toctree::
   :maxdepth: 2
   :caption: Simulation mode
   :hidden:

   simulation/index
   simulation/tutorial
   simulation/models
   simulation/configuration

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   api/index
   changelog
   contributing

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
