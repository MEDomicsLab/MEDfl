API reference
=============

Complete reference of the public classes and functions, generated from the
source docstrings.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Package
     - Contents
   * - :doc:`realworld`
     - ``FederatedServer``, ``Strategy``, ``FlowerClient``, ``DPConfig``,
       ``Net``, ``HoldoutConfig``
   * - :doc:`realworld_xgboost`
     - ``XGBoostStrategy``, ``XGBoostFlowerClient``, ``XGBoostConfig``
   * - :doc:`shap`
     - ``SHAPConfig``, local explainers, ``aggregate_federated_shap``
   * - :doc:`learningmanager`
     - ``FlowerServer``, ``Strategy``, ``Model``, ``DynamicModel``,
       ``FLpipeline``, ``DPConfig``, plots, HPO
   * - :doc:`simulation_xgboost`
     - ``XGBoostSimulationServer``, ``XGBoostSimulationStrategy``,
       ``XGBoostSimulationClient``
   * - :doc:`netmanager`
     - ``Network``, ``Node``, ``FLsetup``, ``DatabaseManager``

.. toctree::
   :maxdepth: 2
   :hidden:

   realworld
   realworld_xgboost
   shap
   learningmanager
   simulation_xgboost
   netmanager
