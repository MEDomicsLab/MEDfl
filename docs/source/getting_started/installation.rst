Installation
============

Requirements
------------

- **Python 3.9 or later**.
- A machine for the server and one per participating site in real-world mode.
  In simulation mode, a single machine is enough.
- No database server: simulation mode uses a local **SQLite** file created
  automatically.

Install from PyPI
-----------------

.. code-block:: bash

   python -m venv medfl-env
   source medfl-env/bin/activate        # Windows: medfl-env\Scripts\activate
   pip install medfl

Install from source
-------------------

Use an editable install if you want to contribute or try the development
version:

.. code-block:: bash

   git clone https://github.com/MEDomics-UdeS/MEDfl.git
   cd MEDfl
   pip install -e .

Main dependencies
-----------------

MEDfl installs the following automatically:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Used for
   * - ``flwr[simulation]``
     - Federated orchestration (server, clients, Ray-based simulation).
   * - ``torch``
     - Neural network models.
   * - ``opacus``
     - Differential privacy (DP-SGD).
   * - ``xgboost``
     - Federated gradient-boosted trees.
   * - ``shap``
     - Local explanations for federated SHAP.
   * - ``scikit-learn``, ``pandas``, ``numpy``
     - Data splits, metrics, preprocessing.
   * - ``optuna``
     - Hyperparameter optimization.
   * - ``SQLAlchemy``
     - Simulation-mode experiment database.

See ``requirements.txt`` in the repository for exact versions.

Check the installation
----------------------

.. code-block:: python

   import MEDfl
   from MEDfl.rw.server import FederatedServer
   from MEDfl.rw.client import FlowerClient
   from MEDfl.rw.xgboost import XGBoostStrategy, XGBoostFlowerClient
   from MEDfl.rw.holdout import HoldoutConfig
   from MEDfl.LearningManager.shap import SHAPConfig

   print("MEDfl is ready")

.. tip::

   In real-world mode, install the **same MEDfl version** on the server and on
   every client. The server pushes its configuration to the clients, and newer
   features (for example the optimized holdout threshold) need clients that
   understand them.
