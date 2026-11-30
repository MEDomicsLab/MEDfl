Configuration
=============

Simulation-mode defaults are read from
``MEDfl/LearningManager/params.yaml``. Real-world mode does not use this file:
there, the configuration lives in the server's strategy.

``params.yaml``
---------------

.. code-block:: yaml

   task: BinaryClassification
   optimizer: SGD
   lr: 0.01
   train_batch_size: 32
   test_batch_size: 1
   train_epochs: 1          # default local epochs per round
   num_rounds: 20
   min_evalclient: 2

   diff_privacy: false      # default of FlowerClient(diff_priv=...)
   EPSILON: 5.0             # legacy per-round DP budget
   DELTA: 1.0e-05
   MAX_GRAD_NORM: 1.0

   path_to_master_csv: /path/to/master.csv
   path_to_test_csv: /path/to/test.csv

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Key
     - Meaning
   * - ``train_epochs``
     - Default number of local epochs per round. Overridden by
       ``FlowerServer(local_epochs=...)``.
   * - ``diff_privacy``
     - Default DP flag of the simulated clients.
   * - ``EPSILON``, ``DELTA``, ``MAX_GRAD_NORM``
     - DP settings used when ``diff_privacy=True`` and no ``dp_config`` is
       given. The budget then covers one round. Prefer
       :class:`~MEDfl.LearningManager.dp.DPConfig` (see
       :doc:`../user_guide/differential_privacy`).
   * - ``path_to_master_csv``, ``path_to_test_csv``
     - Default dataset paths used by some helpers and notebooks.

Database
--------

Simulation mode stores everything in a **SQLite** file. You do not need a
server or credentials. Point MEDfl to the file once per session:

.. code-block:: python

   from MEDfl.LearningManager.utils import set_db_config
   from MEDfl.NetManager.database_connector import DatabaseManager

   set_db_config("./medfl_database.db")      # created if it does not exist

   db = DatabaseManager()
   db.connect()
   db.create_MEDfl_db(path_to_csv="data/master_dataset.csv")

``create_MEDfl_db`` creates the MEDfl tables (networks, nodes, datasets,
setups, pipelines, results) and a dataset table inferred from the master CSV
columns.

.. tip::

   Use one database file per study. Deleting the file resets the experiment
   history.
