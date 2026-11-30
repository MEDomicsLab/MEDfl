Data splits
===========

Each real-world client splits its local CSV into three parts:

- **train**: used for local training;
- **validation**: used by SHAP (by default) and by the optimized threshold;
- **test**: used for the per-round federated evaluation.

A separate **holdout** file can be added for the final unbiased test (see
:doc:`holdout`). It is never part of these three splits.

Splits are **stratified** on the target when it has more than one class, and
reproducible through the client ``seed``. Split settings apply to both the
PyTorch and the XGBoost backends.

Global split (default)
----------------------

Every client uses the same fractions:

.. code-block:: python

   strategy = Strategy(
       ...,
       val_fraction=0.10,
       test_fraction=0.20,
   )

Here each client uses 70 % of its rows for training, 10 % for validation and
20 % for testing.

Per-client splits
-----------------

With ``split_mode="per_client"``, you can give each site its own settings in
``client_fractions``. Keys are **client names**: the machine hostname, or
``MEDFL_AGENT_ID`` when it is set (see :doc:`../getting_started/concepts`). Clients not listed fall back to
the global fractions.

.. code-block:: python

   strategy = Strategy(
       ...,
       val_fraction=0.10,
       test_fraction=0.20,
       split_mode="per_client",
       id_col="patient_id",
       client_fractions={
           # different fractions
           "hospital-a": {"val_fraction": 0.15, "test_fraction": 0.25},
           # fixed test patients (test_fraction is then ignored)
           "hospital-b": {"val_fraction": 0.10, "test_ids": [1042, 1043, 1077]},
       },
   )

Each entry can contain:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Meaning
   * - ``val_fraction``
     - Validation fraction for this client.
   * - ``test_fraction``
     - Test fraction for this client.
   * - ``test_ids``
     - List of IDs (or a ``"1,2,3"`` string) forced into the test set. When
       present, ``test_fraction`` is ignored for this client.

ID-based test selection
-----------------------

When ``test_ids`` is used, rows whose ``id_col`` value is in the list go to the
test set. The validation set is then drawn from the remaining rows so that it
still represents ``val_fraction`` of the whole file.

If ``id_col`` is missing from the CSV, the client falls back to **row numbers**
(0-based index) as IDs. In that case the IDs must be integers.

.. warning::

   ``val_fraction`` plus the actual test fraction must stay below 1. If the
   listed test IDs cover almost the whole file, the client raises an error.

Client-side overrides
---------------------

A client can also override the split itself. This is useful for a site that
manages its own test set:

.. code-block:: python

   FlowerClient(
       server_address="SERVER_IP:8080",
       data_path="data/site.csv",
       val_frac=0.10,
       test_frac=0.30,
       # or: id_col="patient_id", test_ids="1042,1043,1077"
   )

Precedence, from highest to lowest:

#. client-side arguments (``val_frac``, ``test_frac``, ``test_ids``);
#. per-client settings from the server (``client_fractions``);
#. global server settings (``val_fraction``, ``test_fraction``).

The effective fractions of every client are reported in its training metrics
on the server log.
