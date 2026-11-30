Federated explainability (SHAP)
===============================

Clinicians need to know **which variables drive a model**. MEDfl computes
global `SHAP <https://shap.readthedocs.io>`_ feature importance for the final
federated model **without sharing individual SHAP values**.

How it works
------------

#. After the last round, every client explains the **same final global
   model** on a sample of its own data (a subset of ``explanation_size`` rows
   from ``data_split``, with ``background_size`` background rows).
#. For each feature, the client sends only summary statistics: the sum of
   ``|SHAP|``, the sum of signed SHAP, the sum of squares, and the counts of
   positive, negative and zero values.
#. The server adds these sums over clients. It derives the federated mean
   ``|SHAP|``, mean signed SHAP, standard deviation and sign rates per feature.
   These are exactly the statistics you would get by pooling every explained
   sample.

Clients with fewer than ``minimum_samples`` rows in the chosen split are
skipped and reported. One failing client does not stop the aggregation.

Configuration
-------------

.. code-block:: python

   from MEDfl.LearningManager.shap import SHAPConfig

   shap_config = SHAPConfig(
       enabled=True,
       explainer="gradient",        # "gradient" or "deep" (PyTorch), "tree" (XGBoost)
       data_split="validation",     # "train", "validation" or "test"
       background_size=100,
       explanation_size=500,
       minimum_samples=10,
       random_seed=42,
   )

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Field
     - Default
     - Meaning
   * - ``enabled``
     - ``False``
     - Turns federated SHAP on.
   * - ``explainer``
     - ``"gradient"``
     - ``"gradient"`` or ``"deep"`` for neural networks, ``"tree"`` for
       XGBoost.
   * - ``data_split``
     - ``"validation"``
     - Local split to explain.
   * - ``background_size``
     - ``100``
     - Background (reference) rows per client.
   * - ``explanation_size``
     - ``500``
     - Maximum rows explained per client.
   * - ``minimum_samples``
     - ``10``
     - Clients with fewer rows are skipped.
   * - ``random_seed``
     - ``42``
     - Seed for row sampling.
   * - ``feature_names``
     - ``None``
     - Names to report. In real-world mode they come from the strategy's
       ``features``.
   * - ``clipping_value``
     - ``None``
     - Optional absolute bound applied to SHAP values before aggregation.
   * - ``include_client_results``
     - ``True``
     - Also return per-client summaries.
   * - ``model_output``
     - ``"raw"``
     - XGBoost only: ``"raw"`` (log-odds or raw regression output) or
       ``"probability"`` (binary only).

Supported combinations
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Backend
     - Explainers
     - Tasks
   * - PyTorch
     - ``gradient``, ``deep``
     - Binary classification and other single-output models.
   * - XGBoost
     - ``tree``
     - Binary classification and regression. Multiclass is not supported.

The configuration is checked when the server is created. An incompatible
choice, such as ``"tree"`` with a neural network, raises an error before
training starts.

Real-world mode
---------------

Pass the configuration to the server. Clients need no change:

.. code-block:: python

   server = FederatedServer(
       host="0.0.0.0", port=8080, num_rounds=20,
       strategy=strategy,               # Strategy or XGBoostStrategy
       shap_config=shap_config,
   )
   server.start()

   result = server.federated_shap_result

Simulation mode
---------------

The same object is accepted by both simulation servers:

.. code-block:: python

   FlowerServer(..., shap_config=shap_config)              # neural networks
   XGBoostSimulationServer(..., shap_config=SHAPConfig(enabled=True, explainer="tree"))

SHAP runs automatically at the end of ``run()``.

Result
------

.. code-block:: python

   {
       "status": "completed",
       "participating_clients": 2,
       "explained_samples": 58,
       "explainer": "gradient",
       "data_split": "validation",
       "feature_importance": [
           {
               "feature": "radius",
               "feature_index": 0,
               "mean_abs_shap": 0.695,      # global importance
               "mean_signed_shap": -0.034,  # average direction of the effect
               "shap_std": 0.873,
               "positive_rate": 0.603,      # share of samples pushed up
               "negative_rate": 0.397,
               "zero_rate": 0.0,
           },
           ...
       ],
       "client_results": [...],             # if include_client_results
   }

Rank features by ``mean_abs_shap`` to obtain the global importance plot:

.. code-block:: python

   import pandas as pd

   importance = (
       pd.DataFrame(result["feature_importance"])
       .sort_values("mean_abs_shap", ascending=True)
   )
   importance.plot.barh(x="feature", y="mean_abs_shap", legend=False)
