Federated holdout testing and threshold optimization
====================================================

The per-round evaluation uses each client's test split, which you watch during
development. A clinical model also needs a **final, unbiased evaluation** on
data never used for training or tuning. MEDfl runs this **federated holdout
test** after the last round and reconstructs **exact pooled metrics** without
centralizing any prediction.

Real-world mode only. Supported for the PyTorch and XGBoost backends, for
**binary classification**.

How it works
------------

#. Each client has a private **holdout CSV** (``holdout_path``) with the same
   feature and target columns as its training file.
#. After the last round, each client predicts the holdout with the **final
   global model** and returns only:

   - the confusion matrix (TP, FP, FN, TN) at the decision threshold;
   - its local metrics;
   - two histograms of predicted probabilities, one for positives and one for
     negatives (``num_bins`` bins over [0, 1]).

#. The server **sums the confusion matrices**. Pooled sensitivity,
   specificity, PPV, NPV, F1 and accuracy are therefore *exact*: identical to
   testing all holdout rows in one place.
#. The server **sums the histograms** to rebuild a pooled ROC curve and AUC.
   The AUC is exact up to the bin width, because two scores in the same bin
   count as a tie.

The holdout uses the same preprocessing as training: server features in server
order, raw values, binary 0/1 target. Rows without a target are ignored. With
the PyTorch client, rows with a missing feature value are dropped and counted
in the result. XGBoost keeps them.

Configuration
-------------

.. code-block:: python

   from MEDfl.rw.holdout import HoldoutConfig

   holdout_config = HoldoutConfig(
       enabled=True,
       threshold=0.5,
       num_bins=100,
       minimum_samples=10,
   )

   server = FederatedServer(..., strategy=strategy, holdout_config=holdout_config)
   server.start()
   result = server.federated_holdout_result

On each client, point to the holdout file:

.. code-block:: python

   FlowerClient(
       server_address="SERVER_IP:8080",
       data_path="data/site.csv",
       holdout_path="data/site_holdout.csv",
   ).start()

A client without ``holdout_path`` still trains normally. It is listed under
``missing_clients`` in the result.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Field
     - Default
     - Meaning
   * - ``enabled``
     - ``False``
     - Turns the holdout test on.
   * - ``threshold``
     - ``0.5``
     - A prediction is positive when its probability is ``>= threshold``.
       Used when ``threshold_source="manual"``.
   * - ``num_bins``
     - ``100``
     - Histogram bins: the resolution of the ROC curve and of the optimized
       threshold.
   * - ``minimum_samples``
     - ``10``
     - Clients with fewer holdout rows do not send results. This protects
       very small sites.
   * - ``include_client_results``
     - ``True``
     - Also return per-client metrics.
   * - ``threshold_source``
     - ``"manual"``
     - ``"manual"`` or ``"optimized"``.
   * - ``threshold_criterion``
     - ``"youden"``
     - ``"youden"`` or ``"target_sensitivity"`` (optimized only).
   * - ``target_sensitivity``
     - ``0.9``
     - Minimum sensitivity for ``"target_sensitivity"``.

Optimized decision threshold
----------------------------

The default 0.5 threshold is rarely the right operating point clinically. With
``threshold_source="optimized"``, MEDfl selects the threshold **federatedly**:

.. code-block:: python

   HoldoutConfig(
       enabled=True,
       threshold_source="optimized",
       threshold_criterion="youden",          # maximize sensitivity + specificity - 1
       # threshold_criterion="target_sensitivity", target_sensitivity=0.90,
   )

#. In the final round, every client also sends the two score histograms of its
   whole **learning set** (train + validation + test splits).
#. The server pools them and picks the threshold among the bin edges:

   - ``"youden"``: maximizes Youden's J = sensitivity + specificity - 1;
   - ``"target_sensitivity"``: the highest threshold whose pooled sensitivity
     reaches ``target_sensitivity``.

#. Holdout metrics are recomputed **exactly** at that threshold from the
   holdout histograms.

The holdout data is **never** used to choose the threshold, so the holdout
results remain an unbiased estimate. The learning-set metrics reported under
``threshold_selection`` are optimistic, because the model was trained on those
rows.

If the optimization fails, for example because no client sent learning-set
data, the result has status ``"failed"``. MEDfl does not silently fall back to
the manual threshold.

Result
------

.. code-block:: python

   {
       "status": "completed",
       "backend": "pytorch",
       "threshold": 0.53,
       "participating_clients": 2,
       "pooled": {
           "dataset": {"rows": 240, "positives": 152, "negatives": 88, ...},
           "metrics": {"auc": 0.904, "accuracy": 0.842, "sensitivity": 0.868,
                       "specificity": 0.795, "ppv": 0.880, "npv": 0.778, "f1": 0.874},
           "confusion_matrix": {"TP": 132, "FP": 18, "FN": 20, "TN": 70},
           "roc_curve": {"fpr": [...], "tpr": [...]},
       },
       "auc_method": "pooled from 100-bin score histograms",
       "auc_weighted_mean": 0.902,        # sample-weighted mean of local AUCs, for comparison
       "threshold_selection": {...},      # optimized threshold only
       "clients": [...],                  # if include_client_results
       "skipped_clients": [], "missing_clients": [], "failed_clients": [],
   }

Plot the pooled ROC curve:

.. code-block:: python

   import matplotlib.pyplot as plt

   pooled = result["pooled"]
   plt.plot(pooled["roc_curve"]["fpr"], pooled["roc_curve"]["tpr"],
            label=f"Pooled AUC = {pooled['metrics']['auc']:.3f}")
   plt.plot([0, 1], [0, 1], "--", color="grey")
   plt.xlabel("1 - specificity"); plt.ylabel("Sensitivity"); plt.legend()

The server also prints the full result on one log line that starts with
``[Server/Holdout] FEDERATED_HOLDOUT_RESULT``, for tools that read the logs.

Client statuses
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Status
     - Meaning
   * - ``completed``
     - Results included in the pooled metrics.
   * - ``skipped``
     - Fewer than ``minimum_samples`` usable rows (listed in
       ``skipped_clients``).
   * - ``missing``
     - No ``holdout_path`` on this client.
   * - ``failed``
     - An error occurred on the client, for example a missing column. The
       message is in ``failed_clients``.
