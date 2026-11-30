Differential privacy
====================

Federated learning keeps raw data on site, but model updates can still leak
information about individual patients. **Differential privacy (DP)** limits
that leakage with a mathematical guarantee. MEDfl implements **DP-SGD** with
`Opacus <https://opacus.ai>`_: each sample's gradient is clipped to a maximum
norm, then Gaussian noise is added before the optimizer step.

.. image:: ../figures/Images/LDP.png
   :alt: Local differential privacy
   :align: center
   :width: 60%

The guarantee is expressed as a budget :math:`(\varepsilon, \delta)`:

- :math:`\varepsilon` (**epsilon**): lower means stronger privacy, more noise
  and usually lower accuracy. Typical values range from 1 to 10.
- :math:`\delta` (**delta**): the probability that the guarantee fails. Keep it
  well below ``1 / (number of training rows of a client)``, for example
  ``1e-5``.

DP applies to **neural network** models only. It does not apply to XGBoost.

Simulation mode: budget-calibrated DP
-------------------------------------

In simulation, you give a **total budget for the whole training**, and MEDfl
computes the noise for you. Use :class:`MEDfl.LearningManager.dp.DPConfig`:

.. code-block:: python

   from MEDfl.LearningManager.dp import DPConfig
   from MEDfl.LearningManager.server import FlowerServer

   server = FlowerServer(
       global_model,
       strategy=strategy,
       num_rounds=10,
       num_clients=len(fl_dataset.trainloaders),
       fed_dataset=fl_dataset,
       diff_privacy=True,
       dp_config=DPConfig(epsilon=5.0, delta=1e-5, max_grad_norm=1.0),
       local_epochs=2,
   )
   server.run()

   print(server.dp_report)

When the server is created, it calibrates the noise multiplier of **each
client** with the RDP accountant. The calibration uses the client's number of
batches, ``local_epochs`` and ``num_rounds``, so that a client taking part in
every round spends exactly ``epsilon`` over the whole training. Clients that
skip rounds spend less.

``server.dp_report`` summarizes the calibration:

.. code-block:: python

   # illustrative values
   {
       "epsilon": 5.0, "delta": 1e-05, "max_grad_norm": 1.0,
       "accountant": "rdp", "local_epochs": 2, "num_rounds": 10,
       "clients": [
           {"cid": "0", "noise_multiplier": 1.07, "sample_rate": 0.02,
            "steps_per_round": 100,
            "epsilon_by_round": [1.2, 1.8, ..., 5.0]},   # budget spent after each round
           ...
       ],
   }

.. list-table:: ``DPConfig`` (simulation)
   :header-rows: 1
   :widths: 25 15 60

   * - Field
     - Default
     - Meaning
   * - ``epsilon``
     - ``5.0``
     - Total privacy budget of the training.
   * - ``delta``
     - ``1e-5``
     - Failure probability of the guarantee.
   * - ``max_grad_norm``
     - ``1.0``
     - Per-sample gradient clipping norm.
   * - ``noise_multiplier``
     - ``None``
     - Computed by the server for each client. Do not set it yourself.

If no noise level can reach the requested budget for a client, the server
raises an error that asks you to increase ``epsilon`` or ``delta``.

.. note::

   Without ``dp_config``, ``diff_privacy=True`` uses the ``EPSILON``,
   ``DELTA`` and ``MAX_GRAD_NORM`` values of ``params.yaml`` (see
   :doc:`../simulation/configuration`). The budget then covers the local
   epochs of **one round**, not the whole training. Prefer ``dp_config`` for
   a guarantee over the whole training.

Real-world mode: client-side DP
-------------------------------

In real-world mode, each site enables DP on its own client with
:class:`MEDfl.rw.client.DPConfig`. A site can therefore enforce privacy
whatever the server asks.

.. code-block:: python

   from MEDfl.rw.client import FlowerClient, DPConfig

   FlowerClient(
       server_address="SERVER_IP:8080",
       data_path="data/site.csv",
       dp_config=DPConfig(
           noise_multiplier=1.0,   # noise std relative to the clipping norm
           max_grad_norm=1.0,      # per-sample clipping norm
           batch_size=32,          # local batch size
           secure_rng=False,       # cryptographically secure noise (slower)
       ),
   ).start()

Here you set the **noise multiplier** directly instead of a target epsilon.
DP wraps only the client's training loader. Evaluation, SHAP and the holdout
test are unaffected.

.. warning::

   **Known limitation (current version).** The real-world PyTorch client
   trains the default :class:`~MEDfl.rw.model.Net`, which uses BatchNorm
   layers. Opacus does not support BatchNorm, so a client started with a
   ``DPConfig`` currently fails when it initializes its model. Use simulation
   mode for DP experiments until this is fixed.
