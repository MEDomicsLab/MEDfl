Quickstart
==========

This quickstart runs a complete real-world federated experiment **on a single
machine**: one server and two clients in three terminals. It takes about five
minutes. When it works, deploying across machines only means changing the
server address (see :doc:`../user_guide/networking`).

1. Create two client datasets
-----------------------------

Every client needs a CSV file with the same columns. This script creates two
synthetic sites from a public scikit-learn dataset:

.. code-block:: python

   # make_data.py
   import pandas as pd
   from sklearn.datasets import load_breast_cancer

   data = load_breast_cancer(as_frame=True)
   df = data.frame[["mean radius", "mean texture", "mean smoothness",
                    "mean compactness", "target"]]
   df.columns = ["radius", "texture", "smoothness", "compactness", "label"]
   df.insert(0, "id", range(len(df)))

   half = len(df) // 2
   df.iloc[:half].to_csv("site_a.csv", index=False)
   df.iloc[half:].to_csv("site_b.csv", index=False)

.. code-block:: bash

   python make_data.py

2. Start the server
-------------------

.. code-block:: python

   # run_server.py
   from MEDfl.rw.server import FederatedServer
   from MEDfl.rw.strategy import Strategy

   strategy = Strategy(
       name="FedAvg",
       min_fit_clients=2,
       min_evaluate_clients=2,
       min_available_clients=2,
       local_epochs=3,
       features="radius,texture,smoothness,compactness",
       target="label",
       val_fraction=0.10,
       test_fraction=0.20,
       savingPath="./checkpoints",
       saveOnRounds=5,
   )

   server = FederatedServer(host="0.0.0.0", port=8080, num_rounds=5, strategy=strategy)

   if __name__ == "__main__":
       server.start()

.. code-block:: bash

   mkdir -p checkpoints
   python run_server.py

The server prints ``Starting Flower server on 0.0.0.0:8080`` and waits for two
clients.

3. Start the clients
--------------------

.. code-block:: python

   # run_client.py
   import sys
   from MEDfl.rw.client import FlowerClient

   client = FlowerClient(server_address="127.0.0.1:8080", data_path=sys.argv[1])

   if __name__ == "__main__":
       client.start()

Open two more terminals. The two clients run on the same machine, so give each
one a distinct name with ``MEDFL_AGENT_ID``:

.. code-block:: bash

   MEDFL_AGENT_ID=site-a python run_client.py site_a.csv

.. code-block:: bash

   MEDFL_AGENT_ID=site-b python run_client.py site_b.csv

4. Read the results
-------------------

For each round, the server logs the training metrics of each client and the
aggregated metrics:

.. code-block:: text

   [Server] 🔄 Round 1 - Client Training Metrics:
    CTM Round 1 Client:...: {'hostname': 'site-a', 'train_loss': ..., 'train_accuracy': ..., 'train_auc': ...}
   [Server] ✅ Round 1 - Aggregated Training Metrics: {'train_loss': ..., 'train_accuracy': ..., 'train_auc': ...}

The final global model is saved as ``checkpoints/round_5_final_model.npz``.

Next steps
----------

- Add a **holdout test** with pooled ROC/AUC and an optimized threshold:
  :doc:`../user_guide/holdout`.
- Explain the model with **federated SHAP**: :doc:`../user_guide/shap`.
- Swap the neural network for **federated XGBoost**:
  :doc:`../user_guide/xgboost`.
- Give each site its own split: :doc:`../user_guide/data_splits`.
