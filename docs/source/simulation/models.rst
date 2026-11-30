Models
======

Simulation: ``DynamicModel``
----------------------------

:class:`~MEDfl.LearningManager.dynamicModal.DynamicModel` builds a PyTorch
model from a type name and a parameter dictionary:

.. code-block:: python

   from MEDfl.LearningManager.dynamicModal import DynamicModel

   model = DynamicModel().create_model(
       model_type="Binary Classifier",
       params_dict={"input_dim": 8, "hidden_dims": [64, 32], "output_dim": 1,
                    "activation": "relu", "dropout_rate": 0.2, "batch_norm": False},
   )

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - ``model_type``
     - Required parameters
     - Optional parameters (default)
   * - ``"Binary Classifier"``
     - ``input_dim``, ``hidden_dims``, ``output_dim``
     - ``activation`` (``"relu"``), ``dropout_rate`` (0.0), ``batch_norm``
       (False), ``use_gpu`` (False)
   * - ``"Multiclass Classifier"``
     - ``input_dim``, ``hidden_dims``, ``output_dim``
     - same as above
   * - ``"Neural Network Classifier"``
     - ``input_dim``, ``output_dim``, ``hidden_dims``
     - same as above, plus ``num_layers`` (2)
   * - ``"Linear Regressor"``
     - ``input_dim``, ``output_dim``
     - ``use_gpu``
   * - ``"Logistic Regressor"``
     - ``input_dim``
     - ``use_gpu``
   * - ``"Convolutional Neural Network"``
     - ``input_channels``, ``output_channels``, ``kernel_size``
     - ``use_gpu``
   * - ``"Recurrent Neural Network"``
     - ``input_size``, ``hidden_size``
     - ``use_gpu``
   * - ``"LSTM Network"``
     - ``input_size``, ``hidden_size``
     - ``use_gpu``
   * - ``"Autoencoder"``
     - ``input_size``, ``encoder_hidden_size``
     - ``use_gpu``

Wrap the network with its optimizer and loss before training:

.. code-block:: python

   import torch.nn as nn
   import torch.optim as optim
   from MEDfl.LearningManager.model import Model

   global_model = Model(model, optim.SGD(model.parameters(), lr=1e-3), nn.BCELoss())

.. tip::

   For differential privacy, keep ``batch_norm=False``. Opacus does not support
   BatchNorm layers.

Real-world: ``Net``
-------------------

The real-world PyTorch client uses :class:`~MEDfl.rw.model.Net`, a
configurable multilayer perceptron:

.. code-block:: python

   from MEDfl.rw.model import Net

   net = Net(
       input_dim=4,
       hidden_dims=[64, 32],
       activation="relu",        # relu, gelu, leaky_relu, tanh, elu, silu, identity
       batchnorm=True,
       dropout=0.0,              # float, or one value per hidden layer
       task="binary",            # binary, multiclass, multilabel, regression
       num_classes=None,         # required for multiclass / multilabel
       weight_init="kaiming",    # kaiming, xavier, none
   )

``forward`` returns logits, and ``predict`` returns class labels (or values for
regression). The built-in client creates ``Net(input_dim)`` with these
defaults, so ``input_dim`` is the number of features chosen by the server.

For gradient-boosted trees, see :doc:`../user_guide/xgboost`.
