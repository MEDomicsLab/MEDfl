<p align="center">
  <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/medfl_logo.png" width="220" alt="MEDfl logo">
</p>

<h1 align="center">MEDfl</h1>

<p align="center"><strong>A Python package for federated learning in medical research.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/medfl/"><img src="https://img.shields.io/pypi/v/medfl" alt="PyPI version"></a>
  <a href="https://pypi.org/project/medfl/"><img src="https://img.shields.io/pypi/dm/medfl" alt="PyPI downloads"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python 3.9 or later"></a>
  <a href="https://github.com/MEDomicsLab/MEDfl/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-blue" alt="License: GPL v3"></a>
</p>

<p>
  <picture><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/book-open.svg" width="20" height="20" alt="" align="absmiddle"></picture>&nbsp;&nbsp;&nbsp;<a href="https://medfl.readthedocs.io/en/latest/">Documentation</a>
</p>

<p>
  <picture><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/package.svg" width="20" height="20" alt="" align="absmiddle"></picture>&nbsp;&nbsp;&nbsp;<a href="https://pypi.org/project/medfl/">PyPI&nbsp;package</a>
</p>

<p>
  <picture><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/app-window.svg" width="20" height="20" alt="" align="absmiddle"></picture>&nbsp;&nbsp;&nbsp;<a href="https://github.com/MEDomicsLab/MEDfl-app">MEDfl&nbsp;desktop&nbsp;app</a>
</p>

<!-- TODO: add links to the website and the paper when they are available. -->

## <a id="table-of-contents"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/list-tree.svg" width="28" height="28" alt="" align="absmiddle"> Table of Contents

- [Introduction](#introduction)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Going further](#going-further)
- [Documentation](#documentation)
- [Getting help](#getting-help)
- [Contributing](#contributing)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)

## <a id="introduction"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/compass.svg" width="28" height="28" alt="" align="absmiddle"> Introduction

Medical data is spread across many hospitals and research centres, and privacy laws, ethics rules and institutional policies usually keep it there. **Federated learning** brings the model to the data instead of the data to the model: each site trains the model on its own data, and only model updates and summary numbers leave the site. The patient data never moves.

MEDfl is an open-source Python package, built on [Flower](https://flower.ai), to run such studies from code. It has two modes:

| Mode | How it works | Use it for |
| --- | --- | --- |
| **Simulation** | All sites run on one computer. Networks, datasets, pipelines and results are stored in a database (SQLite by default). | Prototyping, benchmarks, methodological research |
| **Real-world** | A central server and remote clients communicate over the network. Each client reads its own local CSV file. | Studies across several institutions |

With MEDfl, you can:

<table>
  <tr>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/workflow.svg" width="24" height="24" alt=""><br>
      <b>Train federated models</b><br>
      Neural networks (PyTorch) and gradient-boosted trees (XGBoost), with Flower strategies such as FedAvg, FedAdam, FedYogi and FedProx.
    </td>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/flask-conical.svg" width="24" height="24" alt=""><br>
      <b>Simulate</b><br>
      Test an idea on your own computer and compare models and strategies before involving real sites.
    </td>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/network.svg" width="24" height="24" alt=""><br>
      <b>Deploy on real sites</b><br>
      The server sends the experiment settings to the clients. Each site runs a short client script, and its data stays local.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/sliders-horizontal.svg" width="24" height="24" alt=""><br>
      <b>Tune and transfer</b><br>
      Optimize hyperparameters with grid search or Optuna, and start federated training from a pretrained model.
    </td>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/shield-check.svg" width="24" height="24" alt=""><br>
      <b>Protect privacy</b><br>
      Train neural networks with differential privacy (DP-SGD, with Opacus).
    </td>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/chart-line.svg" width="24" height="24" alt=""><br>
      <b>Explain and evaluate</b><br>
      Federated SHAP, threshold optimization, and holdout tests with pooled metrics and a pooled ROC curve.
    </td>
  </tr>
</table>

> [!TIP]
> Prefer not to write code? The [MEDfl app](https://github.com/MEDomicsLab/MEDfl-app) puts this package behind a graphical interface.

## <a id="installation"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/package-open.svg" width="28" height="28" alt="" align="absmiddle"> Installation

### <a id="from-pypi"></a> From PyPI (recommended)

```bash
pip install medfl
```

In a real-world study, install MEDfl on the server and on every client computer, ideally with the same version everywhere.

### <a id="requirements"></a> Requirements

- Python 3.9 or later. We recommend a virtual environment.
- The dependencies, including Flower, PyTorch, Opacus, XGBoost and SHAP, are installed automatically. See [requirements.txt](https://github.com/MEDomicsLab/MEDfl/blob/main/requirements.txt) for the versions.

### <a id="from-source"></a> From source

<details>
<summary>Install the development version and run the tests</summary>

```bash
git clone https://github.com/MEDomicsLab/MEDfl.git
cd MEDfl
python -m venv fl-env
source fl-env/bin/activate      # Windows: fl-env\Scripts\activate
pip install -e .

pip install pytest
pytest tests/
```

</details>

## <a id="quick-start"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/flask-conical.svg" width="28" height="28" alt="" align="absmiddle"> Quick start

This example runs a real-world experiment with one server and two clients, all on your computer. It uses synthetic data.

**1. Create the data of two sites.** Save as `make_data.py` and run `python make_data.py`:

```python
import numpy as np
import pandas as pd

for site in (1, 2):
    rng = np.random.default_rng(site)
    df = pd.DataFrame({
        "age": rng.normal(60, 12, 400),
        "bmi": rng.normal(27, 4, 400),
        "glucose": rng.normal(110, 25, 400),
    })
    risk = 0.05 * (df["age"] - 60) + 0.04 * (df["glucose"] - 110)
    df["label"] = (risk + rng.normal(0, 1, 400) > 0).astype(int)
    df.to_csv(f"site_{site}.csv", index=False)
```

**2. Start the server.** Save as `server.py` and run `python server.py`:

```python
from MEDfl.rw.server import FederatedServer
from MEDfl.rw.xgboost import XGBoostStrategy

strategy = XGBoostStrategy(
    task="binary",
    features="age,bmi,glucose",
    target="label",
    local_num_boost_round=5,
    savingPath="./checkpoints",
)

server = FederatedServer(host="0.0.0.0", port=8080, num_rounds=3, strategy=strategy)
server.start()
```

**3. Start the clients.** Save as `client.py`, then run `python client.py site_1.csv` and `python client.py site_2.csv` in two other terminals:

```python
import sys

from MEDfl.rw.xgboost import XGBoostFlowerClient

XGBoostFlowerClient(server_address="127.0.0.1:8080", data_path=sys.argv[1]).start()
```

Training starts when both clients are connected. The server prints the metrics of each round and saves the global model in `checkpoints/`.

To run across real computers, replace `127.0.0.1` with the address of the server and give each client the path of its own CSV file.

> [!IMPORTANT]
> The connection is not encrypted by default. Before using real data, read [Securing the connection](https://medfl.readthedocs.io/en/latest/user_guide/realworld.html#securing-the-connection) and [Networking across institutions](https://medfl.readthedocs.io/en/latest/user_guide/networking.html).

## <a id="going-further"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/sliders-horizontal.svg" width="28" height="28" alt="" align="absmiddle"> Going further

<details>
<summary><b>Train a neural network, with optional differential privacy</b></summary>

Real-world neural networks support binary classification. On the server, use `Strategy` instead of `XGBoostStrategy`:

```python
from MEDfl.rw.server import FederatedServer
from MEDfl.rw.strategy import Strategy

strategy = Strategy(
    name="FedAvg",              # name of a Flower strategy
    features="age,bmi,glucose",
    target="label",
    local_epochs=3,
    optimizer_name="Adam",      # SGD, Adam or RMSprop
    learning_rate=0.001,
    model_architecture={"hidden_dims": [64, 32], "batchnorm": False},
    savingPath=".",             # must be an existing folder
)

FederatedServer(host="0.0.0.0", port=8080, num_rounds=5, strategy=strategy).start()
```

On each client, use `FlowerClient`. Leave out `dp_config` to train without differential privacy. With it, keep `"batchnorm": False` on the server: Opacus does not support batch normalization, which the default network uses.

```python
import sys

from MEDfl.rw.client import DPConfig, FlowerClient

FlowerClient(
    server_address="127.0.0.1:8080",
    data_path=sys.argv[1],
    dp_config=DPConfig(noise_multiplier=1.0, max_grad_norm=1.0, batch_size=32),
).start()
```

See [Differential privacy](https://medfl.readthedocs.io/en/latest/user_guide/differential_privacy.html).

</details>

<details>
<summary><b>Explain the final model with federated SHAP</b></summary>

Each client computes SHAP values on its own data and returns only summary statistics. The server combines them into a global feature importance.

```python
from MEDfl.LearningManager.shap import SHAPConfig

server = FederatedServer(
    host="0.0.0.0",
    port=8080,
    num_rounds=3,
    strategy=strategy,
    shap_config=SHAPConfig(enabled=True, explainer="tree"),  # "gradient" or "deep" for neural networks
)
server.start()
print(server.federated_shap_result)
```

See [Federated explainability](https://medfl.readthedocs.io/en/latest/user_guide/shap.html).

</details>

<details>
<summary><b>Test the final model on holdout data and optimize the threshold</b></summary>

Each client can keep a holdout CSV file that is never used for training. After the last round, the server combines the clients' confusion matrices and score histograms into pooled metrics and a pooled ROC curve. This works for binary classification.

```python
from MEDfl.rw.holdout import HoldoutConfig

server = FederatedServer(
    host="0.0.0.0",
    port=8080,
    num_rounds=3,
    strategy=strategy,
    holdout_config=HoldoutConfig(
        enabled=True,
        threshold_source="optimized",   # or "manual"
        threshold_criterion="youden",   # or "target_sensitivity"
    ),
)
server.start()
print(server.federated_holdout_result)
```

On each client, add `holdout_path="site_holdout.csv"`. The optimized threshold is chosen on the learning data, never on the holdout data.

See [Federated holdout testing](https://medfl.readthedocs.io/en/latest/user_guide/holdout.html).

</details>

<details>
<summary><b>Run a simulation on one computer</b></summary>

Simulation mode uses `MEDfl.NetManager` (networks, nodes, datasets) and `MEDfl.LearningManager` (models, strategies, server, pipelines, hyperparameter optimization). The [simulation tutorial](https://medfl.readthedocs.io/en/latest/simulation/tutorial.html) goes through a complete experiment, from the creation of the database to the results.

</details>

## <a id="documentation"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/book-open.svg" width="28" height="28" alt="" align="absmiddle"> Documentation

- **Start here**: [core concepts](https://medfl.readthedocs.io/en/latest/getting_started/concepts.html) and [quickstart](https://medfl.readthedocs.io/en/latest/getting_started/quickstart.html)
- **Real-world mode**: [deployment](https://medfl.readthedocs.io/en/latest/user_guide/realworld.html), [data splits](https://medfl.readthedocs.io/en/latest/user_guide/data_splits.html) and [networking](https://medfl.readthedocs.io/en/latest/user_guide/networking.html)
- **Simulation mode**: [overview](https://medfl.readthedocs.io/en/latest/simulation/index.html) and [tutorial](https://medfl.readthedocs.io/en/latest/simulation/tutorial.html)
- **Features**: [XGBoost](https://medfl.readthedocs.io/en/latest/user_guide/xgboost.html), [differential privacy](https://medfl.readthedocs.io/en/latest/user_guide/differential_privacy.html), [SHAP](https://medfl.readthedocs.io/en/latest/user_guide/shap.html) and [holdout testing](https://medfl.readthedocs.io/en/latest/user_guide/holdout.html)
- **Reference**: [API](https://medfl.readthedocs.io/en/latest/api/index.html) and [changelog](https://medfl.readthedocs.io/en/latest/changelog.html)
- **MEDfl app**: [app documentation](https://medomicslab.gitbook.io/medfl-app-docs)

## <a id="getting-help"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/life-buoy.svg" width="28" height="28" alt="" align="absmiddle"> Getting help

- **Bugs and feature requests**: open an issue on [GitHub Issues](https://github.com/MEDomicsLab/MEDfl/issues).
- **Questions and discussion**: join the [MEDomics Discord](https://discord.gg/ZbaGj8E6mP).

## <a id="contributing"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/handshake.svg" width="28" height="28" alt="" align="absmiddle"> Contributing

Contributions are welcome: bug reports, features, documentation and tutorials. See the [contributing guide](https://medfl.readthedocs.io/en/latest/contributing.html) for the development setup and the pull request workflow.

## <a id="citation"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/quote.svg" width="28" height="28" alt="" align="absmiddle"> Citation

If you use MEDfl in your research, please cite it using:

<!-- TODO: replace with the MEDfl reference (paper, DOI) when it is available -->

```bibtex
@misc{sahbi2026medfl,
  title  = {{MEDfl}: Federated Learning for Medicine},
  author = {Sahbi, Ouael and others},
  year   = {2026},
  url    = {https://github.com/MEDomicsLab/MEDfl}
}
```

## <a id="authors"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/network.svg" width="28" height="28" alt="" align="absmiddle"> Authors

- [Ouael Nedjem Eddine Sahbi](https://github.com/ouaelesi), Université de Sherbrooke
- [Haithem Lamri](https://github.com/HaithemLamri)
- [MEDomics-UdeS](https://www.medomics-udes.org/en/)

MEDfl is part of the MEDomicsLab initiative at the Université de Sherbrooke.

## <a id="license"></a><img src="https://raw.githubusercontent.com/MEDomicsLab/MEDfl/main/.github/assets/readme/scale.svg" width="28" height="28" alt="" align="absmiddle"> License

MEDfl is released under the [GNU General Public License v3.0](https://github.com/MEDomicsLab/MEDfl/blob/main/LICENSE).
