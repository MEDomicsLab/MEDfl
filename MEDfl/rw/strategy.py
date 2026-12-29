# File: MEDfl/rw/strategy.py

import os
import json
import numpy as np
import flwr as fl
from flwr.common import GetPropertiesIns, EvaluateIns
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
import time
from MEDfl.rw.model import Net, build_net, TRANSFER_CAPABILITIES


class IncompatibleClientError(RuntimeError):
    """A client cannot run the requested training (e.g. its MEDfl is too old for a pretrained simulation model)."""

import torch
from MEDfl.LearningManager.shap import (
    SHAPConfig,
    aggregate_federated_shap,
)
from MEDfl.rw.holdout import HoldoutConfig, finalize_federated_holdout

# ===================================================
# Custom metric aggregation functions
# ===================================================
def aggregate_fit_metrics(results):
    total = sum(n for n, _ in results)
    loss = sum(m.get("train_loss", 0.0) * n for n, m in results) / total
    acc = sum(m.get("train_accuracy", 0.0) * n for n, m in results) / total
    auc = sum(m.get("train_auc", 0.0) * n for n, m in results) / total
    return {"train_loss": loss, "train_accuracy": acc, "train_auc": auc}

def aggregate_eval_metrics(results):
    total = sum(n for n, _ in results)
    loss = sum(m.get("eval_loss", 0.0) * n for n, m in results) / total
    acc = sum(m.get("eval_accuracy", 0.0) * n for n, m in results) / total
    auc = sum(m.get("eval_auc", 0.0) * n for n, m in results) / total
    return {"eval_loss": loss, "eval_accuracy": acc, "eval_auc": auc}

# ===================================================
# Strategy Wrapper
# ===================================================
class Strategy:
    """
    Flower strategy wrapper for MEDfl real-world pipelines.

    It wraps any strategy of ``flwr.server.strategy`` (selected by ``name``) and adds:

    - the experiment configuration (schema, splits, hyperparameters) pushed to the
      clients at every round;
    - custom metric aggregation, and per-client and aggregated metric logging;
    - inspection of the client properties before each training round;
    - checkpoints of the global parameters every ``saveOnRounds`` rounds;
    - final-round federated SHAP and federated holdout test.

    Parameters
    ----------
    name : str
        Name of a Flower strategy class, e.g. ``"FedAvg"``, ``"FedAdam"``, ``"FedProx"``.
    features : str
        Comma-separated feature columns enforced on every client. Empty: all columns
        except the target.
    target : str
        Target column. Empty: the last column of each client CSV.
    val_fraction, test_fraction : float
        Default validation and test fractions on each client.
    split_mode : str
        ``"global"``: every client uses ``val_fraction`` / ``test_fraction``.
        ``"per_client"``: a client listed in ``client_fractions`` uses its own settings.
    client_fractions : dict, optional
        Per-client split settings keyed by client name (hostname, or ``MEDFL_AGENT_ID``),
        e.g. ``{"hospital-a": {"val_fraction": 0.1, "test_ids": [1, 2, 3]}}``. Allowed keys:
        ``val_fraction``, ``test_fraction``, ``test_ids`` (list or ``"1,2,3"``). When
        ``test_ids`` is given, that client's ``test_fraction`` is ignored.
    id_col : str
        Client column matched against ``test_ids``.
    savingPath : str
        Checkpoint directory. Empty: no checkpoint.
    saveOnRounds : int
        Save the global model every N rounds (and at the last round).
    shap_config : SHAPConfig, optional
        Final-round federated SHAP configuration.
    holdout_config : HoldoutConfig, optional
        Final-round federated holdout test configuration.
    model_architecture : dict, optional
        Architecture of the clients' Net (``hidden_dims``, ``batchnorm``, ``activation``, ``dropout``),
        e.g. the one of a pretrained simulation model. Default: MEDfl's default Net.
    preprocessing : dict, optional
        Preprocessing of a pretrained simulation model (``features``, ``fill_values``, ``mean``, ``scale``):
        the clients fill and standardize their features with it. Default: the client data is used as is.
    pos_weight : float
        Weight of the positive samples in the loss of the clients (training and evaluation). Default 1: no weighting.
    """

    def __init__(
        self,
        name="FedAvg",
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        initial_parameters=None,
        evaluate_fn=None,
        fit_metrics_aggregation_fn=None,
        evaluate_metrics_aggregation_fn=None,
        local_epochs=1,
        threshold=0.5,
        learning_rate=0.01,
        optimizer_name="SGD",
        savingPath="",
        saveOnRounds=3,
        total_rounds=3,
        features="",
        target="",
        val_fraction=0.10,
        test_fraction=0.10,
        # NEW: splitting control (added at the end to not break existing calls)
        split_mode="global",                  # "global" or "per_client"
        client_fractions=None,
        # NEW: id column for test_ids mapping
        id_col="id",
        # Optional post-training federated SHAP configuration
        shap_config=None,
        # Optional post-training federated holdout test configuration
        holdout_config=None,
        # Optional transfer learning from a simulation model (see MEDfl.rw.model)
        model_architecture=None,
        preprocessing=None,
        # Weight of the positive samples in the clients' loss
        pos_weight=1.0,
    ):
        self.name = name
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients
        self.initial_parameters = initial_parameters or []
        self.evaluate_fn = evaluate_fn

        self.fit_metrics_aggregation_fn = fit_metrics_aggregation_fn or aggregate_fit_metrics
        self.evaluate_metrics_aggregation_fn = evaluate_metrics_aggregation_fn or aggregate_eval_metrics

        # Dynamic hyperparams
        self.local_epochs = local_epochs
        self.threshold = threshold
        self.learning_rate = learning_rate
        self.optimizer_name = optimizer_name
        self.pos_weight = float(pos_weight)
        if not 0 < self.pos_weight < float("inf"):
            raise ValueError(f"pos_weight must be greater than 0 (got {pos_weight})")
        self.savingPath = savingPath
        self.saveOnRounds = saveOnRounds
        self.total_rounds = total_rounds
        self._features = features  # comma-separated or ""
        self._target = target      # or ""
        self._val_fraction = val_fraction
        self._test_fraction = test_fraction

        # NEW
        self.split_mode = split_mode
        self.client_fractions = client_fractions or {}
        self.id_col = id_col

        self.shap_config = (
            shap_config
            if shap_config is not None
            else SHAPConfig(enabled=False)
        )
        self.federated_shap_result = {
            "status": "disabled"
        }
        self.local_shap_results = []

        self.holdout_config = (
            holdout_config
            if holdout_config is not None
            else HoldoutConfig(enabled=False)
        )
        self.holdout_config.validate()
        self.federated_holdout_result = {
            "status": (
                "pending"
                if self.holdout_config.enabled
                else "disabled"
            )
        }

        self.model_architecture = model_architecture or None
        self.preprocessing = preprocessing or None

        self.strategy_object = None

    def _transfer_config(self):
        """Architecture / preprocessing settings for the clients (JSON strings: Flower configs carry scalars)."""
        cfg = {}
        if self.model_architecture:
            cfg["model_architecture_json"] = json.dumps(self.model_architecture)
        if self.preprocessing:
            cfg["preprocessing_json"] = json.dumps(self.preprocessing)
        return cfg

    def create_strategy(self):
        # 1) Pick the Flower Strategy class
        StrategyClass = getattr(fl.server.strategy, self.name)

        # 2) Define on_fit_config_fn _before_ instantiation (global defaults)
        def fit_config_fn(server_round):
            return {
                "local_epochs":   self.local_epochs,
                "threshold":      self.threshold,
                "learning_rate":  self.learning_rate,
                "optimizer":      self.optimizer_name,
                "pos_weight":     self.pos_weight,
                "features":       self._features,
                "target":         self._target,
                "val_fraction":   float(self._val_fraction),
                "test_fraction":  float(self._test_fraction),
                # NEW: always send id_col so clients know which column to use for test_ids
                "id_col":         self.id_col,
                **self._transfer_config(),
            }

        def evaluate_config_fn(server_round):
            """
            Send the ordinary dataset/schema configuration on every
            evaluation. Enable SHAP only on the last federated round.
            """
            is_final_round = (
                int(server_round) == int(self.total_rounds)
            )

            cfg = {
                "features": self._features,
                "target": self._target,
                "val_fraction": float(self._val_fraction),
                "test_fraction": float(self._test_fraction),
                "id_col": self.id_col,
                # a client can be initialized by an evaluation, before its first training
                "learning_rate": self.learning_rate,
                "optimizer": self.optimizer_name,
                "pos_weight": self.pos_weight,
                "shap_enabled": bool(
                    self.shap_config.enabled
                    and is_final_round
                ),
                **self._transfer_config(),
            }

            if self.holdout_config.enabled and is_final_round:
                cfg.update(self.holdout_config.to_evaluate_config())

            if cfg["shap_enabled"]:
                cfg.update(
                    {
                        "shap_explainer": (
                            self.shap_config.explainer
                        ),
                        "shap_data_split": (
                            self.shap_config.data_split
                        ),
                        "shap_background_size": int(
                            self.shap_config.background_size
                        ),
                        "shap_explanation_size": int(
                            self.shap_config.explanation_size
                        ),
                        "shap_random_seed": int(
                            self.shap_config.random_seed
                        ),
                        "shap_minimum_samples": int(
                            self.shap_config.minimum_samples
                        ),
                        # Flower configs are Scalar-only, so None is
                        # represented by a negative sentinel.
                        "shap_clipping_value": (
                            -1.0
                            if self.shap_config.clipping_value
                            is None
                            else float(
                                self.shap_config.clipping_value
                            )
                        ),
                        "shap_feature_names_json": json.dumps(
                            self.shap_config.feature_names or []
                        ),
                    }
                )

            return cfg

        # 3) Build params including on_fit_config_fn
        params = {
            "fraction_fit":                     self.fraction_fit,
            "fraction_evaluate":                self.fraction_evaluate,
            "min_fit_clients":                  self.min_fit_clients,
            "min_evaluate_clients":             self.min_evaluate_clients,
            "min_available_clients":            self.min_available_clients,
            "evaluate_fn":                      self.evaluate_fn,
            "on_fit_config_fn":                 fit_config_fn,
            "on_evaluate_config_fn":            evaluate_config_fn,
            "fit_metrics_aggregation_fn":       self.fit_metrics_aggregation_fn,
            "evaluate_metrics_aggregation_fn":  self.evaluate_metrics_aggregation_fn,
        }
        if self.initial_parameters:
            params["initial_parameters"] = fl.common.ndarrays_to_parameters(self.initial_parameters)
        else:
            # derive initial params from server-specified features
            feat_cols = [c.strip() for c in (self._features or "").split(",") if c.strip()]
            if not feat_cols:
                raise ValueError(
                    "No initial_parameters provided and 'features' is empty. "
                    "Provide Strategy(..., features='col1,col2,...') or pass initial_parameters."
                )
            input_dim = len(feat_cols)
            _model = build_net(input_dim, self.model_architecture)
            _arrays = [t.detach().cpu().numpy() for t in _model.state_dict().values()]
            params["initial_parameters"] = fl.common.ndarrays_to_parameters(_arrays)

        # 4) Instantiate the real Flower strategy
        strat = StrategyClass(**params)

        # 5) Wrap aggregate_fit for logging (prints unchanged)
        original_agg_fit = strat.aggregate_fit

        def logged_agg_fit(server_round, results, failures):
            print(f"\n[Server] 🔄 Round {server_round} - Client Training Metrics:")
            for i, (client_id, fit_res) in enumerate(results):
                print(f" CTM Round {server_round} Client:{client_id.cid}: {fit_res.metrics}")
            agg_params, metrics = original_agg_fit(server_round, results, failures)
            print(f"[Server] ✅ Round {server_round} - Aggregated Training Metrics: {metrics}\n")
            # save the model parameters if savingPath is set on each saveOnRounds 
            if self.savingPath and (
                (server_round % self.saveOnRounds == 0)
                or (self.total_rounds and server_round == self.total_rounds)
            ):
                arrays = fl.common.parameters_to_ndarrays(agg_params)
                # Determine filename: final_model on last round else round_{n}
                filename = (
                    f"round_{server_round}_final_model.npz"
                    if server_round == self.total_rounds
                    else f"round_{server_round}_model.npz"
                )
                filepath = os.path.join(self.savingPath, filename)
                np.savez(filepath, *arrays)
            return agg_params, metrics

        strat.aggregate_fit = logged_agg_fit

        # 6) Wrap aggregate_evaluate for logging (prints unchanged)
        original_agg_eval = strat.aggregate_evaluate

        def logged_agg_eval(server_round, results, failures):
            print(
                f"\n[Server] 📊 Round {server_round} - "
                "Client Evaluation Metrics:"
            )
            for i, (client_id, eval_res) in enumerate(results):
                print(
                    f" CEM Round {server_round} "
                    f"Client:{client_id.cid}: {eval_res.metrics}"
                )

            loss, metrics = original_agg_eval(
                server_round,
                results,
                failures,
            )

            print(
                f"[Server] ✅ Round {server_round} - "
                "Aggregated Evaluation Metrics:"
            )
            print(f"    Loss: {loss}, Metrics: {metrics}\n")

            is_final_round = (
                int(server_round) == int(self.total_rounds)
            )

            if self.shap_config.enabled and is_final_round:
                local_results = []
                shap_failures = []

                for client_proxy, eval_res in results:
                    client_metrics = eval_res.metrics or {}

                    if (
                        client_metrics.get("shap_status")
                        == "completed"
                        and client_metrics.get("shap_result")
                    ):
                        try:
                            local_result = json.loads(
                                client_metrics["shap_result"]
                            )
                            local_results.append(local_result)
                        except Exception as exc:
                            shap_failures.append(
                                {
                                    "client_id": client_proxy.cid,
                                    "error": (
                                        "Invalid SHAP JSON: "
                                        f"{exc}"
                                    ),
                                }
                            )
                    else:
                        shap_failures.append(
                            {
                                "client_id": client_proxy.cid,
                                "error": client_metrics.get(
                                    "shap_error",
                                    "No SHAP result returned",
                                ),
                            }
                        )

                self.local_shap_results = local_results

                if local_results:
                    try:
                        federated_result = (
                            aggregate_federated_shap(
                                client_results=local_results,
                                include_client_results=(
                                    self.shap_config
                                    .include_client_results
                                ),
                            )
                        )

                        federated_result["explainer"] = (
                            self.shap_config.explainer
                        )
                        federated_result["data_split"] = (
                            self.shap_config.data_split
                        )
                        federated_result["background_size"] = (
                            self.shap_config.background_size
                        )
                        federated_result[
                            "requested_explanation_size"
                        ] = (
                            self.shap_config.explanation_size
                        )

                        if shap_failures:
                            federated_result[
                                "failed_clients"
                            ] = shap_failures

                        self.federated_shap_result = (
                            federated_result
                        )

                        print(
                            "[Server/SHAP] Federated SHAP "
                            "completed:"
                        )
                        print(
                            json.dumps(
                                self.federated_shap_result,
                                indent=2,
                            ),
                            flush=True,
                        )

                    except Exception as exc:
                        self.federated_shap_result = {
                            "status": "failed",
                            "error": str(exc),
                            "failed_clients": shap_failures,
                        }
                        print(
                            "[Server/SHAP] Federated SHAP "
                            f"aggregation failed: {exc}",
                            flush=True,
                        )

                else:
                    self.federated_shap_result = {
                        "status": "failed",
                        "error": (
                            "SHAP was enabled but no client "
                            "returned a valid SHAP result."
                        ),
                        "failed_clients": shap_failures,
                    }
                    print(
                        "[Server/SHAP] No valid local SHAP "
                        "results were returned.",
                        flush=True,
                    )

            if self.holdout_config.enabled and is_final_round:
                self.federated_holdout_result = (
                    finalize_federated_holdout(
                        results,
                        failures,
                        self.holdout_config,
                        backend="pytorch",
                    )
                )

            return loss, metrics

        strat.aggregate_evaluate = logged_agg_eval

        # 6b) On the last round, federated SHAP and the holdout test should
        # run on every currently connected client, regardless of
        # fraction_evaluate.
        original_conf_eval = strat.configure_evaluate

        def wrapped_conf_eval(
            server_round,
            parameters,
            client_manager,
        ):
            # SHAP and the holdout test need every connected client
            is_final_shap_round = (
                (self.shap_config.enabled or self.holdout_config.enabled)
                and int(server_round) == int(self.total_rounds)
            )

            if not is_final_shap_round:
                return original_conf_eval(
                    server_round=server_round,
                    parameters=parameters,
                    client_manager=client_manager,
                )

            evaluate_ins = EvaluateIns(
                parameters=parameters,
                config=evaluate_config_fn(server_round),
            )

            available_clients = list(
                client_manager.all().values()
            )

            print(
                "[Server] Final round: requesting the final "
                f"evaluation from {len(available_clients)} connected "
                f"client(s) (SHAP: {self.shap_config.enabled}, "
                f"holdout: {self.holdout_config.enabled}).",
                flush=True,
            )

            return [
                (client, evaluate_ins)
                for client in available_clients
            ]

        strat.configure_evaluate = wrapped_conf_eval

        # 7) Wrap configure_fit to:
        #    - log client properties (unchanged)
        #    - apply split_mode/client_fractions to fit_ins.config (NEW)
        original_conf_fit = strat.configure_fit

        def wrapped_conf_fit(
            server_round,
            parameters,
            client_manager
        ):
            selected = original_conf_fit(
                server_round=server_round,
                parameters=parameters,
                client_manager=client_manager
            )

            ins = GetPropertiesIns(config={})

            for client, fit_ins in selected:
                hostname = None
                try:
                    props = client.get_properties(ins=ins, timeout=10.0, group_id=0)
                    print(f"\n📋 [Round {server_round}] Client {client.cid} Properties: {props.properties}")
                    hostname = props.properties.get("hostname", None)
                    # a client with an older MEDfl ignores the architecture/preprocessing and cannot train
                    # the pretrained model: stop with a clear message instead of a weight shape error
                    client_capabilities = set(str(props.properties.get("capabilities", "")).split(","))
                    if self._transfer_config() and not set(TRANSFER_CAPABILITIES.split(",")) <= client_capabilities:
                        raise IncompatibleClientError(
                            f"Client '{hostname or client.cid}' runs a MEDfl version that cannot use a pretrained "
                            f"simulation model. Update MEDfl on this client.")
                except IncompatibleClientError:
                    raise
                except Exception as e:
                    print(f"⚠️ Failed to get properties from {client.cid}: {e}")

                # Fallback: if no hostname returned, use Flower cid
                if not hostname:
                    hostname = client.cid

                # Keep same object
                cfg = fit_ins.config

                if self.split_mode == "per_client":
                    # Lookup by hostname (preferred) or cid
                    per_cfg = (
                        self.client_fractions.get(hostname)
                        or self.client_fractions.get(client.cid)
                        or {}
                    )

                    # val_fraction: per-client override if present
                    if "val_fraction" in per_cfg:
                        try:
                            cfg["val_fraction"] = float(per_cfg["val_fraction"])
                        except Exception:
                            pass  # keep existing if invalid

                    # test: prefer test_ids if provided
                    if "test_ids" in per_cfg and per_cfg["test_ids"]:
                        test_ids_val = per_cfg["test_ids"]
                        if isinstance(test_ids_val, (list, tuple, set)):
                            test_ids_str = ",".join(str(x) for x in test_ids_val)
                        else:
                            test_ids_str = str(test_ids_val)
                        cfg["test_ids"] = test_ids_str
                        # when using explicit IDs, do not force a test_fraction for this client
                        if "test_fraction" in cfg:
                            del cfg["test_fraction"]
                        # ensure id_col is sent so client can map IDs
                        cfg["id_col"] = self.id_col
                    else:
                        # no test_ids -> use per-client test_fraction if present
                        if "test_fraction" in per_cfg:
                            try:
                                cfg["test_fraction"] = float(per_cfg["test_fraction"])
                            except Exception:
                                pass  # keep existing if invalid
                        # if no test_ids: id_col not strictly required, leave as-is
                else:
                    # split_mode == "global": enforce global fractions, clear any test_ids
                    if "test_ids" in cfg:
                        del cfg["test_ids"]
                    cfg["val_fraction"] = float(self._val_fraction)
                    cfg["test_fraction"] = float(self._test_fraction)
                    # also send id_col so clients know column name if needed
                    cfg["id_col"] = self.id_col

            return selected

        strat.configure_fit = wrapped_conf_fit

        # 8) Save the ready-to-use strategy
        self.strategy_object = strat
