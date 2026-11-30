import json
import os
import tempfile
from typing import Any, Dict, Optional

import flwr as fl
import xgboost as xgb
from flwr.common import Parameters

from .config import XGBoostConfig
from .metrics import aggregate_weighted_metrics
from .serialization import (
    XGBOOST_TENSOR_TYPE,
    booster_to_parameters,
    parameters_to_booster,
    save_booster,
)

class XGBoostSimulationStrategy:
    """
    Strategy wrapper for MEDfl real-world federated XGBoost.

    This class follows the same high-level contract as the existing MEDfl
    Strategy wrapper:

        - it exposes create_strategy();
        - it stores the Flower strategy in self.strategy_object;
        - it can be passed directly into FederatedServer.

    First supported mode:

        - bagging-style federated XGBoost using Flower strategy hooks.

    Notes
    -----
    This implementation is conservative and non-invasive:

      - It does not modify the existing PyTorch FedAvg/FedAdam/FedYogi path.
      - It uses Flower Parameters containing serialized XGBoost boosters.
      - It saves XGBoost models as .ubj files instead of .npz files.
    """

    def __init__(
        self,
        mode="bagging",
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        task="binary",
        num_classes=None,
        xgb_params=None,
        local_num_boost_round=10,
        threshold=0.5,
        savingPath="",
        save_on_rounds=1,
        total_rounds=3,
    ):
        self.name = "FedXgbBagging"
        self.mode = mode

        if self.mode != "bagging":
            raise ValueError(
                "Only mode='bagging' is implemented in this first integration. "
                "Cyclic mode should be added after bagging is stable."
            )

        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients

        self.task = task    
        self.num_classes = num_classes
        self.threshold = threshold
        self.savingPath = savingPath
        self.save_on_rounds = save_on_rounds

        config = XGBoostConfig(
            task=task,
            mode=mode,
            local_num_boost_round=local_num_boost_round,
            params=xgb_params or {},
            num_classes=num_classes,
        )

        self.xgb_params = config.build_params()
        self.local_num_boost_round = local_num_boost_round

        self.strategy_object = None
        self.current_booster = None
        self.current_num_trees = 0

        self.round_history = []
        self.client_fit_history = {}
        self.client_evaluation_history = {}

      
        self.total_rounds = total_rounds

        self.strategy_object = None
        self.current_booster: Optional[xgb.Booster] = None
        self.current_num_trees: int = 0

    def create_strategy(self) -> None:
        def fit_config_fn(server_round: int):
            return {
                "backend": "xgboost",
                "server_round": int(server_round),
                "mode": self.mode,
                "task": self.task,
                "threshold": float(self.threshold),
                "local_num_boost_round": int(
                    self.local_num_boost_round
                ),
                "xgb_params": json.dumps(
                    self.xgb_params
                ),
            }

        def evaluate_config_fn(server_round: int):
            return {
                "backend": "xgboost",
                "server_round": int(server_round),
                "task": self.task,
                "threshold": float(self.threshold),
            }

        strategy = fl.server.strategy.FedAvg(
            fraction_fit=self.fraction_fit,
            fraction_evaluate=self.fraction_evaluate,
            min_fit_clients=self.min_fit_clients,
            min_evaluate_clients=(
                self.min_evaluate_clients
            ),
            min_available_clients=(
                self.min_available_clients
            ),
            on_fit_config_fn=fit_config_fn,
            on_evaluate_config_fn=(
                evaluate_config_fn
            ),
            fit_metrics_aggregation_fn=(
                aggregate_weighted_metrics
            ),
            evaluate_metrics_aggregation_fn=(
                aggregate_weighted_metrics
            ),
            initial_parameters=Parameters(
                tensors=[],
                tensor_type=XGBOOST_TENSOR_TYPE,
            ),
        )

        self._wrap_aggregate_fit(strategy)
        self._wrap_aggregate_evaluate(strategy)

        self.strategy_object = strategy
    def _wrap_aggregate_fit(self, strategy) -> None:
        """
        Wrap aggregate_fit for XGBoost.

        IMPORTANT:
        XGBoost boosters are NOT NumPy tensors.
        Therefore we MUST NOT call FedAvg tensor aggregation.

        Current strategy:
        - select the booster from the client with the largest dataset
        - aggregate only metrics manually
        - save the selected booster
        """

        def wrapped_aggregate_fit(server_round, results, failures):
            print(f"\n[Server/XGBoost] 🔄 Round {server_round} - Client Training Metrics:")

            for client, fit_res in results:
                print(
                    f" XGB CTM Round {server_round} "
                    f"Client:{client.cid}: {fit_res.metrics}"
                )

            if failures:
                print(f"[Server/XGBoost] ⚠️ Round {server_round} failures: {failures}")

            if not results:
                print("[Server/XGBoost] No fit results received.")
                return None, {}

            # Aggregate metrics manually, same as before.
            metric_results = []

            for _, fit_res in results:
                metric_results.append(
                    (
                        fit_res.num_examples,
                        fit_res.metrics,
                    )
                )

            metrics = aggregate_weighted_metrics(metric_results)

            previous_num_trees = int(self.current_num_trees)
            new_local_boosters = []

            print(
                f"[Server/XGBoost] Previous global tree count before round "
                f"{server_round}: {previous_num_trees}"
            )

            for client, fit_res in results:
                client_booster = parameters_to_booster(fit_res.parameters)

                if client_booster is None:
                    print(
                        f"[Server/XGBoost] Client {client.cid} returned no booster. Skipping."
                    )
                    continue

                client_total_trees = self._num_boosted_rounds(client_booster)

                print(
                    f"[Server/XGBoost] Client {client.cid} returned booster with "
                    f"{client_total_trees} trees."
                )

                # In round 1, previous_num_trees is 0, so this keeps all local trees.
                # In later rounds, this keeps only the new trees added by the client.
                new_trees_booster = self._slice_new_trees(
                    client_booster=client_booster,
                    previous_num_trees=previous_num_trees,
                )

                if new_trees_booster is None:
                    continue

                new_tree_count = self._num_boosted_rounds(new_trees_booster)

                print(
                    f"[Server/XGBoost] Client {client.cid} contributed "
                    f"{new_tree_count} new trees."
                )

                new_local_boosters.append((new_trees_booster, fit_res.num_examples))

            if not new_local_boosters:
                print(
                    "[Server/XGBoost] No new local trees received. "
                    "Keeping previous global booster."
                )

                if self.current_booster is None:
                    return None, metrics

                agg_parameters = booster_to_parameters(self.current_booster)
                return agg_parameters, metrics

            # Bagging adds the average of the clients' corrections, not their sum: every client starts from the
            # same global model, so adding all their trees as they are applies the correction once per client
            # (e.g. 9x with 9 clients) and the model overshoots and diverges.
            total_examples = sum(max(int(num_examples or 0), 0) for _, num_examples in new_local_boosters)
            scaled_boosters = []

            for new_trees_booster, num_examples in new_local_boosters:
                if total_examples > 0:
                    weight = max(int(num_examples or 0), 0) / total_examples
                else:
                    weight = 1.0 / len(new_local_boosters)

                scaled_booster = self._scale_leaf_values(new_trees_booster, weight)

                if scaled_booster is None:
                    print("[Server/XGBoost] Failed to weight the client trees.")
                    return None, metrics

                scaled_boosters.append(scaled_booster)

            boosters_to_combine = []

            if self.current_booster is not None:
                boosters_to_combine.append(self.current_booster)

            boosters_to_combine.extend(scaled_boosters)

            combined_booster = self._combine_boosters_by_json(boosters_to_combine)

            if combined_booster is None:
                print("[Server/XGBoost] Failed to combine boosters.")
                return None, metrics

            self.current_booster = combined_booster
            self.current_num_trees = self._num_boosted_rounds(combined_booster)

            print(
                f"[Server/XGBoost] ✅ Round {server_round} - Flower-style bagging aggregation done."
            )
            print(
                f"[Server/XGBoost] Global booster now has {self.current_num_trees} trees."
            )
            print(f"[Server/XGBoost] Aggregated metrics: {metrics}\n")

            # Optional: print importance directly, no saving required.
            if server_round == self.total_rounds:
                self._print_feature_importance(combined_booster, server_round)

            agg_parameters = booster_to_parameters(combined_booster)

            self.round_history.append(
            {
                "round": int(server_round),
                "num_fit_clients": len(results),
                "num_failures": len(failures),
                "global_num_trees": int(
                    self.current_num_trees
                ),
                **metrics,
            }
)

            # Optional: keep your existing save behavior if savingPath is provided.
            self._save_if_needed(server_round, agg_parameters)

            return agg_parameters, metrics
        strategy.aggregate_fit = wrapped_aggregate_fit


    def _wrap_aggregate_evaluate(self, strategy) -> None:
        """
        Wrap aggregate_evaluate for logging.
        """

        original_aggregate_evaluate = strategy.aggregate_evaluate

        def wrapped_aggregate_evaluate(server_round, results, failures):
            print(f"\n[Server/XGBoost] 📊 Round {server_round} - Client Evaluation Metrics:")

            for client, eval_res in results:
                print(
                    f" XGB CEM Round {server_round} "
                    f"Client:{client.cid}: {eval_res.metrics}"
                )

            loss, metrics = original_aggregate_evaluate(server_round, results, failures)

            print(f"[Server/XGBoost] ✅ Round {server_round} - Aggregated Evaluation:")
            print(f"    Loss: {loss}, Metrics: {metrics}\n")

            return loss, metrics

        strategy.aggregate_evaluate = wrapped_aggregate_evaluate

    def _save_if_needed(self, server_round: int, parameters: Parameters) -> None:
        """
        Save XGBoost model as .ubj.
        """

        if not self.savingPath:
            return

        should_save = (
            server_round % self.save_on_rounds == 0
            or server_round == self.total_rounds
        )

        if not should_save:
            return

        os.makedirs(self.savingPath, exist_ok=True)

        booster = parameters_to_booster(parameters)

        if booster is None:
            print("[Server/XGBoost] No booster to save.")
            return

        filename = (
            f"round_{server_round}_final_model.ubj"
            if server_round == self.total_rounds
            else f"round_{server_round}_model.ubj"
        )

        filepath = os.path.join(self.savingPath, filename)

        save_booster(booster, filepath)

        print(f"[Server/XGBoost] 💾 Saved booster to: {filepath}")
    def _num_boosted_rounds(self, booster: xgb.Booster) -> int:
        """
        Return the number of boosted rounds/trees in the booster.
        """
        try:
            return int(booster.num_boosted_rounds())
        except Exception:
            try:
                return len(booster.get_dump())
            except Exception:
                return 0


    def _slice_new_trees(
        self,
        client_booster: xgb.Booster,
        previous_num_trees: int,
    ) -> Optional[xgb.Booster]:
        """
        Extract only the trees added by the client in this round.

        Client booster = previous global booster + new local trees.
        We keep only new local trees.
        """

        total_trees = self._num_boosted_rounds(client_booster)

        if total_trees <= previous_num_trees:
            print(
                "[Server/XGBoost] Client booster has no new trees. "
                f"total_trees={total_trees}, previous_num_trees={previous_num_trees}"
            )
            return None

        try:
            return client_booster[previous_num_trees:total_trees]
        except Exception as exc:
            print(f"[Server/XGBoost] Failed to slice new trees: {exc}")
            return None


    def _booster_to_raw_bytes(self, booster: xgb.Booster) -> bytes:
        """
        Serialize booster to raw UBJ bytes.
        """
        with tempfile.NamedTemporaryFile(suffix=".ubj", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            booster.save_model(tmp_path)
            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass


    def _booster_from_raw_bytes(self, raw: bytes) -> Optional[xgb.Booster]:
        """
        Deserialize booster from raw UBJ bytes.
        """
        if not raw:
            return None

        with tempfile.NamedTemporaryFile(suffix=".ubj", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(raw)

        try:
            booster = xgb.Booster()
            booster.load_model(tmp_path)
            return booster
        except Exception as exc:
            print(f"[Server/XGBoost] Failed to load booster from bytes: {exc}")
            return None
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    def _scale_leaf_values(
        self,
        booster: xgb.Booster,
        factor: float,
    ) -> Optional[xgb.Booster]:
        """
        Multiply every leaf value of the booster by factor, so its trees add factor x their prediction.
        """
        if factor == 1.0:
            return booster

        try:
            raw_json = booster.save_raw(raw_format="json")
            if isinstance(raw_json, bytes):
                raw_json = raw_json.decode("utf-8")
            model = json.loads(raw_json)

            for tree in model["learner"]["gradient_booster"]["model"]["trees"]:
                left_children = tree["left_children"]
                # a leaf stores its value in split_conditions
                tree["split_conditions"] = [
                    value * factor if left_children[node] == -1 else value
                    for node, value in enumerate(tree["split_conditions"])
                ]
                tree["base_weights"] = [weight * factor for weight in tree["base_weights"]]

            scaled = xgb.Booster()
            scaled.load_model(bytearray(json.dumps(model).encode("utf-8")))
            return scaled
        except Exception as exc:
            print(f"[Server/XGBoost] Failed to scale the leaf values: {exc}")
            return None

    def _combine_boosters_by_json(
        self,
        boosters: list[xgb.Booster],
    ) -> Optional[xgb.Booster]:
        """
        Combine multiple XGBoost boosters by concatenating their trees.

        Fixes:
        - updates trees
        - updates tree_info
        - updates gbtree_model_param["num_trees"]
        - updates iteration_indptr

        This is the missing part that caused:
        Check failed: model.iteration_indptr.back() == model.param.num_trees
        """

        boosters = [b for b in boosters if b is not None]

        if not boosters:
            return None

        if len(boosters) == 1:
            return boosters[0]

        model_jsons = []

        for booster in boosters:
            raw_json = booster.save_raw(raw_format="json")
            if isinstance(raw_json, bytes):
                raw_json = raw_json.decode("utf-8")
            model_jsons.append(json.loads(raw_json))

        base = model_jsons[0]

        base_model = base["learner"]["gradient_booster"]["model"]
        base_trees = base_model["trees"]
        base_tree_info = base_model["tree_info"]

        # Start from the base model iteration structure
        base_iteration_indptr = base_model.get("iteration_indptr", None)

        if base_iteration_indptr is None:
            # Safe fallback for binary/regression: one tree per iteration
            combined_iteration_indptr = list(range(0, len(base_trees) + 1))
        else:
            combined_iteration_indptr = list(base_iteration_indptr)

        next_tree_id = len(base_trees)

        for extra in model_jsons[1:]:
            extra_model = extra["learner"]["gradient_booster"]["model"]

            extra_trees = extra_model["trees"]
            extra_tree_info = extra_model["tree_info"]

            # Append trees and reassign IDs
            for tree in extra_trees:
                tree["id"] = next_tree_id
                base_trees.append(tree)
                next_tree_id += 1

            # Append tree_info
            base_tree_info.extend(extra_tree_info)

            # Append iteration_indptr correctly
            extra_iteration_indptr = extra_model.get("iteration_indptr", None)

            if extra_iteration_indptr is None:
                # Fallback: one tree per boosting iteration
                extra_iteration_indptr = list(range(0, len(extra_trees) + 1))

            offset = combined_iteration_indptr[-1]

            # Skip the first 0 from the extra booster
            for ptr in extra_iteration_indptr[1:]:
                combined_iteration_indptr.append(offset + ptr)

        # Write back merged model fields
        base_model["trees"] = base_trees
        base_model["tree_info"] = base_tree_info
        base_model["iteration_indptr"] = combined_iteration_indptr

        # Update num_trees
        if "gbtree_model_param" in base_model:
            base_model["gbtree_model_param"]["num_trees"] = str(len(base_trees))

        # Save/load to validate the merged model
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp_path = tmp.name
            json.dump(base, tmp)

        try:
            combined = xgb.Booster()
            combined.load_model(tmp_path)
            return combined
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    def _print_feature_importance(
        self,
        booster: xgb.Booster,
        server_round: int,
    ) -> None:
        """
        Print feature importance for the current global booster.
        """
        if booster is None:
            return

        importance_gain = booster.get_score(importance_type="gain")
        importance_weight = booster.get_score(importance_type="weight")
        importance_cover = booster.get_score(importance_type="cover")

        print(f"\n[Server/XGBoost] 📊 Round {server_round} Global Feature Importance - Gain:")
        print(importance_gain)

        print(f"[Server/XGBoost] 📊 Round {server_round} Global Feature Importance - Weight:")
        print(importance_weight)

        print(f"[Server/XGBoost] 📊 Round {server_round} Global Feature Importance - Cover:")
        print(importance_cover)