"""
Differential privacy settings of the simulation (Opacus, neural network models only).

The privacy budget (epsilon, delta) covers the WHOLE training: the noise is calibrated once, for every local step of
every round, so that a client that takes part in all the rounds spends exactly epsilon. Clients that take part in
fewer rounds spend less.
"""

from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

# The same accountant is used to calibrate the noise and to report the spent budget
ACCOUNTANT = "rdp"


@dataclass
class DPConfig:
    """
    Attributes:
        epsilon: total privacy budget of the training. Lower = stronger privacy, more noise, lower accuracy.
        delta: probability that the epsilon guarantee does not hold. Keep it well below 1 / (training rows of a client).
        max_grad_norm: each sample's gradient is clipped to this norm before the noise is added.
        noise_multiplier: computed by the server for each client (from epsilon, delta, rounds, epochs and batch size).
    """

    epsilon: float = 5.0
    delta: float = 1e-5
    max_grad_norm: float = 1.0
    noise_multiplier: Optional[float] = None

    def validate(self) -> None:
        if not self.epsilon or self.epsilon <= 0:
            raise ValueError(f"Differential privacy: epsilon must be greater than 0 (got {self.epsilon}).")
        if not self.delta or not 0 < self.delta < 1:
            raise ValueError(f"Differential privacy: delta must be between 0 and 1 (got {self.delta}).")
        if not self.max_grad_norm or self.max_grad_norm <= 0:
            raise ValueError(f"Differential privacy: the max grad norm must be greater than 0 (got {self.max_grad_norm}).")

    def to_dict(self) -> dict:
        return asdict(self)


def epsilon_spent(noise_multiplier: float, sample_rate: float, steps: int, delta: float) -> float:
    """Epsilon spent after `steps` noisy steps"""
    if steps <= 0:
        return 0.0
    accountant = RDPAccountant()
    accountant.history = [(noise_multiplier, sample_rate, steps)]
    return float(accountant.get_epsilon(delta))


def calibrate_clients(dp_config: DPConfig, num_batches: Dict[str, int], local_epochs: int, num_rounds: int) -> dict:
    """
    Noise multiplier of each client so that all its local steps over all the rounds spend dp_config.epsilon.

    Args:
        num_batches: number of batches of each client's train loader (Opacus samples each batch with rate 1 / num_batches)

    Returns:
        {"clients": {cid: DPConfig with its noise_multiplier}, "report": summary for the results}
    """
    dp_config.validate()
    clients = {}
    report_clients: List[dict] = []

    for cid, batches in num_batches.items():
        batches = max(int(batches), 1)
        sample_rate = 1.0 / batches
        steps_per_round = batches * int(local_epochs)
        try:
            noise_multiplier = float(
                get_noise_multiplier(
                    target_epsilon=float(dp_config.epsilon),
                    target_delta=float(dp_config.delta),
                    sample_rate=sample_rate,
                    steps=steps_per_round * int(num_rounds),
                    accountant=ACCOUNTANT,
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"Differential privacy: no noise level reaches epsilon={dp_config.epsilon} with delta={dp_config.delta} "
                f"for client {cid} ({exc}). Increase epsilon or delta."
            ) from exc

        clients[cid] = replace(dp_config, noise_multiplier=noise_multiplier)
        report_clients.append(
            {
                "cid": cid,
                "noise_multiplier": noise_multiplier,
                "sample_rate": sample_rate,
                "steps_per_round": steps_per_round,
                # budget spent by this client after each round, if it takes part in every round
                "epsilon_by_round": [
                    epsilon_spent(noise_multiplier, sample_rate, steps_per_round * round_number, dp_config.delta)
                    for round_number in range(1, int(num_rounds) + 1)
                ],
            }
        )

    return {
        "clients": clients,
        "report": {
            "epsilon": float(dp_config.epsilon),
            "delta": float(dp_config.delta),
            "max_grad_norm": float(dp_config.max_grad_norm),
            "accountant": ACCOUNTANT,
            "local_epochs": int(local_epochs),
            "num_rounds": int(num_rounds),
            "clients": report_clients,
        },
    }
