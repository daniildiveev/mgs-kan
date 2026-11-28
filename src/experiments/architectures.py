"""Size-matched regressors for the architecture benchmark."""

from math import comb, isqrt

from src.config import ModelSettings, WINDOW_SIZE
from src.models import make_model, parameter_count


BUDGETS = (4_000, 16_000, 64_000)
POINT_MODELS = ("mlp", "deep_mlp", "resnet", "additive_mgs_kan", "mgs_kan", "hypergraph_mgs_kan")
WINDOW_MODELS = ("mlp_window6", "gru_window6")
TEMPORAL_DATASETS = ("gas_turbine_nox", "gas_turbine_co", "appliances")


def _nearest_width(a: int, b: int, c: int, budget: int) -> int:
    """Closest positive integer width for a*w² + b*w + c parameters."""
    lower = max(1, (isqrt(b*b + 4*a*(budget-c)) - b) // (2*a))
    return min((lower, lower + 1), key=lambda w: abs(a*w*w + b*w + c - budget))


def fit_architecture(model: str, inputs: int, budget: int) -> ModelSettings:
    """Keep depth fixed. For KANs allocate roughly two single kernels per pair kernel."""
    if model in ("mlp", "mlp_window6"):
        n = WINDOW_SIZE * inputs if model == "mlp_window6" else inputs
        return ModelSettings(features=inputs, mlp_width=_nearest_width(1, n+3, 1, budget))
    if model == "deep_mlp":
        return ModelSettings(features=inputs, deep_depth=4, deep_width=_nearest_width(3, inputs+5, 1, budget))
    if model == "resnet":
        return ModelSettings(features=inputs, deep_depth=2, deep_width=_nearest_width(4, inputs+12, 1, budget))
    if model == "gru_window6":
        return ModelSettings(features=inputs, deep_width=_nearest_width(3, 3*inputs+7, 1, budget))
    single_cost = 3 * inputs
    remaining = budget - (inputs + 1)
    if model == "additive_mgs_kan":
        return ModelSettings(features=inputs, single_kernels=max(1, round(remaining / single_cost)))
    if model == "hypergraph_mgs_kan":
        remaining -= 10 * comb(inputs, 3)
    elif model != "mgs_kan":
        raise ValueError(f"Unknown architecture {model}")
    pair_cost = 6 * comb(inputs, 2)
    pairs = max(1, min(round(remaining / (pair_cost + 2*single_cost)),
                       (remaining - single_cost) // pair_cost))
    singles = max(1, round((remaining - pairs*pair_cost) / single_cost))
    return ModelSettings(features=inputs, single_kernels=singles, pair_kernels=pairs)


def count_parameters(model: str, settings: ModelSettings) -> int:
    # A fixed seed keeps the planning pass from consuming the notebook's RNG stream.
    return parameter_count(make_model(model, settings.model_copy(update={"init_seed": 0})))
