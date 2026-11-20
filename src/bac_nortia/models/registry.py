"""Model registry: string name → class mapping."""

from __future__ import annotations

from bac_nortia.models.base import BaseModel


MODEL_REGISTRY: dict[str, type[BaseModel]] = {}


def _register():
    from bac_nortia.models.xgboost import XGBoostModel
    from bac_nortia.models.catboost import CatBoostModel
    from bac_nortia.models.lightgbm import LightGBMModel
    from bac_nortia.models.tabpfn import TabPFNModel
    from bac_nortia.models.tabnet import TabNetModel
    from bac_nortia.models.tabicl import TabICLModel

    MODEL_REGISTRY.update({
        "xgboost": XGBoostModel,
        "catboost": CatBoostModel,
        "lightgbm": LightGBMModel,
        "tabpfn": TabPFNModel,
        "tabnet": TabNetModel,
        "tabicl": TabICLModel,
    })


def get_model(name: str, task_type: str = "binary", seed: int = 42, **kwargs) -> BaseModel:
    """Instantiate a model by name."""
    if not MODEL_REGISTRY:
        _register()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](task_type=task_type, seed=seed, **kwargs)
