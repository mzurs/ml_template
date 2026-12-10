"""Model factory: configuration name -> concrete model instance.

As your research grows, add constructors for GBERT, ViT, CNNs, TabPFN, or other models.
The factory should select and initialize a model; it should not train or evaluate it.
"""

from ml_template.models.sklearn_models import make_logistic_regression, make_random_forest


def build_model(config: dict):
    """Instantiate a model using `model.name` and `model.params`."""
    model_config = config["model"]
    name = model_config["name"].lower()
    params = model_config.get("params", {})
    seed = int(config["training"].get("random_seed", config["data"].get("random_seed", 42)))

    factories = {
        "logistic_regression": make_logistic_regression,
        "random_forest": make_random_forest,
    }
    if name not in factories:
        supported = ", ".join(sorted(factories))
        raise ValueError(
            f"Unknown model {name!r}. Demo models: {supported}. "
            "Add another constructor to models/ and register it here."
        )
    return factories[name](params, seed)
