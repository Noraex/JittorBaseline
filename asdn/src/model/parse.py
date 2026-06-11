from .asdn import ASDNModule
from .classifier import ASDNClassifierModule
from .spec import ModelSpec


def get_model(model_config, **kwargs) -> ModelSpec:
    mapping = {
        "ASDNModule": ASDNModule,
        "ASDNClassifierModule": ASDNClassifierModule,
    }
    target = model_config["__target__"]
    del model_config["__target__"]
    assert target in mapping, f"expect: [{','.join(mapping.keys())}], found: {target}"
    return mapping[target](model_config=model_config, **kwargs)
