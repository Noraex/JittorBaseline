from .asdn_system import ASDNSystem, ASDNWriter
from .spec import DummySystem, DummyWriter


def get_system(**kwargs) -> DummySystem:
    mapping = {
        "dummy": DummySystem,
        "asdn": ASDNSystem,
    }
    target = kwargs["__target__"]
    assert target in mapping, f"expect: [{','.join(mapping.keys())}], found: {target}"
    del kwargs["__target__"]
    return mapping[target](**kwargs)


def get_writer(**kwargs) -> DummyWriter:
    mapping = {
        "dummy": DummyWriter,
        "asdn": ASDNWriter,
    }
    target = kwargs["__target__"]
    assert target in mapping, f"expect: [{','.join(mapping.keys())}], found: {target}"
    del kwargs["__target__"]
    return mapping[target](**kwargs)
