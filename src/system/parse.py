from .spec import DummySystem, DummyWriter
from .vm import VMSystem, VMWriter
from .asdn_writer import ASDNWriter
from .asdn_system import ASDNSystem

def get_system(**kwargs) -> DummySystem:
    MAP = {
        'dummy': DummySystem,
        'vm': VMSystem,
        'asdn': ASDNSystem,
    }
    # asdn_classify.yaml 与 asdn.yaml 均使用 VMSystem 训练循环
    __target__ = kwargs['__target__']
    assert __target__ in MAP, f"expect: [{','.join(MAP.keys())}], found: {__target__}"
    del kwargs['__target__']
    return MAP[__target__](**kwargs)

def get_writer(**kwargs) -> DummyWriter:
    MAP = {
        'dummy': DummyWriter,
        'vm': VMWriter,
        'asdn': ASDNWriter,
    }
    __target__ = kwargs['__target__']
    assert __target__ in MAP, f"expect: [{','.join(MAP.keys())}], found: {__target__}"
    del kwargs['__target__']
    return MAP[__target__](**kwargs)