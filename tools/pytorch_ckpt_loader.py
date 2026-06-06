"""Load PyTorch / Lightning .ckpt without requiring torch (zip + pickle fallback)."""

import pickle
import sys
import types
import zipfile

import numpy as np


class _FakeStorage:
    def __init__(self, *args, **kwargs):
        self._data = b""

    @classmethod
    def _new_with_file(cls, f):
        return cls()

    @classmethod
    def _new_with_weak_ptr(cls, *args, **kwargs):
        return cls()

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) >= 3:
            payload = state[2]
            self._data = payload if isinstance(payload, (bytes, bytearray)) else b""
        elif isinstance(state, dict):
            self._data = state.get("data", b"")


class _FakeTensor:
    def __init__(self, *args, **kwargs):
        self.storage = _FakeStorage()
        self.shape = ()
        self.stride = ()
        self.storage_offset = 0
        self.dtype = np.float32

    def __setstate__(self, state):
        if isinstance(state, tuple):
            storage, storage_offset, size, stride = state[:4]
            self.storage = storage
            self.storage_offset = storage_offset
            self.shape = tuple(size)
            self.stride = tuple(stride)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        count = int(np.prod(self.shape)) if self.shape else 1
        dtype = self.dtype
        elem_size = np.dtype(dtype).itemsize
        offset = self.storage_offset * elem_size
        raw = self.storage._data[offset : offset + count * elem_size]
        if len(raw) >= count * elem_size:
            return np.frombuffer(raw[: count * elem_size], dtype=dtype).reshape(
                self.shape
            ).copy()
        return np.zeros(self.shape, dtype=dtype)


def _install_fake_torch():
    if "torch" in sys.modules and hasattr(sys.modules["torch"], "_utils"):
        return sys.modules["torch"]

    torch = types.ModuleType("torch")
    torch.Tensor = _FakeTensor
    for name, dtype in (
        ("FloatStorage", np.float32),
        ("HalfStorage", np.float16),
        ("LongStorage", np.int64),
        ("IntStorage", np.int32),
        ("DoubleStorage", np.float64),
        ("ByteStorage", np.uint8),
        ("CharStorage", np.int8),
        ("ShortStorage", np.int16),
        ("BoolStorage", np.bool_),
        ("BFloat16Storage", np.float16),
    ):
        storage_cls = type(name, (_FakeStorage,), {"dtype": dtype})
        setattr(torch, name, storage_cls)

    torch.storage = types.ModuleType("storage")
    torch.storage._StorageBase = _FakeStorage
    torch.storage.UntypedStorage = _FakeStorage
    torch._utils = types.ModuleType("_utils")

    def _rebuild_tensor_v2(
        storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None
    ):
        tensor = _FakeTensor()
        tensor.storage = storage
        tensor.storage_offset = storage_offset
        tensor.shape = tuple(size)
        tensor.stride = tuple(stride)
        tensor.dtype = getattr(storage, "dtype", np.float32)
        return tensor

    torch._utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    torch._utils._rebuild_tensor = lambda storage, storage_offset, size, stride: (
        _rebuild_tensor_v2(storage, storage_offset, size, stride, False, None)
    )

    sys.modules["torch"] = torch
    sys.modules["torch.storage"] = torch.storage
    sys.modules["torch._utils"] = torch._utils
    return torch


def _load_zip_ckpt(path: str):
    torch = _install_fake_torch()
    rebuild_tensor_v2 = torch._utils._rebuild_tensor_v2

    with zipfile.ZipFile(path) as archive:
        storage_map = {
            name.rsplit("/", 1)[-1]: archive.read(name)
            for name in archive.namelist()
            if name.startswith("archive/data/") and name != "archive/data.pkl"
        }

        class _CkptUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith("torch"):
                    if name == "_rebuild_tensor_v2":
                        return rebuild_tensor_v2
                    if "Storage" in name or name == "UntypedStorage":
                        if hasattr(torch, name):
                            return getattr(torch, name)
                        return _FakeStorage
                    if name == "Tensor":
                        return _FakeTensor
                    if hasattr(torch._utils, name):
                        return getattr(torch._utils, name)
                    if hasattr(torch, name):
                        return getattr(torch, name)
                    return _FakeTensor
                return super().find_class(module, name)

            def persistent_load(self, pid):
                if isinstance(pid, tuple) and pid[0] == "storage":
                    storage_cls = pid[1]
                    storage = storage_cls() if isinstance(storage_cls, type) else _FakeStorage()
                    storage._data = storage_map.get(str(pid[2]), b"")
                    if isinstance(storage_cls, type):
                        storage.dtype = getattr(storage_cls, "dtype", np.float32)
                    return storage
                raise pickle.UnpicklingError(f"unsupported persistent id: {pid}")

        with archive.open("archive/data.pkl") as handle:
            return _CkptUnpickler(handle).load()


def load_pytorch_checkpoint(path: str):
    try:
        import torch

        return torch.load(path, map_location="cpu")
    except ModuleNotFoundError:
        with open(path, "rb") as handle:
            if handle.read(2) == b"PK":
                return _load_zip_ckpt(path)
        _install_fake_torch()
        with open(path, "rb") as handle:
            return pickle.load(handle)
