import pytest
import torch

from hairesis import backend as hb
from hairesis.backend import capabilities


def test_detect_cpu_forced():
    be = hb.detect("cpu")
    assert be.kind == "cpu"
    assert be.device == torch.device("cpu")
    assert not be.is_accelerator


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        hb.detect("tpu")


def test_memory_info_cpu():
    mem = hb.info(hb.detect("cpu"))
    assert mem.total > 0 and mem.free > 0 and mem.usable > 0


def test_capabilities_cpu():
    caps = capabilities.probe(hb.detect("cpu"))
    assert caps.smoke_ok and caps.fp64 and caps.linalg_solve and caps.svd_lowrank


@pytest.mark.gpu
def test_capabilities_accelerator():
    be = hb.detect()
    if not be.is_accelerator:
        pytest.skip("no accelerator")
    caps = capabilities.probe(be)
    assert caps.smoke_ok, caps.errors
    assert caps.sdpa, caps.errors
