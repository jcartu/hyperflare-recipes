# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU allocation-routing and exception ownership checks for Qwen preparation."""

import contextlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage
from hyperflare_recipes.recipes.qwen38 import bootstrap


class Routing:
    """Record allocator hooks while retaining the real storage context managers."""

    def __init__(self):
        self.events, self.active, self.counter = [], set(), 0

    def pool(self, *args):
        self.counter += 1
        return SimpleNamespace(id=(0, self.counter), allocator=lambda: object())

    def begin(self, device, pool):
        self.events.append(("begin", pool))
        self.active.add(pool)

    def end(self, device, pool):
        self.events.append(("end", pool))
        self.active.remove(pool)

    def release(self, device, pool):
        self.events.append(("release", pool))

    def storage(self):
        storage = CoreStorage.__new__(CoreStorage)
        storage.device = 0
        storage._allocator = self.pool()
        storage._preparation_pools = set()
        storage._retention_scope = False
        storage._enter_stacks = []
        storage._persistent_arena = None
        storage._persistent_model_owned = False
        storage.numeric_storage = contextlib.nullcontext()
        storage._scope = torch.cuda.use_mem_pool(self.pool(), device=0)
        storage.seal_low_window = lambda: self.events.append(("seal", 0))
        storage.host_allocate = lambda *args: None
        storage.peer_storage = None
        return storage

    def assert_scopes_closed_once(self):
        begins = [pool for event, pool in self.events if event == "begin"]
        ends = [pool for event, pool in self.events if event == "end"]
        releases = [pool for event, pool in self.events if event == "release"]
        assert len(begins) == 2
        assert sorted(ends) == sorted(releases) == sorted(begins)
        assert not self.active
        # Allocation routing returns to the parent before its storage scope exits.
        assert self.events.index(("end", begins[1])) < self.events.index(("end", begins[0]))


@pytest.fixture(autouse=True)
def routing(monkeypatch):
    hooks = Routing()
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CPU test initialized CUDA"))
    monkeypatch.setattr(torch.cuda, "MemPool", hooks.pool)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: hooks.events.append(("synchronize", 0)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: hooks.events.append(("empty-cache", 0)))
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *args, **kwargs: [])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    for target, replacement in (("_cuda_beginAllocateCurrentThreadToPool", hooks.begin),
            ("_cuda_endAllocateToPool", hooks.end), ("_cuda_releasePool", hooks.release)):
        monkeypatch.setattr(torch.cuda.memory, target, replacement)
    manifest = SimpleNamespace(
        metadata_sha256={"config.json": "config"},
        headers_sha256="headers",
        geometry=bootstrap.QWEN38_GEOMETRY,
    )
    monkeypatch.setattr(bootstrap, "inspect_qwen38_checkpoint", lambda snapshot: manifest)
    monkeypatch.setattr(bootstrap, "phase", lambda *args, **kwargs: contextlib.nullcontext())
    return hooks


def assert_failure_closes_routing(routing, failure):
    storage = routing.storage()
    try:
        with pytest.raises(type(failure)) as raised:
            with storage:
                bootstrap.prepare_model(Path("/unused"), bootstrap.PreparationConfig(), core_storage=storage)
        assert raised.value is failure
        # Keep the traceback alive: garbage collection must not restore routing.
        assert failure.__traceback__ is not None
        routing.assert_scopes_closed_once()
    finally:
        failure.__traceback__ = None


def test_weight_load_failure_closes_routing_with_exception_retained(monkeypatch, routing):
    failure = RuntimeError("injected weight load failure")

    def load(*args, **kwargs):
        raise failure

    monkeypatch.setattr(bootstrap.ModelWeights, "load", load)
    assert_failure_closes_routing(routing, failure)


@pytest.mark.parametrize("world_size", [2, 4])
def test_unified_expert_offload_omits_row_shard_replica(monkeypatch, tmp_path, world_size):
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

    cfg = bootstrap.PreparationConfig(devices=tuple(range(world_size)))
    params = replace(cfg.parameters, prefill_chunk=4096, stream_overlap=replace(cfg.parameters.stream_overlap, enabled=True))
    offload = replace(params.tiered_moe_offload, enabled=True)
    variants = offload.unified_export_variants(SimpleNamespace(lcm_shards=None), kernel_cache=tmp_path, staging_dir=tmp_path)

    class WeightRequest(Exception):
        pass

    def load(*args, include_replicated_row_shard, **kwargs):
        raise WeightRequest(include_replicated_row_shard)

    monkeypatch.setattr(bootstrap.ModelWeights, "load", load)
    monkeypatch.setattr(TieredMoeAttachment, "configure", lambda p, **kw: SimpleNamespace(
        packer=object() if p.enabled else None, close=lambda: None,
    ))
    requests = {}
    for variant in variants:
        config = replace(cfg, parameters=replace(params, tiered_moe_offload=variant.group))
        with pytest.raises(WeightRequest) as request:
            bootstrap.prepare_model(tmp_path, config, group=object())
        requests[variant.label], = request.value.args
    assert requests == {"resident": True, "offload": False}


def test_construction_failure_closes_routing_after_owner_cleanup(monkeypatch, routing):
    failure = RuntimeError("injected model-state construction failure")
    owners = []
    session = SimpleNamespace(__enter__=lambda: None, close=lambda: owners.append("session"))
    table = SimpleNamespace(close=lambda: owners.append("table"))
    monkeypatch.setattr(bootstrap.ModelWeights, "load", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap.PLETable, "load", lambda *args, **kwargs: table)
    monkeypatch.setattr(bootstrap, "preparation_session", lambda *args, **kwargs: session)

    @contextlib.contextmanager
    def phase(progress, label, **kwargs):
        if label == "Allocate model state":
            raise failure
        yield

    monkeypatch.setattr(bootstrap, "phase", phase)
    assert_failure_closes_routing(routing, failure)
    assert owners == ["session", "table"]


def test_prepare_model_forwards_arguments_under_no_grad(monkeypatch, routing):
    result, config = object(), object()
    snapshot, progress, group, storage = (object() for _ in range(4))

    def prepare(actual_snapshot, actual_config, **kwargs):
        assert actual_snapshot is snapshot and actual_config is config
        assert not torch.is_grad_enabled()
        assert kwargs == dict(progress=progress, compile_decoder=False, rank=2,
            group=group, core_storage=storage)
        return result

    monkeypatch.setattr(bootstrap, "_prepare_model", prepare)
    assert bootstrap.prepare_model(snapshot, config, progress=progress, compile_decoder=False,
        rank=2, group=group, core_storage=storage) is result
    assert routing.events == []


def test_online_mxfp8_all_replaces_lm_head_inside_loading_transient_scope(monkeypatch, routing):
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
    from ignition.parameters import SpeculationParameters

    bf16_head = torch.ones((64, 128), dtype=torch.bfloat16)
    lm_head_module = SimpleNamespace(weight=torch.nn.Parameter(bf16_head, requires_grad=False))
    tree = SimpleNamespace(lm_head=lm_head_module)
    fake_weights = SimpleNamespace(tree=tree, lm_head=None, allocated_bytes=bf16_head.nbytes, steering=None)

    class _FakeTargetHead:
        def __init__(self):
            self.weight = SimpleNamespace(
                values=torch.zeros((64, 128), dtype=torch.float8_e4m3fn),
                scale_rows=torch.zeros((64, 4), dtype=torch.uint8),
                scale_mma=None,
            )

    target_head = _FakeTargetHead()
    observations = {}
    stop = RuntimeError("stop after loading transient scope")

    def fake_load(*args, **kwargs):
        observations["load_online_mxfp8"] = kwargs["online_mxfp8"]
        observations["active_pools_during_load"] = len(routing.active)
        return fake_weights

    def fake_mxfp8_draft_head(weight):
        observations["quantized_same_head"] = weight is lm_head_module.weight
        observations["active_pools_during_quantize"] = len(routing.active)
        return target_head

    def fake_replace(obj, **updates):
        for key, value in updates.items():
            setattr(obj, key, value)
        return obj

    def stop_at_bind_weights(weights, **kwargs):
        observations["lm_head_device_after_load_scope"] = weights.tree.lm_head.weight.device.type
        observations["bound_lm_head_after_load_scope"] = weights.lm_head is target_head
        observations["active_pools_after_load_scope"] = len(routing.active)
        raise stop

    monkeypatch.setattr(bootstrap.ModelWeights, "load", fake_load)
    monkeypatch.setattr(vocab_mod, "mxfp8_draft_head", fake_mxfp8_draft_head)
    monkeypatch.setattr(bootstrap, "replace", fake_replace)
    monkeypatch.setattr(
        "hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment.configure",
        classmethod(lambda cls, *args, **kwargs: SimpleNamespace(packer=None, bind_weights=stop_at_bind_weights)),
    )

    from dataclasses import replace as dc_replace

    default_params = Qwen38Parameters()
    params = dc_replace(
        default_params,
        speculation=SpeculationParameters(draft_tokens=7, method="dflash2"),
        online_mxfp8=dc_replace(default_params.online_mxfp8, enabled=True, scope="all"),
    )
    config = bootstrap.PreparationConfig(parameters=params, draft_snapshot=Path("/unused-draft"))
    storage = routing.storage()
    with pytest.raises(RuntimeError) as raised:
        with storage:
            bootstrap.prepare_model(Path("/unused"), config, core_storage=storage)
    assert raised.value is stop
    assert observations == {
        "load_online_mxfp8": True,
        "active_pools_during_load": 2,
        "quantized_same_head": True,
        "active_pools_during_quantize": 2,
        "lm_head_device_after_load_scope": "meta",
        "bound_lm_head_after_load_scope": True,
        "active_pools_after_load_scope": 1,
    }
    routing.assert_scopes_closed_once()
