# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for shared export-disposable scratch verification."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import pytest
import torch

from qualify.disposable_verify import (
    assert_disposable_ranges_disjoint,
    check_disposable_ranges_disjoint_from_buffers,
    clone_output_tree,
    collect_export_zero_ranges,
    default_compare_outputs,
    fill_disposable_ranges,
    normalize_disposable_ranges,
    verify_graph_catalog_export_zeroing,
    verify_prepared_model_export_zeroing,
    zero_export_disposable_ranges,
)


def _cpu_memset(address: int, fill_byte: int, size: int) -> None:
    ctypes.memset(address, fill_byte, size)


def test_normalize_disposable_ranges_sorts_merges_and_drops_empty():
    ranges = [
        (0x3000, 0x100),
        (0x1000, 0x0),
        (0x1200, 0x200),
        (0x1000, 0x200),  # adjacent to 0x1200..0x1400
        (0x1100, 0x180),  # fully inside 0x1000..0x1400
        (0x3080, 0x100),  # overlaps 0x3000..0x3100 -> 0x3000..0x3180
    ]
    assert normalize_disposable_ranges(ranges) == (
        (0x1000, 0x400),
        (0x3000, 0x180),
    )
    assert normalize_disposable_ranges([]) == ()
    assert normalize_disposable_ranges([(0x1000, 0), (0, 0)]) == ()


@pytest.mark.parametrize(
    "bad",
    [
        [(0, 16)],
        [(-1, 16)],
        [(0x1000, -4)],
        [(True, 16)],
        [(0x1000, True)],
        [(0xFFFF_FFFF_FFFF_FFF0, 0x20)],
    ],
)
def test_normalize_disposable_ranges_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        normalize_disposable_ranges(bad)


def test_normalize_disposable_ranges_rejects_bad_shape():
    with pytest.raises(TypeError):
        normalize_disposable_ranges([(0x1000,)])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        normalize_disposable_ranges([[0x1000, 16]])  # type: ignore[list-item]


def test_collect_export_zero_ranges_excludes_dynamic_and_adds_storage_pools():
    prepared = SimpleNamespace(
        export_zero_ranges=(
            (0x1000, 0x200),
            (0x5000, 0x400),  # inside dynamic region -> excluded
            (0x9000, 0x100),
        )
    )
    storage = SimpleNamespace(
        dynamic_regions=(SimpleNamespace(address=0x4000, extent=0x2000),),
        graph_pool=SimpleNamespace(
            snapshot=lambda include_traces=False: [
                {"address": 0x1200, "total_size": 0x100},  # adjacent to 0x1000..0x1200
            ]
        ),
        unused_ranges=lambda: [(0xA000, 0xA200)],
    )
    assert collect_export_zero_ranges(prepared, storage=storage) == (
        (0x1000, 0x300),
        (0x9000, 0x100),
        (0xA000, 0x200),
    )
    # With exclude_dynamic=False, 0x5000..0x5400 is retained.
    assert collect_export_zero_ranges(prepared, storage=storage, exclude_dynamic=False) == (
        (0x1000, 0x300),
        (0x5000, 0x400),
        (0x9000, 0x100),
        (0xA000, 0x200),
    )


def test_collect_export_zero_ranges_rejects_partial_dynamic_overlap():
    storage = SimpleNamespace(
        dynamic_regions=(SimpleNamespace(address=0x4000, extent=0x1000),),
        graph_pool=SimpleNamespace(snapshot=lambda include_traces=False: []),
        unused_ranges=lambda: [],
    )
    with pytest.raises(ValueError, match="partially overlaps dynamic region"):
        collect_export_zero_ranges([(0x3F00, 0x200)], storage=storage)


def test_disposable_ranges_disjoint_from_buffers_catches_overlap_and_honors_exemptions():
    persistent = torch.zeros(32, dtype=torch.int32)
    scratch = torch.zeros(32, dtype=torch.int32)
    completion = torch.zeros(32, dtype=torch.int32)

    scratch_range = (scratch.untyped_storage().data_ptr(), scratch.untyped_storage().nbytes())
    comp_range = (completion.untyped_storage().data_ptr(), completion.untyped_storage().nbytes())
    buffers = {"persistent_state": persistent, "completion_records": completion}

    # Pure scratch is disjoint from all buffers.
    assert check_disposable_ranges_disjoint_from_buffers([scratch_range], buffers) == ()
    assert_disposable_ranges_disjoint([scratch_range], buffers)

    # Declaring completion_records as disposable flags an overlap unless allowed.
    overlaps = check_disposable_ranges_disjoint_from_buffers([scratch_range, comp_range], buffers)
    assert len(overlaps) == 1
    assert overlaps[0].buffer_name == "completion_records"
    with pytest.raises(ValueError, match="completion_records"):
        assert_disposable_ranges_disjoint([scratch_range, comp_range], buffers)
    assert_disposable_ranges_disjoint(
        [scratch_range, comp_range],
        buffers,
        allowed_buffers=("completion_records",),
    )


def test_fill_and_zero_disposable_ranges_mutate_only_declared_bytes():
    backing = torch.full((64,), 0x77, dtype=torch.uint8)
    base = backing.untyped_storage().data_ptr()
    # Clear bytes [8..24) and [32..40), leaving guard bytes untouched.
    ranges = [(base + 8, 16), (base + 32, 8)]
    zero_export_disposable_ranges(ranges, memset_fn=_cpu_memset)
    assert torch.all(backing[:8] == 0x77)
    assert torch.all(backing[8:24] == 0x00)
    assert torch.all(backing[24:32] == 0x77)
    assert torch.all(backing[32:40] == 0x00)
    assert torch.all(backing[40:] == 0x77)

    fill_disposable_ranges(ranges, fill_byte=0xA5, memset_fn=_cpu_memset)
    assert torch.all(backing[:8] == 0x77)
    assert torch.all(backing[8:24] == 0xA5)
    assert torch.all(backing[24:32] == 0x77)
    assert torch.all(backing[32:40] == 0xA5)
    assert torch.all(backing[40:] == 0x77)

    with pytest.raises(ValueError, match="fill_byte"):
        fill_disposable_ranges(ranges, fill_byte=256, memset_fn=_cpu_memset)
    with pytest.raises(ValueError, match="fill_byte"):
        fill_disposable_ranges(ranges, fill_byte=True, memset_fn=_cpu_memset)


def test_verify_graph_catalog_passes_clean_multi_graph_catalog_under_zero_and_poison():
    inp = torch.arange(16, dtype=torch.int32)
    scratch = torch.full((16,), 999, dtype=torch.int32)
    state = torch.tensor([5], dtype=torch.int32)
    out = torch.zeros(16, dtype=torch.int32)

    def decode_graph():
        # Writes scratch completely before reading it.
        scratch.copy_(inp * 2)
        state.add_(1)
        out.copy_(scratch + state)

    def prefill_graph():
        scratch.copy_(inp + 7)
        state.add_(3)
        out.copy_(scratch * 3 + state)

    def verify_graph():
        scratch.copy_(inp - 1)
        out.copy_(scratch * 4 + state)

    scratch_range = (scratch.untyped_storage().data_ptr(), scratch.untyped_storage().nbytes())
    prepared = SimpleNamespace(
        serving_graphs={
            "decode-b1": decode_graph,
            "prefill-16": prefill_graph,
            "verify-w4": verify_graph,
        },
        export_zero_ranges=(scratch_range,),
        buffers={"inputs": inp, "state": state, "output": out},
        device="cpu",
    )

    report = verify_prepared_model_export_zeroing(
        prepared,
        read_outputs=lambda _name: {"out": out, "state": state},
        exclude_dynamic=False,
        persistent_buffers=prepared.buffers,
        graph_order=("decode-b1", "prefill-16", "verify-w4", "decode-b1"),
        snapshot_state=lambda _name: state.clone(),
        restore_state=lambda _name, saved: state.copy_(saved),
        allowed_buffer_overlaps=(),
        memset_fn=_cpu_memset,
    )
    assert report.graph_names == ("decode-b1", "prefill-16", "verify-w4", "decode-b1")
    assert report.total_bytes_cleared_per_replay == scratch.untyped_storage().nbytes()
    assert all(r.fill_bytes == (0x00, 0xA5, 0x5A) for r in report.results)


def test_verify_graph_catalog_catches_stale_scratch_read_on_zeroing():
    # Buggy graph reads a warmup constant that was mistakenly placed in export_zero_ranges.
    scratch = torch.full((8,), 42, dtype=torch.int32)
    out = torch.zeros(8, dtype=torch.int32)

    def buggy_graph():
        out.copy_(scratch + 1)

    scratch_range = (scratch.untyped_storage().data_ptr(), scratch.untyped_storage().nbytes())
    with pytest.raises(AssertionError, match="fill 0x00"):
        verify_graph_catalog_export_zeroing(
            {"decode-b1": buggy_graph},
            (scratch_range,),
            read_outputs=lambda _name: out,
            fill_bytes=(0x00,),
            memset_fn=_cpu_memset,
        )


def test_verify_graph_catalog_catches_implicit_zero_reliance_on_poison():
    # Buggy graph accumulates into scratch without clearing it first: passes under 0x00 zeroing
    # if scratch started at zero, but MUST fail loudly under 0xA5 poisoning!
    inp = torch.arange(8, dtype=torch.int32)
    scratch = torch.zeros(8, dtype=torch.int32)
    out = torch.zeros(8, dtype=torch.int32)

    def zero_reliant_graph():
        scratch.add_(inp)
        out.copy_(scratch)

    scratch_range = (scratch.untyped_storage().data_ptr(), scratch.untyped_storage().nbytes())
    # Baseline starts at 0, so 0x00 alone passes.
    verify_graph_catalog_export_zeroing(
        {"decode-b1": zero_reliant_graph},
        (scratch_range,),
        read_outputs=lambda _name: out,
        fill_bytes=(0x00,),
        memset_fn=_cpu_memset,
    )
    # Re-zero before checking (0x00, 0xA5): 0xA5 catches the bug immediately!
    scratch.zero_()
    with pytest.raises(AssertionError, match="fill 0xa5"):
        verify_graph_catalog_export_zeroing(
            {"decode-b1": zero_reliant_graph},
            (scratch_range,),
            read_outputs=lambda _name: out,
            fill_bytes=(0x00, 0xA5),
            memset_fn=_cpu_memset,
        )


def test_clone_output_tree_and_fp8_comparison():
    fp8 = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float8_e4m3fn)
    nested = {"fp8": fp8, "list": [torch.tensor([1, 2, 3])]}
    cloned = clone_output_tree(nested)
    default_compare_outputs(cloned, nested, context="fp8-check")
    fp8.view(torch.uint8).zero_()
    with pytest.raises(AssertionError, match="fp8-check.fp8"):
        default_compare_outputs(nested, cloned, context="fp8-check")


def test_default_compare_outputs_is_bit_exact_for_signed_zero_and_nan_payloads():
    pos_zero = torch.tensor([0.0], dtype=torch.float32)
    neg_zero = torch.tensor([-0.0], dtype=torch.float32)
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        default_compare_outputs(pos_zero, neg_zero, context="signed-zero")

    nan_a = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    nan_a_copy = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    nan_b = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    # Identical NaN payload passes bit-exact comparison; mutated NaN payload fails.
    default_compare_outputs(nan_a, nan_a_copy, context="same-nan")
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        default_compare_outputs(nan_a, nan_b, context="mutated-nan")

    # Non-contiguous slices compare by value layout without aliasing.
    mat = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    default_compare_outputs(mat.t(), mat.t().clone(), context="strided-bf16")


def test_clone_output_tree_clones_non_dict_mappings():
    from collections import UserDict
    from types import MappingProxyType

    t = torch.tensor([1, 2, 3], dtype=torch.int32)
    cloned_user = clone_output_tree(UserDict({"x": t}))
    cloned_proxy = clone_output_tree(MappingProxyType({"x": t}))
    t.zero_()
    assert cloned_user["x"].tolist() == [1, 2, 3]
    assert cloned_proxy["x"].tolist() == [1, 2, 3]


def test_verify_graph_catalog_rejects_omitted_graph_and_checks_persistent_buffers_on_request():
    scratch = torch.zeros(8, dtype=torch.int32)
    persistent = torch.zeros(8, dtype=torch.int32)
    out = torch.zeros(8, dtype=torch.int32)
    scratch_range = (scratch.untyped_storage().data_ptr(), scratch.untyped_storage().nbytes())
    pers_range = (persistent.untyped_storage().data_ptr(), persistent.untyped_storage().nbytes())

    def noop():
        out.fill_(1)

    with pytest.raises(ValueError, match="omits catalog graph"):
        verify_graph_catalog_export_zeroing(
            {"decode": noop, "prefill": noop},
            (scratch_range,),
            read_outputs=lambda _n: out,
            graph_order=("decode", "decode"),
            memset_fn=_cpu_memset,
        )

    # Dynamic-range exclusion needs the prepared model's storage map.
    prepared = SimpleNamespace(
        serving_graphs={"decode": noop},
        export_zero_ranges=(pers_range,),
        buffers={"completion_records": persistent},
        device="cpu",
    )
    with pytest.raises(ValueError, match="requires storage="):
        verify_prepared_model_export_zeroing(
            prepared,
            read_outputs=lambda _n: out,
            memset_fn=_cpu_memset,
        )

    # Registered I/O buffers may be export-zeroed.
    report = verify_prepared_model_export_zeroing(
        prepared,
        read_outputs=lambda _n: out,
        exclude_dynamic=False,
        memset_fn=_cpu_memset,
    )
    assert report.graph_names == ("decode",)

    # Explicit persistent_buffers or check_buffer_disjoint=True rejects persistent overlap.
    with pytest.raises(ValueError, match="persistent"):
        verify_prepared_model_export_zeroing(
            prepared,
            read_outputs=lambda _n: out,
            exclude_dynamic=False,
            persistent_buffers={"persistent": persistent},
            memset_fn=_cpu_memset,
        )
    with pytest.raises(ValueError, match="overlaps persistent buffer"):
        verify_prepared_model_export_zeroing(
            prepared,
            read_outputs=lambda _n: out,
            exclude_dynamic=False,
            check_buffer_disjoint=True,
            memset_fn=_cpu_memset,
        )


def test_normalize_disposable_ranges_allows_exact_u64_top_and_checks_storage_dynamic_overlap():
    assert normalize_disposable_ranges([(0xFFFF_FFFF_FFFF_FFF0, 0x10)]) == (
        (0xFFFF_FFFF_FFFF_FFF0, 0x10),
    )
    storage = SimpleNamespace(
        dynamic_regions=(SimpleNamespace(address=0x4000, extent=0x1000),),
        graph_pool=SimpleNamespace(
            snapshot=lambda include_traces=False: [
                {"address": 0x3F00, "total_size": 0x200},
            ]
        ),
        unused_ranges=lambda: [],
    )
    with pytest.raises(ValueError, match="partially overlaps dynamic region"):
        collect_export_zero_ranges([], storage=storage)


def test_default_compare_outputs_handles_0d_scalars_dataclasses_and_type_mismatch():
    from dataclasses import dataclass

    # 0-dim multi-byte scalars must compare cleanly bit-for-bit.
    default_compare_outputs(torch.tensor(42, dtype=torch.int64), torch.tensor(42, dtype=torch.int64))
    default_compare_outputs(torch.tensor(1.5, dtype=torch.float32), torch.tensor(1.5, dtype=torch.float32))
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        default_compare_outputs(torch.tensor(0.0, dtype=torch.float32), torch.tensor(-0.0, dtype=torch.float32))

    # Tensor vs non-tensor must raise AssertionError, never pass as falsy.
    with pytest.raises(AssertionError, match="type mismatch"):
        default_compare_outputs(torch.tensor([5]), 5)

    # Dataclass outputs containing live tensors are deep-cloned so mutation is caught.
    @dataclass
    class _Out:
        value: torch.Tensor

    buf = torch.tensor([1, 2, 3], dtype=torch.int32)
    box = _Out(value=buf)
    snap = clone_output_tree(box)
    default_compare_outputs(box, snap)
    buf.zero_()
    with pytest.raises(AssertionError, match="value"):
        default_compare_outputs(box, snap)


def test_disjoint_check_uses_view_span_and_prepared_model_collects_iterator_once():
    # Carve persistent view and disposable view out of ONE shared slab: must be disjoint!
    slab = torch.zeros(128, dtype=torch.uint8)
    persistent_view = slab[:64]
    disposable_view = slab[64:]
    disp_range = (disposable_view.data_ptr(), disposable_view.numel() * disposable_view.element_size())
    assert_disposable_ranges_disjoint([disp_range], {"persistent_view": persistent_view})

    # One-shot generator for export_zero_ranges must still be filled after disjoint check!
    out = torch.zeros(64, dtype=torch.uint8)

    def buggy_reads_disposable():
        out.copy_(disposable_view)

    disposable_view.fill_(0x11)
    prepared = SimpleNamespace(
        serving_graphs={"g": buggy_reads_disposable},
        export_zero_ranges=iter([disp_range]),
        buffers={"persistent_view": persistent_view},
        device="cpu",
    )
    with pytest.raises(AssertionError, match="fill 0x00"):
        verify_prepared_model_export_zeroing(
            prepared,
            read_outputs=lambda _n: out,
            exclude_dynamic=False,
            persistent_buffers={"persistent_view": persistent_view},
            memset_fn=_cpu_memset,
        )

    # Zero-extent dynamic region strictly inside a disposable range must not false-positive.
    storage = SimpleNamespace(
        dynamic_regions=(SimpleNamespace(address=0x1100, extent=0),),
        graph_pool=SimpleNamespace(snapshot=lambda include_traces=False: []),
        unused_ranges=lambda: [],
    )
    assert collect_export_zero_ranges([(0x1000, 0x200)], storage=storage) == ((0x1000, 0x200),)


def test_clone_output_tree_rejects_unsupported_containers_and_mixed_mapping_keys():
    # Unsupported containers that may wrap live tensors must fail closed instead of silently aliasing.
    with pytest.raises(TypeError, match="clone_output_tree does not support"):
        clone_output_tree(SimpleNamespace(logits=torch.zeros(4)))

    # Mixed key types in mappings must compare cleanly without TypeError from sorted().
    t1 = torch.tensor([1.0, 2.0])
    t2 = torch.tensor([3.0, 4.0])
    mixed = {1: t1, "a": t2}
    cloned = clone_output_tree(mixed)
    default_compare_outputs(mixed, cloned)
    with pytest.raises(AssertionError, match="output keys mismatch"):
        default_compare_outputs({1: t1}, {"a": t1})


@pytest.mark.parametrize("use_stream", [False, True], ids=["device", "stream"])
@pytest.mark.parametrize("sync_before", [True, False], ids=["before-and-after", "after-only"])
def test_custom_fill_fences_batch_owner(monkeypatch, use_stream, sync_before):
    from qualify.disposable_verify import _fill_normalized_ranges

    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(device))
    owner = "stream" if use_stream else 3
    stream = SimpleNamespace(device="cuda:3", synchronize=lambda: events.append("stream")) if use_stream else None
    _fill_normalized_ranges(
        ((16, 1), (32, 2)), byte_value=0xA5, device=None if use_stream else 3,
        stream=stream, memset_fn=lambda *args: events.append(args), sync_before=sync_before,
    )
    assert events == ([owner] if sync_before else []) + [(16, 0xA5, 1), (32, 0xA5, 2), owner]


@pytest.mark.parametrize("failure", ["before", "fill", "after"])
def test_custom_fill_propagates_failure_after_draining_submitted_work(monkeypatch, failure):
    events = []

    def fence(device):
        phase = "after" if events else "before"
        events.append((phase, device))
        if phase == failure:
            raise RuntimeError(phase)

    def submit(address, byte, size):
        events.append(address)
        if failure == "fill":
            raise RuntimeError("fill")

    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    with pytest.raises(RuntimeError, match=f"^{failure}$"):
        fill_disposable_ranges(((16, 1), (32, 1)), device=0, memset_fn=submit)
    expected = [("before", 0)]
    if failure != "before":
        expected += ([16] if failure == "fill" else [16, 32]) + [("after", 0)]
    assert events == expected


def test_cpu_catalog_with_unowned_memset_never_probes_cuda(monkeypatch):
    def unexpected(*args):
        pytest.fail("CPU callbacks must not probe or synchronize CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    backing = ctypes.c_ubyte(0)
    verify_graph_catalog_export_zeroing(
        {"decode": lambda: setattr(backing, "value", 17)}, [(ctypes.addressof(backing), 1)],
        read_outputs=lambda _: backing.value, memset_fn=_cpu_memset,
    )
    assert backing.value == 17


@pytest.mark.parametrize("entry", ["fill", "catalog"])
@pytest.mark.parametrize("device,stream,message", [
    (None, 123, "requires its owning device"),
    (0, SimpleNamespace(device="cuda:1"), "different owners"),
    ("cpu", SimpleNamespace(device="cuda:1"), "requires a CUDA device"),
])
def test_reject_stream_owner_before_submitting_work(monkeypatch, entry, device, stream, message):
    def unexpected(*args):
        pytest.fail("work submitted before resolving the stream owner")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    monkeypatch.setattr(torch.cuda, "ExternalStream", unexpected)
    kwargs = dict(device=device, stream=stream, memset_fn=unexpected)
    with pytest.raises(ValueError, match=message):
        if entry == "fill":
            fill_disposable_ranges([(16, 1)], **kwargs)
        else:
            verify_graph_catalog_export_zeroing(
                {"decode": object()}, [(16, 1)], read_outputs=unexpected, replay_fn=unexpected, **kwargs
            )


@pytest.mark.parametrize("entry", ["fill", "catalog"])
def test_indexless_cuda_owner_survives_callback_device_change(monkeypatch, entry):
    current = 1
    pending = []
    completed = []

    def submit(address, value, size):
        nonlocal current
        pending.append(value)
        current = 0

    def synchronize(device):
        if device == 1 or (device == "cuda" and current == 1):
            completed.extend(pending)
            pending.clear()

    def replay(*args):
        assert not pending, "replay ran before the original GPU completed its fill"

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    if entry == "fill":
        fill_disposable_ranges([(16, 1)], fill_byte=17, device="cuda", memset_fn=submit)
    else:
        verify_graph_catalog_export_zeroing(
            {"decode": object()}, [(16, 1)], fill_bytes=(17,), device="cuda",
            memset_fn=submit, read_outputs=lambda _: 0, replay_fn=replay,
        )
    assert completed == [17] and not pending


@pytest.mark.parametrize("raw", [False, True])
def test_explicit_stream_owner_fences_fill_on_noncurrent_device(monkeypatch, raw):
    events = []
    stream = SimpleNamespace(device=torch.device("cuda:1"), synchronize=lambda: events.append("fence"))
    def external(handle, device):
        assert (handle, device) == (123, 1)
        return stream
    monkeypatch.setattr(torch.cuda, "ExternalStream", external)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    fill_disposable_ranges([(16, 1)], device="cuda:1", stream=123 if raw else stream,
                           memset_fn=lambda address, byte, size: events.append((address, byte, size)))
    assert events == ["fence", (16, 0, 1), "fence"]


@pytest.mark.parametrize("use_stream", [False, True], ids=["device", "stream"])
def test_catalog_fences_injected_fill_and_async_replay(monkeypatch, use_stream):
    # Writes become visible only at a barrier on the submitting device.
    pending = []
    scratch = ctypes.c_ubyte(0)
    output = ctypes.c_ubyte(0)

    def fence(device):
        assert device == 2
        for address, value, size in pending:
            _cpu_memset(address, value, size)
        pending.clear()

    def replay(name, graph):
        assert not pending, "replay started before the fill completed"
        pending.append((ctypes.addressof(output), 17, 1))

    def read(name):
        assert output.value == 17 and not pending, "read before replay completed"
        return output.value

    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    stream = SimpleNamespace(device=2, synchronize=lambda: fence(2)) if use_stream else None
    verify_graph_catalog_export_zeroing(
        {"decode": object()}, [(ctypes.addressof(scratch), 1)],
        device=None if use_stream else 2, stream=stream,
        read_outputs=read, replay_fn=replay, fill_bytes=(0xA5,),
        memset_fn=lambda *args: pending.append(args),
    )
    assert scratch.value == 0xA5


def test_default_replay_scopes_cuda_device_and_verifier_fences_custom_replay(monkeypatch):
    from contextlib import contextmanager
    import qualify.disposable_verify as dv

    events: list[tuple[str, object]] = []

    @contextmanager
    def fake_cuda_device(dev):
        events.append(("enter_device", dev))
        try:
            yield
        finally:
            events.append(("exit_device", dev))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: events.append(("sync", dev)))

    class FakeGraph:
        def replay(self):
            events.append(("replay", None))

    dv._default_replay_graph("g", FakeGraph(), device="cuda:3")
    assert events == [
        ("enter_device", "cuda:3"),
        ("replay", None),
        ("sync", "cuda:3"),
        ("exit_device", "cuda:3"),
    ]

    # Verify custom replay_fn is fenced BEFORE read_outputs on both baseline and poisoned passes,
    # even when device=None (current CUDA device).
    trace: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: trace.append(f"sync:{dev}"))
    monkeypatch.setattr(dv, "_cuda_memset_d8", lambda ranges, fill_byte, device=None, stream=None, sync_before=True: trace.append(f"fill:{fill_byte:02x}:sync={sync_before}"))

    orig_clone_t1 = dv.clone_output_tree
    monkeypatch.setattr(dv, "clone_output_tree", lambda val, **kw: (trace.append("clone"), orig_clone_t1(val, **kw))[1])
    out = torch.tensor([1.0, 2.0])
    verify_graph_catalog_export_zeroing(
        {"g": FakeGraph()},
        [(0x1000, 16)],
        read_outputs=lambda _n: (trace.append("read"), out)[1],
        replay_fn=lambda _n, _g: trace.append("replay"),
        fill_bytes=(0x00, 0xA5),
        device=None,
    )
    monkeypatch.setattr(dv, "clone_output_tree", orig_clone_t1)
    assert trace == [
        "sync:None",
        "replay",
        "sync:None",
        "read",
        "sync:None",
        "clone",
        "sync:None",
        "fill:00:sync=False",
        "replay",
        "sync:None",
        "read",
        "sync:None",
        "fill:a5:sync=False",
        "replay",
        "sync:None",
        "read",
        "sync:None",
    ]

    # Snapshot mutable state before preparing inputs or computing the reference.
    ref_trace: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: ref_trace.append(f"sync:{dev}"))
    monkeypatch.setattr(dv, "_cuda_memset_d8", lambda ranges, fill_byte, device=None, stream=None, sync_before=True: ref_trace.append(f"fill:{fill_byte:02x}:sync={sync_before}"))
    orig_clone = dv.clone_output_tree
    monkeypatch.setattr(dv, "clone_output_tree", lambda val, **kw: (ref_trace.append("clone"), orig_clone(val, **kw))[1])
    verify_graph_catalog_export_zeroing(
        {"g": FakeGraph()},
        [(0x1000, 16)],
        prepare_inputs=lambda _n: ref_trace.append("prepare"),
        snapshot_state=lambda _n: (ref_trace.append("snapshot"), None)[1],
        reference_fn=lambda _n: (ref_trace.append("ref"), out)[1],
        read_outputs=lambda _n: (ref_trace.append("read"), out)[1],
        replay_fn=lambda _n, _g: ref_trace.append("replay"),
        compare_fn=lambda _n, _b, _a, _e: ref_trace.append("compare"),
        fill_bytes=(0x00,),
        device=0,
    )
    assert ref_trace == [
        "sync:0",
        "snapshot",
        "sync:0",
        "prepare",
        "sync:0",
        "ref",
        "sync:0",
        "clone",
        "sync:0",
        "fill:00:sync=False",
        "prepare",
        "sync:0",
        "replay",
        "sync:0",
        "read",
        "sync:0",
        "compare",
        "sync:0",
    ]


def test_zero_allocations_fails_closed_on_missing_counters_or_non_native_backend(monkeypatch):
    import qualify.disposable_verify as dv

    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda dev=None: {"allocated_bytes.all.current": 0})
    monkeypatch.setattr(dv, "_cuda_memset_d8", lambda ranges, fill_byte, device=None, stream=None, sync_before=True: None)

    out = torch.tensor([1.0])
    with pytest.raises(RuntimeError, match="requires CUDA allocator stats keys"):
        verify_graph_catalog_export_zeroing(
            {"g": lambda: None},
            [(0x1000, 16)],
            read_outputs=lambda _n: out,
            fill_bytes=(0x00,),
            device=0,
            check_zero_allocations=True,
        )

    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    with pytest.raises(RuntimeError, match="native CUDA allocator backend"):
        verify_graph_catalog_export_zeroing(
            {"g": lambda: None},
            [(0x1000, 16)],
            read_outputs=lambda _n: out,
            fill_bytes=(0x00,),
            device=0,
            check_zero_allocations=True,
        )

    with pytest.raises(ValueError, match="cannot be combined with a custom memset_fn"):
        verify_graph_catalog_export_zeroing(
            {"g": lambda: None},
            [(0x1000, 16)],
            read_outputs=lambda _n: out,
            fill_bytes=(0x00,),
            memset_fn=_cpu_memset,
            check_zero_allocations=True,
        )


def test_default_three_pattern_poison_catches_sign_masked_scratch_on_second_graph():
    scratch = torch.tensor([7], dtype=torch.int8)
    out = torch.zeros(1, dtype=torch.int8)

    def graph_a():
        out.fill_(1)

    def graph_b_pos():
        # Positive-part clamp: 0x00 -> 0, 0xA5 (-91) -> 0, 0x5A (+90) -> 90.
        out.copy_(torch.clamp(scratch, min=0))

    def graph_b_neg():
        # Negative-part clamp: 0x00 -> 0, 0x5A (+90) -> 0, 0xA5 (-91) -> -91.
        out.copy_(torch.clamp(scratch, max=0))

    # Both sign-masked scratch dependencies must fail under default (0x00, 0xA5, 0x5A) even after graph_a ran.
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        verify_graph_catalog_export_zeroing(
            {"a": graph_a, "b": graph_b_pos},
            [(scratch.data_ptr(), scratch.numel() * scratch.element_size())],
            read_outputs=lambda _n: out,
            memset_fn=_cpu_memset,
        )
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        verify_graph_catalog_export_zeroing(
            {"a": graph_a, "b": graph_b_neg},
            [(scratch.data_ptr(), scratch.numel() * scratch.element_size())],
            read_outputs=lambda _n: out,
            memset_fn=_cpu_memset,
        )


def test_fill_runs_before_restore_state_and_prepare_inputs_preserving_export_zeroed_inputs():
    inp = torch.zeros(16, dtype=torch.uint8)
    scratch = torch.zeros(16, dtype=torch.uint8)
    state = torch.full((16,), 5, dtype=torch.uint8)
    out = torch.zeros(16, dtype=torch.uint8)
    inp_range = (inp.data_ptr(), inp.numel())
    scratch_range = (scratch.data_ptr(), scratch.numel())

    order_log: list[str] = []

    def _prepare(_name: str) -> None:
        order_log.append("prepare")
        inp.copy_(torch.arange(1, 17, dtype=torch.uint8))

    def _snapshot(_name: str) -> torch.Tensor:
        return state.clone()

    def _restore(_name: str, saved: torch.Tensor) -> None:
        order_log.append("restore")
        state.copy_(saved)

    def _graph() -> None:
        order_log.append("replay")
        scratch.copy_(inp + state)
        state.add_(1)
        out.copy_(scratch)

    report = verify_graph_catalog_export_zeroing(
        {"step": _graph},
        [inp_range, scratch_range],
        read_outputs=lambda _n: {"out": out, "state": state},
        prepare_inputs=_prepare,
        snapshot_state=_snapshot,
        restore_state=_restore,
        memset_fn=_cpu_memset,
    )
    assert report.total_bytes_cleared_per_replay == 32
    assert order_log == [
        "prepare",
        "replay",
        "restore",
        "restore",
        "prepare",
        "replay",
        "restore",
        "prepare",
        "replay",
        "restore",
        "prepare",
        "replay",
    ]


def test_empty_normalized_ranges_fails_closed_unless_explicitly_allowed():
    out = torch.zeros(4, dtype=torch.float32)
    for empty_ranges in ((), [(0x1000, 0)]):
        with pytest.raises(ValueError, match="no non-empty export-disposable ranges"):
            verify_graph_catalog_export_zeroing(
                {"g": lambda: None},
                empty_ranges,
                read_outputs=lambda _n: out,
                fill_bytes=(0x00,),
                memset_fn=lambda _a, _b, _s: None,
            )
    report = verify_graph_catalog_export_zeroing(
        {"g": lambda: None},
        (),
        read_outputs=lambda _n: out,
        allow_empty_ranges=True,
        fill_bytes=(0x00,),
        memset_fn=lambda _a, _b, _s: None,
    )
    assert report.total_bytes_cleared_per_replay == 0


def test_collect_export_zero_ranges_fails_closed_on_incomplete_storage():
    with pytest.raises(TypeError, match="graph_pool.snapshot"):
        collect_export_zero_ranges(
            [(0x1000, 16)],
            storage=SimpleNamespace(unused_ranges=lambda: [], dynamic_regions=[]),
        )
    with pytest.raises(TypeError, match="unused_ranges"):
        collect_export_zero_ranges(
            [(0x1000, 16)],
            storage=SimpleNamespace(
                graph_pool=SimpleNamespace(snapshot=lambda include_traces=False: []),
                dynamic_regions=[],
            ),
        )
    with pytest.raises(TypeError, match="dynamic_regions"):
        collect_export_zero_ranges(
            [(0x1000, 16)],
            storage=SimpleNamespace(
                graph_pool=SimpleNamespace(snapshot=lambda include_traces=False: []),
                unused_ranges=lambda: [],
            ),
            exclude_dynamic=True,
        )


def test_default_compare_outputs_scalar_bit_exact_and_strict_types():
    default_compare_outputs(float("nan"), float("nan"))
    default_compare_outputs(complex(float("nan"), -0.0), complex(float("nan"), -0.0))
    with pytest.raises(AssertionError, match="value mismatch"):
        default_compare_outputs(-0.0, 0.0)
    with pytest.raises(AssertionError, match="value mismatch"):
        default_compare_outputs(complex(0.0, -0.0), complex(0.0, 0.0))
    with pytest.raises(AssertionError, match="value mismatch"):
        default_compare_outputs(True, 1)


def test_filter_dynamic_ranges_is_order_independent_for_nested_dynamic_regions():
    """Containment in an outer dynamic span takes precedence over partial overlap."""
    outer = SimpleNamespace(address=0x2000, extent=0x2000)
    inner = SimpleNamespace(address=0x2800, extent=0x0800)
    for regions in ([outer, inner], [inner, outer]):
        storage = SimpleNamespace(
            dynamic_regions=regions,
            graph_pool=SimpleNamespace(snapshot=lambda include_traces=False: []),
            unused_ranges=lambda: [],
        )
        got = collect_export_zero_ranges([(0x1000, 0x100), (0x2400, 0x800)], storage=storage)
        assert got == ((0x1000, 0x100),)


def test_prepared_model_storage_required_across_all_public_entry_points():
    prepared = SimpleNamespace(
        serving_graphs={"g": lambda: None},
        export_zero_ranges=((0x1000, 64),),
        device="cpu",
    )
    with pytest.raises(ValueError, match="requires storage="):
        collect_export_zero_ranges(prepared)
    with pytest.raises(ValueError, match="requires storage="):
        zero_export_disposable_ranges(prepared, memset_fn=lambda _a, _b, _s: None)
    with pytest.raises(ValueError, match="requires storage="):
        verify_graph_catalog_export_zeroing(
            prepared.serving_graphs,
            prepared,
            read_outputs=lambda _n: torch.zeros(4),
            memset_fn=lambda _a, _b, _s: None,
        )
    # check_buffer_disjoint=True fails closed when prepared lacks buffers attribute
    with pytest.raises(TypeError, match="requires prepared.buffers"):
        verify_prepared_model_export_zeroing(
            prepared,
            read_outputs=lambda _n: torch.zeros(4),
            exclude_dynamic=False,
            check_buffer_disjoint=True,
            memset_fn=lambda _a, _b, _s: None,
        )


def test_snapshot_before_prepare_inputs_handles_cursor_advancing_preparation():
    cursor = [0]
    scratch = torch.zeros(4, dtype=torch.int32)
    inp = torch.zeros(4, dtype=torch.int32)
    out = torch.zeros(4, dtype=torch.int32)
    scratch_range = (scratch.data_ptr(), scratch.numel() * scratch.element_size())

    def _prepare(_name: str) -> None:
        cursor[0] += 1
        inp.fill_(cursor[0])

    def _graph() -> None:
        scratch.copy_(inp * 10)
        out.copy_(scratch)

    report = verify_graph_catalog_export_zeroing(
        {"step": _graph},
        [scratch_range],
        read_outputs=lambda _n: out,
        prepare_inputs=_prepare,
        snapshot_state=lambda _n: cursor[0],
        restore_state=lambda _n, saved: cursor.__setitem__(0, saved),
        memset_fn=_cpu_memset,
    )
    assert report.graph_names == ("step",)
    assert torch.equal(out, torch.full((4,), 10, dtype=torch.int32))


def test_bool_tensor_comparison_and_clone_are_bit_exact_on_noncanonical_bytes():
    b_canon = torch.tensor([0x01, 0x00], dtype=torch.uint8).view(torch.bool)
    b_poison = torch.tensor([0xA5, 0x00], dtype=torch.uint8).view(torch.bool)
    cloned_poison = clone_output_tree(b_poison)
    assert torch.equal(cloned_poison.view(torch.uint8), torch.tensor([0xA5, 0x00], dtype=torch.uint8))
    default_compare_outputs(b_poison, cloned_poison)
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        default_compare_outputs(b_poison, b_canon)


def test_strided_bool_view_and_snapshot_state_overlap_rejection():
    raw = torch.tensor([0xA5, 0x00, 0x01, 0x00], dtype=torch.uint8)
    strided_poison = raw[::2].view(torch.bool)  # [0xA5, 0x01], non-contiguous stride 2
    assert not strided_poison.is_contiguous()
    cloned = clone_output_tree(strided_poison, to_cpu=True)
    assert torch.equal(cloned.view(torch.uint8), torch.tensor([0xA5, 0x01], dtype=torch.uint8))
    default_compare_outputs(strided_poison, cloned)
    canon = torch.tensor([0x01, 0x01], dtype=torch.uint8).view(torch.bool)
    with pytest.raises(AssertionError, match="bitwise tensor mismatch"):
        default_compare_outputs(strided_poison, canon)

    # snapshot_state returning a tensor inside disposable ranges must fail closed before fill
    disp = torch.zeros(16, dtype=torch.uint8)
    disp_range = (disp.data_ptr(), disp.numel())
    with pytest.raises(ValueError, match="snapshot_state.*inside disposable ranges"):
        verify_graph_catalog_export_zeroing(
            {"g": lambda: None},
            [disp_range],
            read_outputs=lambda _n: torch.zeros(4),
            snapshot_state=lambda _n: {"saved": disp},
            restore_state=lambda _n, _s: None,
            memset_fn=_cpu_memset,
        )
    with pytest.raises(TypeError, match="snapshot_state returned unsupported container"):
        verify_graph_catalog_export_zeroing(
            {"g": lambda: None},
            [disp_range],
            read_outputs=lambda _n: torch.zeros(4),
            snapshot_state=lambda _n: SimpleNamespace(saved=disp),
            restore_state=lambda _n, _s: None,
            memset_fn=_cpu_memset,
        )


def test_two_graph_catalog_captures_unpoisoned_baselines_before_first_fill():
    scratch = torch.full((16,), 0x37, dtype=torch.uint8)
    out_a = torch.zeros(4, dtype=torch.uint8)
    out_b = torch.zeros(1, dtype=torch.uint8)
    scratch_range = (scratch.data_ptr(), scratch.numel())

    def graph_a():
        # Leaves scratch untouched and outputs a constant
        out_a.fill_(9)

    def graph_b():
        # Relies on preparation-initialized sentinel 0x37 inside export_zero_ranges!
        out_b[0] = 1 if bool(torch.all(scratch == 0x37)) else 0

    with pytest.raises(AssertionError, match="graph 'B' after disposable fill 0x00"):
        verify_graph_catalog_export_zeroing(
            {"A": graph_a, "B": graph_b},
            [scratch_range],
            read_outputs=lambda name: out_a if name == "A" else out_b,
            memset_fn=_cpu_memset,
        )


def test_public_catalog_verifier_signatures_and_serving_graphs_fail_closed():
    import inspect
    from types import SimpleNamespace

    cat_params = inspect.signature(verify_graph_catalog_export_zeroing).parameters
    prep_params = inspect.signature(verify_prepared_model_export_zeroing).parameters
    assert "allow_subset" not in cat_params
    assert "_normalized_ranges" not in cat_params
    assert "allow_subset" not in prep_params

    # Prepared object lacking serving_graphs and signatures must fail closed.
    buf = torch.zeros(16, dtype=torch.uint8)
    bad_prepared = SimpleNamespace(
        graphs={"startup_tune": lambda: None},
        export_zero_ranges=((buf.data_ptr(), 16),),
    )
    with pytest.raises(TypeError, match="serving_graphs"):
        verify_prepared_model_export_zeroing(
            bad_prepared,
            read_outputs=lambda _name: torch.zeros(1),
            exclude_dynamic=False,
            memset_fn=lambda _ptr, _n, _b: None,
        )

    # Prepared object with graphs + signatures intersects to serving graphs only.
    replayed: list[str] = []
    sig_prepared = SimpleNamespace(
        graphs={
            "startup_tune": lambda: replayed.append("startup_tune"),
            "decode": lambda: replayed.append("decode"),
        },
        signatures={"decode": object()},
        export_zero_ranges=((buf.data_ptr(), 16),),
    )
    report = verify_prepared_model_export_zeroing(
        sig_prepared,
        read_outputs=lambda _name: torch.zeros(1),
        exclude_dynamic=False,
        memset_fn=lambda _ptr, _n, _b: None,
    )
    assert report.graph_names == ("decode",)
    assert "startup_tune" not in replayed


def test_public_catalog_verifier_missing_signature_tuple_serving_and_empty_fill_stream_check():
    buf = torch.zeros(16, dtype=torch.uint8)
    out = torch.zeros(4, dtype=torch.float32)

    def _replay():
        out.fill_(1.0)

    good_graph = SimpleNamespace(replay=_replay)
    # 1. signatures naming a graph absent from prepared.graphs must fail closed.
    missing_sig = SimpleNamespace(
        graphs={"decode1": good_graph},
        signatures={"decode1": object(), "prefill": object()},
        export_zero_ranges=((buf.data_ptr(), buf.nbytes),),
    )
    with pytest.raises(KeyError, match="prefill"):
        verify_prepared_model_export_zeroing(
            missing_sig,
            read_outputs=lambda _n: {"out": out.clone()},
            exclude_dynamic=False,
            memset_fn=lambda addr, val, n: buf.fill_(val),
        )

    # 2. tuple[str, ...] prepared.serving_graphs resolves against prepared.graphs.
    tuple_serving = SimpleNamespace(
        serving_graphs=("decode1",),
        graphs={"decode1": good_graph, "unused_helper": SimpleNamespace(replay=lambda: None)},
        export_zero_ranges=((buf.data_ptr(), buf.nbytes),),
    )
    report = verify_prepared_model_export_zeroing(
        tuple_serving,
        read_outputs=lambda _n: {"out": out.clone()},
        exclude_dynamic=False,
        memset_fn=lambda addr, val, n: buf.fill_(val),
    )
    assert report.graph_names == ("decode1",)

    # 3. tuple[str, ...] serving_graphs naming a missing graph fails closed.
    tuple_missing = SimpleNamespace(
        serving_graphs=("decode1", "missing_graph"),
        graphs={"decode1": good_graph},
        export_zero_ranges=((buf.data_ptr(), buf.nbytes),),
    )
    with pytest.raises(KeyError, match="missing_graph"):
        verify_prepared_model_export_zeroing(
            tuple_missing,
            read_outputs=lambda _n: {"out": out.clone()},
            exclude_dynamic=False,
            memset_fn=lambda addr, val, n: buf.fill_(val),
        )

    # 4. fill_disposable_ranges validates stream/device even when ranges is empty.
    with pytest.raises(ValueError, match="device"):
        fill_disposable_ranges((), device=None, stream=12345)
