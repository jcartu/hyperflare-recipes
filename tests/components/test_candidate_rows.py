"""Metadata and ownership checks for padded candidate preprocessing."""

import os
from types import SimpleNamespace

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import candidate_rows as cr
from hyperflare_recipes.components import candidate_selection, owner_topk
from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows, validate_candidate_rows
from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers


def inputs(device="cpu"):
    rows, width = 3, 32768
    return [torch.empty((rows, width, 2), dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.bool, device=device),
            torch.empty((rows, width), dtype=torch.float32, device=device),
            torch.empty((rows, width), dtype=torch.int32, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
            torch.empty((rows, 64), dtype=torch.int32, device=device),
            torch.empty((rows, 64), dtype=torch.int32, device=device)]


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_metadata_preserves_independent_storage_and_accepts_adjacent_views(device):
    values = inputs(device)
    arena = torch.empty(3 * 32768 * 2, dtype=torch.int32, device=device)
    values[2] = arena[:3 * 32768].view(torch.float32).view(3, 32768)
    values[3] = arena[3 * 32768:].view(3, 32768)
    validate_candidate_rows(*values, topk=2048)
    values[3] = arena[:3 * 32768].view(3, 32768)
    with pytest.raises(ValueError, match="overlaps"):
        validate_candidate_rows(*values, topk=2048)


@pytest.mark.parametrize("index", range(7))
def test_operand_dtype_and_shape_are_checked(index):
    values = inputs()
    values[index] = values[index].to(torch.float64)
    with pytest.raises(TypeError, match="dtype"):
        validate_candidate_rows(*values, topk=2048)
    values = inputs()
    values[index] = values[index][:2]
    with pytest.raises(ValueError, match="shape"):
        validate_candidate_rows(*values, topk=2048)


@pytest.mark.parametrize("topk", [0, -1, 32769, 1.5, True])
def test_selection_budget_is_a_positive_integer_within_the_row(topk):
    with pytest.raises(ValueError, match="selection budget"):
        validate_candidate_rows(*inputs(), topk=topk)


def test_output_and_metadata_cannot_alias_the_read_inputs():
    values = inputs()
    values[2] = values[0].view(-1)[:3 * 32768].view(3, 32768)
    with pytest.raises(ValueError, match="overlaps"):
        validate_candidate_rows(*values, topk=2048)
    values = inputs()
    values[6] = values[5]
    with pytest.raises(ValueError, match="overlaps"):
        validate_candidate_rows(*values, topk=2048)


def test_serial_shapes_reuse_caller_owned_metadata():
    values = inputs()
    buffers = {}
    first = PreparedCandidateRows(*values[:5], topk=2048,
        buffers=SharedBuffers(buffers, "cpu"))
    second = PreparedCandidateRows(*(value[:1] for value in values[:5]), topk=2048,
        buffers=SharedBuffers(buffers, "cpu"))
    assert second.counts.untyped_storage()._cdata == first.counts.untyped_storage()._cdata
    assert second.exceptional.untyped_storage()._cdata == first.exceptional.untyped_storage()._cdata
    assert first.counts.numel() * first.counts.element_size() * 2 == 1536


def _owner_topk(indices, scores, output, counts):
    rows = indices.shape[0]
    runtime = SimpleNamespace(world_size=2, rank=0)
    return owner_topk.PreparedOwnerTopK(indices, scores, torch.ones(rows, dtype=torch.bool),
        torch.tensor([0]), output, owner_runtime=runtime, reduction_runtime=runtime, session=None,
        coordinator=None, name="candidate-scratch", buffers=SharedBuffers({}, "cpu"), local_counts=counts)


@pytest.mark.parametrize("operand", ["indices", "scores", "output"])
def test_candidate_count_scratch_cannot_overlap_owner_selection_operands(operand):
    indices = torch.zeros((3, 4), dtype=torch.int32)
    scores = torch.zeros_like(indices, dtype=torch.float32)
    output = torch.empty_like(indices)
    counts = {"indices": indices, "scores": scores, "output": output}[operand].view(torch.int32)[0, :3]
    with pytest.raises(ValueError, match="count scratch must not overlap"):
        _owner_topk(indices, scores, output, counts)


def test_candidate_count_scratch_can_share_storage_with_disjoint_operands(monkeypatch):
    def transport(*args, local_counts, **kwargs):
        return SimpleNamespace(local_counts=local_counts)

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", transport)
    monkeypatch.setattr(owner_topk, "PreparedOrderedRowTopK", lambda *args, **kwargs: object())
    monkeypatch.setattr(owner_topk, "PreparedOwnedRowBroadcast", lambda *args, **kwargs: object())
    storage = torch.empty(27, dtype=torch.int32)
    indices = storage[:12].view(3, 4)
    scores = storage[12:24].view(torch.float32).view(3, 4)
    counts = storage[24:]
    operation = _owner_topk(indices, scores, torch.empty_like(indices), counts)
    assert operation.transport.local_counts is counts


@pytest.fixture
def prepare_candidate_selection(monkeypatch):
    def owner(*args, local_counts, **kwargs):
        return SimpleNamespace(transport=SimpleNamespace(local_counts=local_counts))

    monkeypatch.setattr(candidate_selection, "PreparedOwnerTopK", owner)

    def prepare(indices, scores, positions, rank, output, counts):
        runtime = SimpleNamespace(world_size=2, rank=0)
        return candidate_selection.PreparedCandidateSelection(indices, scores, positions, rank, output,
            world=2, gather_runtime=None, owner_runtime=runtime, reduction_runtime=runtime, session=None,
            coordinator=None, name="candidate-selection", buffers=SharedBuffers({}, "cpu"),
            alternatives=("owner",), local_counts=counts)

    return prepare


@pytest.mark.parametrize("operand", ["indices", "scores", "positions", "rank", "output"])
def test_candidate_count_scratch_cannot_overlap_original_selection_operands(prepare_candidate_selection, operand):
    operands = dict(indices=torch.zeros((2, 4), dtype=torch.int32), scores=torch.zeros((2, 4)),
                    positions=torch.zeros(2, dtype=torch.int64), rank=torch.zeros(1, dtype=torch.int64),
                    output=torch.empty((2, 4), dtype=torch.int32))
    counts = operands[operand].view(torch.int32).reshape(-1)[:2]
    with pytest.raises(ValueError, match="count scratch must not overlap"):
        prepare_candidate_selection(**operands, counts=counts)


def test_candidate_count_scratch_can_share_storage_with_original_selection_operands(prepare_candidate_selection):
    storage = torch.arange(18, dtype=torch.int32)
    indices = storage[:8].view(2, 4)
    scores = storage[8:16].view(torch.float32).view(2, 4).fill_(0.5)
    counts = storage[16:]
    operation = prepare_candidate_selection(indices, scores, torch.zeros(2, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64), torch.empty_like(indices), counts)

    operation.pack("owner")

    assert operation.owner.transport.local_counts is counts
    assert torch.equal(operation.owner_ids, indices * 2)
    assert torch.equal(operation.owner_scores, scores)
    assert counts.tolist() == [16, 17]


@pytest.mark.parametrize("splits", [1, 2, 8, 32])
def test_probability_reference_preserves_uniform_attention_across_split_boundaries(splits):
    from tests.components.test_candidate_rows_cuda import probability_encoding_reference

    query = torch.zeros((2, 576))
    records = ((torch.arange(130 * 576).reshape(130, 576) % 7 - 3).float() * .125).to(torch.float8_e4m3fn).float()
    actual = probability_encoding_reference(query, records, splits=splits)
    expected = records[:, :512].double().mean(0).float().expand(2, -1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    empty = probability_encoding_reference(query, records[:0], splits=splits)
    assert not empty.count_nonzero()


@pytest.mark.parametrize("width", [4096, 32768])
def test_unpack_sm120_ptx_emits_evict_first(width):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    topk = 2048
    tiles = triton.cdiv(width, cr._BLOCK)
    count_sig = {"Packed": "*fp32", "Active": "*i1", "Counts": "*i32", "Exceptional": "*i32"}
    unpack_sig = {**count_sig, "Values": "*fp32", "Indices": "*i32", "Lengths": "*i32"}
    options = {"num_warps": 4, "ptx_options": "--warn-on-spills --warning-as-error"}
    compiled_count = triton_compile(
        ASTSource(fn=cr._count, signature=count_sig,
                  constexprs={"WIDTH": width, "TILES": tiles, "BLOCK": cr._BLOCK}),
        target=GPUTarget("cuda", 120, 32),
        options=options,
    )
    assert compiled_count.asm["ptx"]
    compiled = triton_compile(
        ASTSource(
            fn=cr._unpack,
            signature=unpack_sig,
            constexprs={
                "WIDTH": width,
                "TILES": tiles,
                "TOPK": topk,
                "BLOCK": cr._BLOCK,
                "COUNT_BLOCK": triton.next_power_of_2(tiles),
            },
        ),
        target=GPUTarget("cuda", 120, 32),
        options=options,
    )
    ptx = compiled.asm["ptx"].splitlines()
    assert sum("evict_first" in line and "ld.global" in line for line in ptx) >= 2
    assert not any("evict_first" in line and "st.global" in line for line in ptx)
    ttir = compiled.asm["ttir"].splitlines()
    assert sum("tt.load" in line and "evict_first" in line for line in ttir) >= 2


@pytest.mark.parametrize("index", range(7))
@pytest.mark.parametrize("kind", ["none", "sparse", "nested", "neg"])
def test_rejects_non_tensor_non_strided_nested_and_negated_operands(index, kind):
    values = inputs()
    if kind == "none":
        values[index] = None
        expected = TypeError
    elif kind == "sparse":
        values[index] = torch.empty(0).to_sparse()
        expected = ValueError
    elif kind == "nested":
        values[index] = torch.nested.nested_tensor([torch.zeros(2)])
        expected = ValueError
    else:
        if values[index].dtype == torch.bool:
            pytest.skip("bool tensors do not support lazy negation")
        values[index] = torch._neg_view(values[index])
        assert values[index].is_neg()
        expected = ValueError
    with pytest.raises(expected):
        validate_candidate_rows(*values, topk=2048)


@pytest.mark.parametrize("source", [0, 1], ids=["packed", "active"])
@pytest.mark.parametrize("destination", [2, 3, 4, 5, 6],
                         ids=["values", "indices", "lengths", "counts", "exceptional"])
def test_rejects_foreign_storage_overlap_with_destinations(source, destination):
    values = inputs()
    src, dst = values[source], values[destination]
    backing = bytearray(max(src.nbytes, dst.nbytes) + 64)
    values[source] = torch.frombuffer(backing, dtype=src.dtype, count=src.numel()).view_as(src)
    values[destination] = torch.frombuffer(backing, dtype=dst.dtype, count=dst.numel()).view_as(dst)
    assert values[source].untyped_storage()._cdata != values[destination].untyped_storage()._cdata
    with pytest.raises(ValueError, match="overlaps"):
        validate_candidate_rows(*values, topk=2048)


@pytest.mark.parametrize("field", [0, 2, 3, 4, 5, 6],
                         ids=["packed", "values", "indices", "lengths", "counts", "exceptional"])
def test_rejects_unaligned_foreign_buffer_with_zero_storage_offset(field):
    values = inputs()
    target = values[field]
    unaligned = torch.frombuffer(bytearray(target.nbytes + 1), dtype=target.dtype, count=target.numel(), offset=1)
    assert unaligned.storage_offset() == 0 and unaligned.data_ptr() % target.element_size()
    values[field] = unaligned.view_as(target)
    with pytest.raises(ValueError, match="naturally aligned"):
        validate_candidate_rows(*values, topk=2048)


@pytest.mark.parametrize("kind", ["cpu", "meta", "functional", "aot"])
def test_disjoint_and_overlap_checks_across_tensor_wrappers(kind):
    def check(values):
        validate_candidate_rows(*values, topk=2048)
        values[6] = values[5].view(values[6].shape)
        assert values[6] is not values[5]
        with pytest.raises(ValueError, match="overlaps"):
            validate_candidate_rows(*values, topk=2048)

    if kind == "functional":
        torch.func.functionalize(check)(inputs())
    elif kind == "aot":
        from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

        values = inputs()
        with FunctionalTensorMode():
            check(torch.utils._pytree.tree_map(FunctionalTensor.to_functional, values))
    else:
        check(inputs(kind))


def test_mixed_wrapped_and_concrete_overlap_and_alignment_checks():
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    # Functionalized input overlapping a closed-over concrete destination must be rejected.
    concrete = inputs()
    shared = torch.empty_like(concrete[0])
    packed_view = shared
    values_view = shared.view(-1)[: concrete[2].numel()].view_as(concrete[2])
    assert values_view.untyped_storage()._cdata == packed_view.untyped_storage()._cdata

    def run_functionalized(packed_arg):
        operands = [packed_arg, *concrete[1:]]
        operands[2] = values_view
        validate_candidate_rows(*operands, topk=2048)

    with pytest.raises(ValueError, match="overlaps"):
        torch.func.functionalize(run_functionalized)(packed_view)

    with FunctionalTensorMode():
        wrapped_packed = FunctionalTensor.to_functional(packed_view)
    operands_mixed = [wrapped_packed, *concrete[1:]]
    operands_mixed[2] = values_view
    with pytest.raises(ValueError, match="overlaps"):
        validate_candidate_rows(*operands_mixed, topk=2048)

    # An unrelated wrapped operand must not mask independent foreign-storage overlap between concrete operands.
    foreign_buf = bytearray(max(concrete[2].nbytes, concrete[3].nbytes))
    foreign_values = torch.frombuffer(
        foreign_buf, dtype=concrete[2].dtype, count=concrete[2].numel()
    ).view_as(concrete[2])
    foreign_indices = torch.frombuffer(
        foreign_buf, dtype=concrete[3].dtype, count=concrete[3].numel()
    ).view_as(concrete[3])
    assert foreign_values.untyped_storage()._cdata != foreign_indices.untyped_storage()._cdata
    operands_foreign = [wrapped_packed, *concrete[1:]]
    operands_foreign[2] = foreign_values
    operands_foreign[3] = foreign_indices
    with pytest.raises(ValueError, match="overlaps"):
        validate_candidate_rows(*operands_foreign, topk=2048)

    # Concrete operands in a mixed wrapped/concrete call still enforce natural pointer alignment.
    unaligned_target = concrete[2]
    unaligned = torch.frombuffer(
        bytearray(unaligned_target.nbytes + 1), dtype=unaligned_target.dtype, count=unaligned_target.numel(), offset=1
    ).view_as(unaligned_target)
    operands_unaligned = [wrapped_packed, *concrete[1:]]
    operands_unaligned[2] = unaligned
    with pytest.raises(ValueError, match="naturally aligned"):
        validate_candidate_rows(*operands_unaligned, topk=2048)


def test_rejects_width_exceeding_cuda_tile_grid_limit():
    width = (cr._MAX_TILES + 1) * cr._BLOCK
    tiles = triton.cdiv(width, cr._BLOCK)
    values = [
        torch.empty((1, width, 2), dtype=torch.float32, device="meta"),
        torch.empty((1,), dtype=torch.bool, device="meta"),
        torch.empty((1, width), dtype=torch.float32, device="meta"),
        torch.empty((1, width), dtype=torch.int32, device="meta"),
        torch.empty((1,), dtype=torch.int32, device="meta"),
        torch.empty((1, tiles), dtype=torch.int32, device="meta"),
        torch.empty((1, tiles), dtype=torch.int32, device="meta"),
    ]
    with pytest.raises(ValueError, match="extents"):
        validate_candidate_rows(*values, topk=1)


def test_init_validates_caller_operands_before_allocating_scratch():
    class FailBuffers:
        def zeros(self, shape, dtype):
            pytest.fail(f"allocated scratch {(shape, dtype)} before validation")

    bad_cases = [
        lambda v: (None, *v[1:5], 2048, TypeError),
        lambda v: (v[0].view(3, -1), *v[1:5], 2048, ValueError),
        lambda v: (v[0], v[1], v[2], v[3], v[4], 0, ValueError),
        lambda v: (v[0], v[1].to(torch.int32), v[2], v[3], v[4], 2048, TypeError),
        lambda v: (v[0], v[1], v[2], v[2].view(torch.int32), v[4], 2048, ValueError),
        lambda v: (torch._neg_view(v[0]), *v[1:5], 2048, ValueError),
    ]
    for make_case in bad_cases:
        values = inputs()
        *args, topk, exc = make_case(values)
        with pytest.raises(exc):
            PreparedCandidateRows(*args, topk=topk, buffers=FailBuffers())


def test_init_rejects_overlapping_allocator_scratch():
    values = inputs()
    shared = torch.zeros((3, 64), dtype=torch.int32)

    class AliasBuffers:
        def zeros(self, shape, dtype):
            assert shape == (3, 64) and dtype == torch.int32
            return shared

    with pytest.raises(ValueError, match="overlaps"):
        PreparedCandidateRows(*values[:5], topk=2048, buffers=AliasBuffers())


@pytest.mark.parametrize("case", ["real_vs_fake", "distinct_fake_modes"])
def test_rejects_mixed_fake_tensor_modes_before_allocating(monkeypatch, case):
    mode_a, mode_b = FakeTensorMode(), FakeTensorMode()
    if case == "real_vs_fake":
        base = inputs("cpu")
        with mode_a:
            other = inputs("cpu")
    else:
        with mode_a:
            base = inputs("cuda:0")
        with mode_b:
            other = inputs("cuda:0")

    mixed = list(base)
    mixed[1] = other[1]
    with pytest.raises(ValueError, match="FakeTensorMode"):
        validate_candidate_rows(*mixed, topk=2048)

    class FailBuffers:
        def zeros(self, shape, dtype):
            pytest.fail("allocated scratch before FakeTensorMode check")

    with pytest.raises(ValueError, match="FakeTensorMode"):
        PreparedCandidateRows(*mixed[:5], topk=2048, buffers=FailBuffers())

    class ModeBuffers:
        def zeros(self, shape, dtype):
            return base[0].new_zeros(shape, dtype=dtype)

    operation = PreparedCandidateRows(*base[:5], topk=2048, buffers=ModeBuffers()).functional()
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("allocated before FakeTensorMode check"))
    for packed, active in ((other[0], base[1]), (base[0], other[1])):
        with pytest.raises(ValueError, match="FakeTensorMode"):
            operation(packed, active)


def test_bound_and_functional_contracts_and_idempotent_functional(monkeypatch):
    values = inputs("cpu")
    operation = PreparedCandidateRows(*values[:5], topk=2048, buffers=SharedBuffers({}, "cpu"))
    packed, active = values[:2]
    for args in ((packed, None), (None, active), (packed, active)):
        with pytest.raises(ValueError, match="fixed"):
            operation(*args)
    with pytest.raises(ValueError, match="CUDA"):
        operation()

    assert operation.functional() is operation
    assert operation.functional() is operation
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("allocated on invalid functional call"))
    for args in ((), (packed,), (None, active)):
        with pytest.raises(ValueError, match="both packed and active"):
            operation(*args)

    unaligned = torch.frombuffer(bytearray(packed.nbytes + 1), dtype=torch.float32,
                                 count=packed.numel(), offset=1).view_as(packed)
    noncontig_packed = packed.transpose(0, 1).contiguous().transpose(0, 1)
    assert noncontig_packed.shape == packed.shape and not noncontig_packed.is_contiguous()
    noncontig_active = torch.empty((6,), dtype=torch.bool)[::2]
    assert noncontig_active.shape == active.shape and not noncontig_active.is_contiguous()
    bad_calls = [
        ("not-a-tensor", active, TypeError),
        (packed.to_sparse(), active, ValueError),
        (torch._neg_view(packed), active, ValueError),
        (packed[:2], active, ValueError),
        (packed.to(torch.float64), active, TypeError),
        (noncontig_packed, active, ValueError),
        (packed, active[:2], ValueError),
        (packed, noncontig_active, ValueError),
        (packed, active.to(torch.int32), TypeError),
        (packed, torch.empty((3,), dtype=torch.bool, device="meta"), ValueError),
        (unaligned, active, ValueError),
        (packed, active, ValueError),  # CPU rejected before allocation
    ]
    for bad_packed, bad_active, exc in bad_calls:
        with pytest.raises(exc):
            operation(bad_packed, bad_active)


def test_traced_validate_rejects_duplicate_objects_and_compiles_single_frame():
    from torch._dynamo.testing import CompileCounter

    values = inputs("cpu")
    with pytest.raises(ValueError, match="overlaps"):
        make_fx(lambda p, a, v, i, lengths, c, e: validate_candidate_rows(p, a, v, i, lengths, c, c, topk=2048))(*values)
    with pytest.raises(ValueError, match="overlaps"):
        make_fx(lambda p, a, v, i, lengths, c, e: validate_candidate_rows(
            p, a, v, v.view(torch.int32), lengths, c, e, topk=2048))(*values)

    def checked(p, a, v, i, lengths, c, e):
        validate_candidate_rows(p, a, v, i, lengths, c, e, topk=2048)
        return v + 1.0

    counter = CompileCounter()
    compiled = torch.compile(checked, backend=counter, fullgraph=True)
    out = compiled(*values)
    assert counter.frame_count == 1 and out.shape == values[2].shape
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="overlaps"):
        compiled(values[0], values[1], values[2], values[3], values[4], values[5], values[5])
    with pytest.raises(ValueError, match="overlaps"):
        torch.compile(checked, backend="eager")(
            values[0], values[1], values[2], values[3], values[4], values[5], values[5])


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="fake dispatch requires Triton JIT")
@pytest.mark.parametrize("escaped", [False, True])
@pytest.mark.parametrize("functional", [False, True], ids=["bound", "functional"])
def test_fake_cuda_launch_does_not_enter_a_real_device(monkeypatch, escaped, functional):
    mode = FakeTensorMode()
    with mode:
        values = inputs("cuda:0")
        operation = PreparedCandidateRows(*values[:5], topk=2048, buffers=SharedBuffers({}, "cuda:0"))
    if functional:
        operation.functional()
    monkeypatch.setattr(torch.cuda, "device", lambda device: pytest.fail(f"entered real device {device}"))
    call_args = values[:2] if functional else ()
    if escaped:
        out_v, out_i, out_l = operation(*call_args)
    else:
        with mode:
            out_v, out_i, out_l = operation(*call_args)
    for tensor, expected in zip((out_v, out_i, out_l), values[2:5], strict=True):
        assert tensor.fake_mode is mode
        assert tensor.device == values[0].device
        assert tensor.dtype == expected.dtype and tensor.shape == expected.shape


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="FX capture requires Triton JIT")
def test_functional_make_fx_captures_count_and_unpack_without_int32_views():
    with FakeTensorMode():
        values = inputs("cuda:0")
        operation = PreparedCandidateRows(*values[:5], topk=2048, buffers=SharedBuffers({}, "cuda:0")).functional()
        traced = make_fx(lambda packed, active: operation(packed, active))(*values[:2])
    launches = [node for node in traced.graph.nodes
                if node.target == torch.ops.higher_order.triton_kernel_wrapper_mutation]
    assert len(launches) == 2
    assert not any(node.target == torch.ops.aten.view.dtype and node.args[1] == torch.int32
                   for node in traced.graph.nodes)


def _reference_candidate_rows(packed, active, topk):
    rows, width, _ = packed.shape
    values = torch.full((rows, width), -torch.inf, dtype=torch.float32)
    indices = torch.full((rows, width), -1, dtype=torch.int32)
    lengths = torch.zeros((rows,), dtype=torch.int32)
    source_ids = packed.view(torch.int32)[:, :, 1]
    for row in range(rows):
        if not bool(active[row]):
            continue
        row_v, row_i = packed[row, :, 0], source_ids[row]
        live = row_i >= 0
        ordinary = live | ((row_i == -1) & torch.isneginf(row_v))
        compact = int(live.sum()) <= topk and bool(torch.isfinite(row_v[live]).all()) and bool(ordinary.all())
        if compact:
            count = int(live.sum())
            values[row, :count] = row_v[live]
            indices[row, :count] = row_i[live]
            lengths[row] = count
        else:
            values[row] = row_v
            indices[row] = row_i
            lengths[row] = width
    return values, indices, lengths


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("width,topk", [(512, 16), (600, 16), (1024, 32)])
def test_interpreted_count_and_unpack_match_reference(width, topk):
    rows = 8
    tiles = triton.cdiv(width, cr._BLOCK)
    packed = torch.full((rows, width, 2), -torch.inf, dtype=torch.float32)
    packed.view(torch.int32)[:, :, 1].fill_(-1)
    active = torch.tensor([True, True, True, True, True, True, True, False], dtype=torch.bool)
    # Row 0: empty active row; Row 1: sparse compact with -0.0 and +0.0 across tiles
    positions = torch.tensor([0, 7, min(width - 2, 513), width - 1])
    packed[1, positions, 0] = torch.tensor([-0.0, 0.0, 2.5, -1.25])
    packed.view(torch.int32)[1, positions, 1] = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    # Row 2: exact topk boundary
    packed[2, :topk, 0] = torch.linspace(-1.0, 1.0, topk)
    packed.view(torch.int32)[2, :topk, 1] = torch.arange(topk, dtype=torch.int32)
    # Row 3: overfull (topk + 1)
    packed[3, :topk + 1, 0] = torch.linspace(0.0, 2.0, topk + 1)
    packed.view(torch.int32)[3, :topk + 1, 1] = torch.arange(topk + 1, dtype=torch.int32)
    # Row 4: quiet NaN bit payload preserved verbatim
    packed.view(torch.int32)[4, 3, 0] = 0x7FC12345
    packed.view(torch.int32)[4, 3, 1] = 99
    # Row 5: +inf score on valid ID -> passthrough
    packed[5, 2, 0] = float("inf")
    packed.view(torch.int32)[5, 2, 1] = 7
    # Row 6: malformed padding (finite score with -1 ID, and -2 ID) -> passthrough
    packed[6, 4, 0] = 123.0
    packed.view(torch.int32)[6, 5, 1] = -2
    # Row 7: inactive with non-empty data -> cleared to (-inf, -1), length 0
    packed[7, 0, 0] = 42.0
    packed.view(torch.int32)[7, 0, 1] = 1

    counts = torch.full((rows, tiles), -9, dtype=torch.int32)
    exceptional = torch.full((rows, tiles), -9, dtype=torch.int32)
    values = torch.full((rows, width), 123.0, dtype=torch.float32)
    indices = torch.full((rows, width), -7, dtype=torch.int32)
    lengths = torch.full((rows,), -8, dtype=torch.int32)

    cr._count[(rows, tiles)](packed, active, counts, exceptional, WIDTH=width, TILES=tiles, BLOCK=cr._BLOCK, num_warps=4)
    cr._unpack[(rows, tiles)](
        packed, active, counts, exceptional, values, indices, lengths,
        WIDTH=width, TILES=tiles, TOPK=topk, BLOCK=cr._BLOCK,
        COUNT_BLOCK=triton.next_power_of_2(tiles), num_warps=4,
    )
    expected_v, expected_i, expected_l = _reference_candidate_rows(packed, active, topk)
    assert torch.equal(values.view(torch.int32), expected_v.view(torch.int32))
    assert torch.equal(indices, expected_i)
    assert torch.equal(lengths, expected_l)
