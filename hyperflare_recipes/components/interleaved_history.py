# SPDX-License-Identifier: Apache-2.0

"""Copy interleaved paged records through fixed caller-owned peer buffers."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor, is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from hyperflare_recipes.components.collectives import PreparedAllReduce


# Cast byte buffers to word pointers inside Triton. A dtype view at the launch
# boundary can defer writes to the peer-visible storage until after publication.
@triton.jit
def _pack_rows(cache_ptr, Table, dst, output_ptr, end, rank, target_idx,
               COLUMNS: tl.constexpr, CACHE_PAGES: tl.constexpr, PAGE: tl.constexpr,
               WORLD: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    world = tl.cast(WORLD, tl.int64)
    page_rows = tl.cast(PAGE, tl.int64)
    width = tl.cast(WORDS, tl.int64)
    words = tl.arange(0, BLOCK).to(tl.int64)
    local_end = tl.maximum(end - rank + world - 1, 0) // world
    first = tl.program_id(0).to(tl.int64) * 4
    while first < local_end:
        row = first + tl.arange(0, 4).to(tl.int64)
        live = row < local_end
        column = row // page_rows
        page = tl.load(Table + column, mask=live & (column < COLUMNS), other=-1).to(tl.int64)
        valid = live & (page >= 0) & (page < CACHE_PAGES)
        source = tl.where(valid, page, 0) * page_rows + row % page_rows
        data = tl.load(cache_ptr + source[:, None] * width + words[None, :],
                       mask=valid[:, None] & (words[None, :] < width), other=0)
        mask = live[:, None] & (words[None, :] < width)
        tl.store(dst + row[:, None] * width + words[None, :], data, mask=mask)
        if output_ptr is not None:
            if target_idx == 0:
                grow = row * world + rank
                tl.store(output_ptr + grow[:, None] * width + words[None, :], data, mask=mask)
        first += tl.num_programs(0).to(tl.int64) * 4


@triton.jit
def _read_peers(Addresses, output_ptr, end, gid, stride,
                WORLD: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    world = tl.cast(WORLD, tl.int64)
    width = tl.cast(WORDS, tl.int64)
    words = tl.arange(0, BLOCK).to(tl.int64)
    first = gid * 8
    while first < end:
        row = first + tl.arange(0, 8).to(tl.int64)
        live = row < end
        source = tl.load(Addresses + row % world, mask=live, other=0).to(tl.pointer_type(tl.int32))
        mask = live[:, None] & (words[None, :] < width)
        data = tl.load(source[:, None] + (row[:, None] // world) * width + words[None, :],
                       mask=mask, other=0, eviction_policy="evict_first")
        tl.store(output_ptr + row[:, None] * width + words[None, :], data, mask=mask)
        first += stride * 8


@triton.jit
def _unpack_slot(stage_ptr, output_ptr, end, owner, WORLD: tl.constexpr,
                 SLOT_ROWS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    if (owner >= 0) & (owner < WORLD):
        world = tl.cast(WORLD, tl.int64)
        width = tl.cast(WORDS, tl.int64)
        words = tl.arange(0, BLOCK).to(tl.int64)
        owner_end = tl.maximum(end - owner + world - 1, 0) // world
        slot_off = owner * tl.cast(SLOT_ROWS, tl.int64) * width
        first = tl.program_id(0).to(tl.int64) * 4
        while first < owner_end:
            row = first + tl.arange(0, 4).to(tl.int64)
            mask = (row[:, None] < owner_end) & (words[None, :] < width)
            data = tl.load(stage_ptr + slot_off + row[:, None] * width + words[None, :],
                           mask=mask, other=0, eviction_policy="evict_first")
            grow = row * world + owner
            tl.store(output_ptr + grow[:, None] * width + words[None, :], data, mask=mask)
            first += tl.num_programs(0).to(tl.int64) * 4


@triton.jit
def _pack(Cache, Table, End, Rank, Completed, Stage, Signal,
          COLUMNS: tl.constexpr, CACHE_PAGES: tl.constexpr, PAGE: tl.constexpr,
          WORLD: tl.constexpr, MAXIMUM: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    cache_ptr = Cache.to(tl.pointer_type(tl.int32))
    stage_ptr = Stage.to(tl.pointer_type(tl.int32))
    rank = tl.load(Rank).to(tl.int64)
    valid_rank = (rank >= 0) & (rank < WORLD)
    if tl.load(Completed) == 0 and valid_rank:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        _pack_rows(cache_ptr, Table, stage_ptr, None, end, rank, 0,
                   COLUMNS, CACHE_PAGES, PAGE, WORLD, WORDS, BLOCK)
    if tl.program_id(0) == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


@triton.jit
def _unpack(Addresses, End, Ready, Output, Signal,
            WORLD: tl.constexpr, MAXIMUM: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr, Rank=None):
    output_ptr = Output.to(tl.pointer_type(tl.int32))
    # Standalone gathers have no local owner. Prepared transfers guard both halves.
    valid_rank = True
    if Rank is not None:
        rank = tl.load(Rank).to(tl.int64)
        valid_rank = (rank >= 0) & (rank < WORLD)
    if tl.load(Ready) == 0 and valid_rank:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        _read_peers(Addresses, output_ptr, end, tl.program_id(0).to(tl.int64),
                    tl.num_programs(0).to(tl.int64), WORLD, WORDS, BLOCK)
    if tl.program_id(0) == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


@triton.jit
def _push_or_pack(cache_ptr, Table, stage_ptr, Addresses, output_ptr, end, rank, target_idx, peer,
                  COLUMNS: tl.constexpr, CACHE_PAGES: tl.constexpr, PAGE: tl.constexpr,
                  WORLD: tl.constexpr, FAST_LIMIT: tl.constexpr, SLOT_ROWS: tl.constexpr,
                  WORDS: tl.constexpr, BLOCK: tl.constexpr):
    if end <= FAST_LIMIT:
        if (peer >= 0) & (peer < WORLD):
            dst_base = tl.load(Addresses + peer).to(tl.pointer_type(tl.int32))
            slot_off = rank * tl.cast(SLOT_ROWS, tl.int64) * tl.cast(WORDS, tl.int64)
            _pack_rows(cache_ptr, Table, dst_base + slot_off, output_ptr, end, rank, target_idx,
                       COLUMNS, CACHE_PAGES, PAGE, WORLD, WORDS, BLOCK)
    elif target_idx == 0:
        _pack_rows(cache_ptr, Table, stage_ptr, None, end, rank, 0,
                   COLUMNS, CACHE_PAGES, PAGE, WORLD, WORDS, BLOCK)


@triton.jit
def _push_direct_or_pack(Cache, Table, End, Rank, Completed, Stage, Addresses, Output, Signal,
                         COLUMNS: tl.constexpr, CACHE_PAGES: tl.constexpr, PAGE: tl.constexpr,
                         WORLD: tl.constexpr, MAXIMUM: tl.constexpr, FAST_LIMIT: tl.constexpr,
                         SLOT_ROWS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    """Push one slot to each peer on a single switch, or pack the full local prefix."""
    cache_ptr = Cache.to(tl.pointer_type(tl.int32))
    stage_ptr = Stage.to(tl.pointer_type(tl.int32))
    output_ptr = Output.to(tl.pointer_type(tl.int32))
    rank = tl.load(Rank).to(tl.int64)
    valid_rank = (rank >= 0) & (rank < WORLD)
    target_idx = tl.program_id(1).to(tl.int64)
    if tl.load(Completed) == 0 and valid_rank:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        peer = rank ^ (target_idx + 1)
        _push_or_pack(cache_ptr, Table, stage_ptr, Addresses, output_ptr, end, rank, target_idx, peer,
                      COLUMNS, CACHE_PAGES, PAGE, WORLD, FAST_LIMIT, SLOT_ROWS, WORDS, BLOCK)
    if tl.program_id(0) == 0 and target_idx == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


@triton.jit
def _unpack_direct_or_mrd(Stage, Addresses, End, Rank, Ready, Output, Signal,
                          WORLD: tl.constexpr, MAXIMUM: tl.constexpr, FAST_LIMIT: tl.constexpr,
                          SLOT_ROWS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    stage_ptr = Stage.to(tl.pointer_type(tl.int32))
    output_ptr = Output.to(tl.pointer_type(tl.int32))
    rank = tl.load(Rank).to(tl.int64)
    valid_rank = (rank >= 0) & (rank < WORLD)
    target_idx = tl.program_id(1).to(tl.int64)
    if tl.load(Ready) == 0 and valid_rank:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        if end <= FAST_LIMIT:
            owner = rank ^ (target_idx + 1)
            _unpack_slot(stage_ptr, output_ptr, end, owner, WORLD, SLOT_ROWS, WORDS, BLOCK)
        else:
            blocks = tl.num_programs(0).to(tl.int64)
            gid = tl.program_id(0).to(tl.int64) + target_idx * blocks
            stride = blocks * (tl.cast(WORLD, tl.int64) - 1)
            _read_peers(Addresses, output_ptr, end, gid, stride, WORLD, WORDS, BLOCK)
    if tl.program_id(0) == 0 and target_idx == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


@triton.jit
def _twohop_hop1_or_pack(Cache, Table, End, Rank, Completed, Stage, Addresses, Output, Signal,
                         COLUMNS: tl.constexpr, CACHE_PAGES: tl.constexpr, PAGE: tl.constexpr,
                         WORLD: tl.constexpr, ISLANDS: tl.constexpr, MAXIMUM: tl.constexpr,
                         FAST_LIMIT: tl.constexpr, SLOT_ROWS: tl.constexpr,
                         WORDS: tl.constexpr, BLOCK: tl.constexpr):
    """Push to each cross-switch twin and each local peer, or pack the full local prefix."""
    tl.static_assert(WORLD == 8 or WORLD == 16)
    tl.static_assert(ISLANDS == WORLD // 4)
    cache_ptr = Cache.to(tl.pointer_type(tl.int32))
    stage_ptr = Stage.to(tl.pointer_type(tl.int32))
    output_ptr = Output.to(tl.pointer_type(tl.int32))
    rank = tl.load(Rank).to(tl.int64)
    valid_rank = (rank >= 0) & (rank < WORLD)
    target_idx = tl.program_id(1).to(tl.int64)
    cross_targets: tl.constexpr = ISLANDS - 1
    if tl.load(Completed) == 0 and valid_rank:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        d = tl.where(target_idx < cross_targets, (target_idx + 1) * 4, target_idx - cross_targets + 1)
        peer = rank ^ d
        _push_or_pack(cache_ptr, Table, stage_ptr, Addresses, output_ptr, end, rank, target_idx, peer,
                      COLUMNS, CACHE_PAGES, PAGE, WORLD, FAST_LIMIT, SLOT_ROWS, WORDS, BLOCK)
    if tl.program_id(0) == 0 and target_idx == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


@triton.jit
def _twohop_hop2_or_unpack(Stage, Addresses, End, Rank, Ready, Output, Signal,
                           WORLD: tl.constexpr, ISLANDS: tl.constexpr, MAXIMUM: tl.constexpr,
                           FAST_LIMIT: tl.constexpr, SLOT_ROWS: tl.constexpr,
                           WORDS: tl.constexpr, BLOCK: tl.constexpr):
    """Forward cross-switch twins to local peers and unpack the local and twin slots."""
    tl.static_assert(WORLD == 8 or WORLD == 16)
    tl.static_assert(ISLANDS == WORLD // 4)
    stage_ptr = Stage.to(tl.pointer_type(tl.int32))
    output_ptr = Output.to(tl.pointer_type(tl.int32))
    rank = tl.load(Rank).to(tl.int64)
    valid_rank = (rank >= 0) & (rank < WORLD)
    target_idx = tl.program_id(1).to(tl.int64)
    if tl.load(Ready) == 0 and valid_rank and target_idx < 3:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        blocks = tl.num_programs(0).to(tl.int64)
        if end <= FAST_LIMIT:
            world = tl.cast(WORLD, tl.int64)
            width = tl.cast(WORDS, tl.int64)
            words = tl.arange(0, BLOCK).to(tl.int64)
            local_peer = rank ^ (target_idx + 1)
            if (local_peer >= 0) & (local_peer < world):
                dst_base = tl.load(Addresses + local_peer).to(tl.pointer_type(tl.int32))
                # XOR changes only the island bits and visits every other island once.
                for c in tl.static_range(1, ISLANDS):
                    twin = rank ^ (c * 4)
                    if (twin >= 0) & (twin < world):
                        twin_end = tl.maximum(end - twin + world - 1, 0) // world
                        twin_off = twin * tl.cast(SLOT_ROWS, tl.int64) * width
                        first = tl.program_id(0).to(tl.int64) * 4
                        while first < twin_end:
                            row = first + tl.arange(0, 4).to(tl.int64)
                            mask = (row[:, None] < twin_end) & (words[None, :] < width)
                            offsets = twin_off + row[:, None] * width + words[None, :]
                            # Keep each twin slot cached for reuse by the three intra-switch programs.
                            data = tl.load(stage_ptr + offsets, mask=mask, other=0)
                            tl.store(dst_base + offsets, data, mask=mask)
                            if target_idx == 0:
                                grow = row * world + twin
                                tl.store(output_ptr + grow[:, None] * width + words[None, :], data, mask=mask)
                            first += blocks * 4
                _unpack_slot(stage_ptr, output_ptr, end, local_peer, WORLD, SLOT_ROWS, WORDS, BLOCK)
        else:
            gid = tl.program_id(0).to(tl.int64) + target_idx * blocks
            _read_peers(Addresses, output_ptr, end, gid, blocks * 3, WORLD, WORDS, BLOCK)
    if tl.program_id(0) == 0 and target_idx == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


@triton.jit
def _twohop_unpack_tail(Stage, End, Rank, Ready, Output, Signal,
                        WORLD: tl.constexpr, ISLANDS: tl.constexpr, MAXIMUM: tl.constexpr,
                        FAST_LIMIT: tl.constexpr, SLOT_ROWS: tl.constexpr,
                        WORDS: tl.constexpr, BLOCK: tl.constexpr):
    """Unpack the remaining cross-switch slots forwarded by the local peers."""
    tl.static_assert(WORLD == 8 or WORLD == 16)
    tl.static_assert(ISLANDS == WORLD // 4)
    stage_ptr = Stage.to(tl.pointer_type(tl.int32))
    output_ptr = Output.to(tl.pointer_type(tl.int32))
    rank = tl.load(Rank).to(tl.int64)
    valid_rank = (rank >= 0) & (rank < WORLD)
    target_idx = tl.program_id(1).to(tl.int64)
    if tl.load(Ready) == 0 and valid_rank and target_idx < 3:
        end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), MAXIMUM)
        if end <= FAST_LIMIT:
            for c in tl.static_range(1, ISLANDS):
                owner = rank ^ (c * 4) ^ (target_idx + 1)
                _unpack_slot(stage_ptr, output_ptr, end, owner, WORLD, SLOT_ROWS, WORDS, BLOCK)
    if tl.program_id(0) == 0 and target_idx == 0:
        tl.store(Signal + tl.arange(0, 8).to(tl.int64), 0)


def _unwrap_tensor(value):
    while True:
        if isinstance(value, FunctionalTensor):
            value = value.elem
        elif torch._is_functional_tensor(value):
            torch._sync(value)
            value = torch._from_functional_tensor(value)
        elif torch._C._functorch.is_functorch_wrapped_tensor(value):
            value = torch._C._functorch.get_unwrapped(value)
        else:
            return value


def _check_tensors(cache, *others):
    operands = (cache, *others)
    if any(not isinstance(value, torch.Tensor) for value in operands):
        raise TypeError("history transfer operands must be tensors")
    if any(value.layout != torch.strided or value.is_nested for value in operands):
        raise ValueError("history transfer requires strided tensors")
    if any(value.device != cache.device or not value.is_contiguous() for value in operands):
        raise ValueError("history transfer operands must be contiguous on one device")
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        modes = set()
        for value in operands:
            inner = _unwrap_tensor(value)
            modes.add(inner.fake_mode if isinstance(inner, FakeTensor) else None)
        if len(modes) != 1:
            raise ValueError("history transfer operands must share one FakeTensorMode")


def _check_metadata(table, end, page, rows):
    if table.ndim != 1 or table.dtype != torch.int32 or table.numel() * page < rows:
        raise ValueError("history transfer requires a complete one-dimensional int32 page table")
    if end.shape != (1,) or end.dtype != torch.int64:
        raise ValueError("history end must be a single int64 value of shape (1,)")


def _byte_span(value):
    value = _unwrap_tensor(value)
    offset = value.storage_offset() * value.element_size()
    if value.is_meta or is_fake(value):
        storage, start = value.untyped_storage()._cdata, offset
    else:
        # Independent storage objects can refer to the same foreign allocation.
        storage, start = None, value.data_ptr()
    required = 4 if value.dtype in (torch.uint8, torch.float8_e4m3fn) else value.element_size()
    if offset % required or start % required:
        if value.dtype in (torch.uint8, torch.float8_e4m3fn):
            raise ValueError("history records require word-aligned storage offsets and addresses")
        raise ValueError("history operands require naturally aligned storage offsets and addresses")
    return storage, start, start + value.nbytes


def _check_storage(reads: list[torch.Tensor], writes: list[torch.Tensor]) -> None:
    spans = [_byte_span(value) for value in reads]
    for value in writes:
        storage, begin, stop = _byte_span(value)
        if any(storage == other and begin < right and left < stop for other, left, right in spans):
            raise ValueError("history destinations and signals must not overlap any other operand")
        spans.append((storage, begin, stop))


# Keep the runtime pointer check in the graph without declaring a write to the stage.
_guard_storage = torch.library.custom_op("flare::interleaved_history_guard_storage", _check_storage, mutates_args=())
_guard_storage.register_fake(_check_storage)
_guard_storage.register_effect(torch.library.EffectType.ORDERED)


def _launch_device_context(device, *args):
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    unwrapped = tuple(_unwrap_tensor(arg) for arg in args)
    if detect_fake_mode(unwrapped) is not None or any(is_fake(arg) for arg in unwrapped):
        return nullcontext()
    return torch.cuda.device(device)


def validate_history(cache, table, end, rank, stage, addresses, output, signals):
    """Check transfer geometry without inspecting device values."""
    if not isinstance(signals, (tuple, list)) or len(signals) != 4:
        raise ValueError("history transfer requires four BF16 collective signal rows")
    _check_tensors(cache, table, end, rank, stage, addresses, output, *signals)
    if cache.ndim != 3 or output.ndim != 2 or stage.ndim != 2:
        raise ValueError("history transfer requires paged source and matrix staging/output")
    pages, page, width = cache.shape
    maximum, record = output.shape
    world = addresses.numel()
    if (min(pages, page, width, maximum, world) <= 0 or width != record or width % 16
            or maximum >= 2**31 or maximum % world or stage.shape != (maximum // world, width)):
        raise ValueError("history transfer requires whole interleaved records and 16-byte widths")
    if cache.dtype not in (torch.uint8, torch.float8_e4m3fn) or stage.dtype != torch.uint8 or output.dtype != cache.dtype:
        raise TypeError("history transfer preserves uint8 or E4M3 bytes through uint8 staging")
    _check_metadata(table, end, page, stage.shape[0])
    if (rank.shape != (1,) or rank.dtype != torch.int64
            or addresses.ndim != 1 or addresses.dtype != torch.int64):
        raise ValueError("history transfer requires an int64 rank and one-dimensional int64 addresses")
    if any(value.shape != (1, 8) or value.dtype != torch.bfloat16 for value in signals):
        raise ValueError("history transfer requires four BF16 collective signal rows")
    _check_storage([cache, table, end, rank, addresses], [stage, output, *signals])


class PreparedInterleavedHistory:
    """Publish local history, copy peer bytes, then release the shared stage.

    Signal inputs are written by the copy kernels. Their collective outputs are
    copy inputs, so compilation preserves both publication and reuse boundaries.
    The caller retains all storage and maps every address before preparation.
    """

    def __init__(self, cache, table, end, rank, stage, addresses, output, signals, *,
                 runtime, session, coordinator, name):
        validate_history(cache, table, end, rank, stage, addresses, output, signals)
        self.cache, self.table, self.end, self.rank = cache, table, end, rank
        self.stage, self.addresses, self.output = stage, addresses, output
        self.packed, self.ready, self.copied, self.completed = signals
        self.world, self.maximum = addresses.numel(), output.shape[0]
        self.publish = PreparedAllReduce(self.packed, self.ready, runtime=runtime, session=session,
            coordinator=coordinator, name=name + ".ready")
        self.consume = PreparedAllReduce(self.copied, self.completed, runtime=runtime, session=session,
            coordinator=coordinator, name=name + ".consumed")

    def functional(self):
        if self.output is not None:
            self.output_layout = tuple(self.output.shape), self.output.dtype
            self.table = self.end = self.output = None
        return self

    def __call__(self, table=None, end=None):
        if self.output is not None:
            if table is not None or end is not None:
                raise ValueError("fixed history uses the prepared table and end")
            table, end, output = self.table, self.end, self.output
        else:
            if table is None or end is None:
                raise ValueError("functional history requires both table and end")
            _check_tensors(self.cache, table, end)
            _check_metadata(table, end, self.cache.shape[1], self.stage.shape[0])
            shape, dtype = self.output_layout
            persistent = [self.stage, self.packed, self.ready, self.copied, self.completed]
            if torch.compiler.is_compiling() or get_proxy_mode() is not None:
                output = self.cache.new_empty(shape, dtype=dtype)
                _guard_storage([table, end], [self.stage, output, *persistent[1:]])
            else:
                _check_storage([table, end], persistent)
                output = self.cache.new_empty(shape, dtype=dtype)
        if not self.cache.is_cuda:
            raise ValueError("history transfer requires CUDA tensors for launch")
        with _launch_device_context(self.cache.device, self.cache, table, end, self.rank,
                                    self.stage, self.addresses, output, self.packed, self.ready,
                                    self.copied, self.completed):
            return self._launch(table, end, output)

    def _launch(self, table, end, output):
        words = self.cache.shape[2] // 4
        block = triton.next_power_of_2(words)
        stage_rows = self.stage.shape[0]
        if self.world in (8, 16) and stage_rows % self.world == 0:
            islands = self.world // 4
            slot_rows = stage_rows // self.world
            blocks = min(64, max(1, triton.cdiv(slot_rows, 4)))
            torch.library.wrap_triton(_twohop_hop1_or_pack)[(blocks, islands + 2)](
                self.cache, table, end, self.rank, self.completed,
                self.stage, self.addresses, output, self.packed,
                COLUMNS=table.numel(), CACHE_PAGES=self.cache.shape[0], PAGE=self.cache.shape[1],
                WORLD=self.world, ISLANDS=islands, MAXIMUM=self.maximum, FAST_LIMIT=stage_rows,
                SLOT_ROWS=slot_rows, WORDS=words, BLOCK=block, num_warps=4)
            self.publish(self.packed)
            torch.library.wrap_triton(_twohop_hop2_or_unpack)[(blocks, 3)](
                self.stage, self.addresses, end, self.rank, self.ready,
                output, self.packed, WORLD=self.world, ISLANDS=islands,
                MAXIMUM=self.maximum, FAST_LIMIT=stage_rows, SLOT_ROWS=slot_rows,
                WORDS=words, BLOCK=block, num_warps=4)
            self.publish(self.packed)
            torch.library.wrap_triton(_twohop_unpack_tail)[(blocks, 3)](
                self.stage, end, self.rank, self.ready,
                output, self.copied, WORLD=self.world, ISLANDS=islands,
                MAXIMUM=self.maximum, FAST_LIMIT=stage_rows, SLOT_ROWS=slot_rows,
                WORDS=words, BLOCK=block, num_warps=4)
            self.consume(self.copied)
            return output
        if self.world == 4 and stage_rows % self.world == 0:
            slot_rows = stage_rows // self.world
            blocks = min(64, max(1, triton.cdiv(slot_rows, 4)))
            torch.library.wrap_triton(_push_direct_or_pack)[(blocks, 3)](
                self.cache, table, end, self.rank, self.completed,
                self.stage, self.addresses, output, self.packed,
                COLUMNS=table.numel(), CACHE_PAGES=self.cache.shape[0], PAGE=self.cache.shape[1],
                WORLD=self.world, MAXIMUM=self.maximum, FAST_LIMIT=stage_rows,
                SLOT_ROWS=slot_rows, WORDS=words, BLOCK=block, num_warps=4)
            self.publish(self.packed)
            torch.library.wrap_triton(_unpack_direct_or_mrd)[(blocks, 3)](
                self.stage, self.addresses, end, self.rank, self.ready,
                output, self.copied, WORLD=self.world, MAXIMUM=self.maximum,
                FAST_LIMIT=stage_rows, SLOT_ROWS=slot_rows, WORDS=words, BLOCK=block, num_warps=4)
            self.consume(self.copied)
            return output
        # Bound empty-CTA work by the launch grid, not the prepared history
        # capacity. Grid-stride copies stop at the device-visible prefix length.
        torch.library.wrap_triton(_pack)[(min(1024, triton.cdiv(stage_rows, 4)),)](
            self.cache, table, end, self.rank, self.completed,
            self.stage, self.packed, COLUMNS=table.numel(),
            CACHE_PAGES=self.cache.shape[0], PAGE=self.cache.shape[1], WORLD=self.world,
            MAXIMUM=self.maximum, WORDS=words, BLOCK=block, num_warps=4)
        self.publish(self.packed)
        torch.library.wrap_triton(_unpack)[(min(1024, triton.cdiv(self.maximum, 8)),)](
            self.addresses, end, self.ready, output, self.copied,
            Rank=self.rank, WORLD=self.world, MAXIMUM=self.maximum, WORDS=words,
            BLOCK=block, num_warps=4)
        self.consume(self.copied)
        return output
