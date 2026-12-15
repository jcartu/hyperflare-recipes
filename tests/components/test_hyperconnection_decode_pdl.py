# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and recipe-wiring tests for SM120/SM121 decode PDL hyperconnection."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import hyperconnection_decode_pdl as pdl
from ignition.preparation.scratch import ScratchArena


class _FakeCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        contiguous: bool = True,
        device: torch.device | None = None,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device("cuda:0") if device is None else device
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous


@pytest.mark.parametrize(
    "cap,expected_max",
    [
        ((12, 1), 64),
        ((12, 0), 32),
        ((10, 3), 32),
    ],
)
def test_decode_combine_mix_pdl_max_tokens_by_architecture(monkeypatch, cap, expected_max):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
    assert pdl.decode_combine_mix_pdl_max_tokens(torch.device("cuda:0")) == expected_max
    assert pdl.decode_combine_mix_pdl_max_tokens(torch.device("cpu")) == 32


@pytest.mark.parametrize("hidden_size,lowrank", [(2560, 320), (2048, 256)])
def test_supports_decode_combine_mix_pdl_bounds(monkeypatch, hidden_size, lowrank):
    w_down = _FakeCudaTensor((lowrank + 4, 4 * hidden_size))
    w_up = _FakeCudaTensor((4 * hidden_size, lowrank))
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 48)

    # SM121: supports 1..64, rejects 0 and 65.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    for tokens in (1, 32, 33, 40, 48, 64):
        assert pdl.supports_decode_combine_mix_pdl(
            tokens, tokens, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
        ) is True
    for bad_tokens in (0, 65):
        assert pdl.supports_decode_combine_mix_pdl(
            bad_tokens, bad_tokens, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
        ) is False
    assert pdl.supports_decode_combine_mix_pdl(
        40, 32, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
    ) is False

    # SM120: remains capped at 1..32, rejects 33..64.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert pdl.supports_decode_combine_mix_pdl(
        32, 32, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
    ) is True
    for sm121_only_tokens in (33, 40, 64):
        assert pdl.supports_decode_combine_mix_pdl(
            sm121_only_tokens, sm121_only_tokens, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
        ) is False

    # SM103 and CPU remain rejected.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    assert pdl.supports_decode_combine_mix_pdl(
        16, 16, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
    ) is False
    assert pdl.supports_decode_combine_mix_pdl(
        16, 16, hidden_size, lowrank, w_down, w_up, torch.device("cpu"), has_next_injection=True
    ) is False


@pytest.mark.parametrize(
    "cap,bad_tokens",
    [
        ((12, 0), 33),
        ((12, 0), 40),
        ((12, 1), 0),
        ((12, 1), 65),
    ],
)
def test_warmup_decode_combine_mix_pdl_rejects_above_arch_cap(monkeypatch, cap, bad_tokens):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
    with pytest.raises(ValueError, match="decode PDL combine_mix supports"):
        pdl.warmup_decode_combine_mix_pdl(
            tokens=bad_tokens,
            hidden_size=2560,
            lowrank=320,
            has_next_injection=True,
            fuse_mlp=False,
            eps=1e-6,
            device=torch.device("cuda:0"),
        )


@pytest.mark.parametrize(
    "cap,tokens,expected_allow",
    [
        ((12, 1), 40, True),
        ((12, 1), 64, True),
        ((12, 1), 65, False),
        ((12, 0), 32, True),
        ((12, 0), 40, False),
    ],
)
def test_qwen38_decoder_and_mtp_wire_decode_combine_mix_arch_cap(monkeypatch, cap, tokens, expected_allow):
    """PreparedDecoder and PreparedMTP gate allow_combine_mix using the architecture cap."""
    from hyperflare_recipes.components import (
        embedding as embedding_mod,
        gated_delta as gdn_mod,
        linear as linear_mod,
    )
    from hyperflare_recipes.recipes.qwen38 import (
        attention as attention_mod,
        decoder as decoder_mod,
        hyperconnection as hc_mod,
        moe as moe_mod,
        mtp as mtp_mod,
        ple as ple_mod,
    )
    from ignition.components import sampling as sampling_mod

    fake_cuda = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
    for fn_name in ("zeros", "ones", "empty", "full", "arange", "tensor"):
        orig_fn = getattr(torch, fn_name)
        monkeypatch.setattr(
            torch,
            fn_name,
            lambda *a, _orig=orig_fn, device=None, **kw: _orig(
                *a, device="cpu" if device is fake_cuda else device, **kw
            ),
        )

    decoder_calls: list[dict] = []
    mtp_calls: list[dict] = []

    class _CudaDeviceTensor:
        def __init__(self, backing: torch.Tensor):
            self._backing = backing
            self.device = fake_cuda
            self.shape = backing.shape
            self.dtype = backing.dtype
            self.nbytes = backing.nbytes

        def is_contiguous(self) -> bool:
            return self._backing.is_contiguous()

        def data_ptr(self) -> int:
            return self._backing.data_ptr()

        def __getitem__(self, item):
            return self._backing[item]

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.scratch = SimpleNamespace(output=torch.zeros((tokens, 2560)))
            self.output = torch.zeros((tokens, 2560))
            self.all_inputs_encoded = False
            self.accepts_input_encoded = False
            self.experts = SimpleNamespace(reduces_into_shared=False)
            self.gate = SimpleNamespace(outputs_mxfp8=False)
            self.norm_gain = torch.ones((10240,), dtype=torch.float32)
            self.eps = 1e-6

        def prepare_embed_init(self):
            return False

        def prepare_residual_down_mix(self, *args, **kwargs):
            return False

        def prepare_residual_norm(self, *args, **kwargs):
            return None

    class _RecordingDecoderHC(_StubOp):
        def prepare_combine_norm(self, *args, **kwargs):
            decoder_calls.append(kwargs)

    class _RecordingMtpHC(_StubOp):
        def prepare_combine_norm(self, *args, **kwargs):
            mtp_calls.append(kwargs)

    monkeypatch.setattr(embedding_mod, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(attention_mod, "PreparedAttention", _StubOp)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _StubOp)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _StubOp)
    monkeypatch.setattr(ple_mod, "PreparedPLE", _StubOp)
    monkeypatch.setattr(linear_mod, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(linear_mod, "QuantizedProjection", _StubOp)
    monkeypatch.setattr(sampling_mod, "PreparedCompletion", lambda *a, **kw: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(
        sampling_mod,
        "PreparedSampling",
        lambda *a, **kw: SimpleNamespace(broadcast_tensors=(), prepare=lambda: None, attach_broadcast=lambda b: b),
    )

    # 1. PreparedDecoder in decode mode.
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _RecordingDecoderHC)

    @dataclass(frozen=True)
    class _DummyHCScratch:
        block_input: torch.Tensor

    class _DecoderScratch:
        def __init__(self, n: int):
            self.embedding = torch.zeros((n, 2560))
            self.residual = _CudaDeviceTensor(torch.zeros((n, 10240)))
            self.hidden = _CudaDeviceTensor(torch.zeros((n, 2560)))
            self.sample_hidden = torch.zeros((1, 2560))
            self.logits = torch.zeros((1, 16))
            self.local_logits = torch.zeros((1, 8))
            self.hyperconnection = _DummyHCScratch(block_input=torch.zeros((n, 2560)))
            self.gdn = object()
            self.qsa = object()
            self.ple = object()
            self.moe = object()

        def rows(self, n: int, seqs: int):
            return _DecoderScratch(n)

    def _make_layer():
        ple = SimpleNamespace(key_proj=SimpleNamespace(weight=None), value_proj=SimpleNamespace(weight=None))
        return SimpleNamespace(
            attn_hyper_connection=SimpleNamespace(
                input_mix_weight_down=SimpleNamespace(weight=torch.empty((320, 10240)))
            ),
            mlp_hyper_connection=object(),
            self_attn=object(),
            linear_attn=object(),
            ple=ple,
        )

    language = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=None),
        layers=[_make_layer(), _make_layer()],
        hyper_connection_mixer=object(),
    )
    weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=SimpleNamespace(weight=None)),
        layers=[SimpleNamespace(attention={}, moe=SimpleNamespace()) for _ in range(2)],
        shard=SimpleNamespace(rank=0, world_size=1),
    )
    state = SimpleNamespace(
        tokens=tokens,
        rows=1,
        mode="decode",
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((4,), dtype=torch.int32),
            row_generations=torch.zeros((4,), dtype=torch.int64),
            live_rows=torch.zeros((1,), dtype=torch.int32),
            sample_enabled=torch.zeros((4,), dtype=torch.int32),
        ),
        requests=object(),
        ple=SimpleNamespace(token_ids=None),
        gdn=SimpleNamespace(num_tokens=None),
        qsa=SimpleNamespace(main_block_table=torch.full((1, 2), -1, dtype=torch.int32)),
        gdn_partitions=None,
        pool=SimpleNamespace(
            layout=SimpleNamespace(speculative_tokens=0),
            gdn={0: None, 1: None},
            ple_convolution=None,
        ),
        prepare_hidden=lambda *a, **kw: None,
        prepare_rope_delta=lambda *a, **kw: None,
        prepare_residual=lambda *a, **kw: None,
    )
    decoder_mod.PreparedDecoder(
        weights, _DecoderScratch(tokens), state, {}, None, None, ScratchArena("cpu"),
        None, None, None, session=None, name=f"decode{tokens}",
    )
    assert decoder_calls, "PreparedDecoder did not call prepare_combine_norm"
    assert all(call["allow_combine_mix"] is expected_allow for call in decoder_calls)
    mlp_calls = [call for call in decoder_calls if call["name"].endswith(".mlp_combine_norm")]
    assert mlp_calls and all(call["fuse_mlp"] is expected_allow for call in mlp_calls)

    # 2. PreparedMTP.
    monkeypatch.setattr(mtp_mod, "PreparedHyperconnection", _RecordingMtpHC)
    monkeypatch.setattr(mtp_mod, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(mtp_mod, "PreparedMTPFeedback", _StubOp)
    monkeypatch.setattr(mtp_mod, "PreparedAttention", _StubOp)
    monkeypatch.setattr(mtp_mod, "PreparedQwenMoe", _StubOp)
    monkeypatch.setattr(mtp_mod, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(mtp_mod, "QuantizedProjection", _StubOp)

    mtp_scratch = SimpleNamespace(
        embedding_ids=torch.zeros((tokens,), dtype=torch.int64),
        embedding=torch.zeros((tokens, 2560), dtype=torch.bfloat16),
        residual=_CudaDeviceTensor(torch.zeros((tokens, 10240), dtype=torch.bfloat16)),
        hidden=torch.zeros((tokens, 2560), dtype=torch.bfloat16),
        selected_hidden=torch.zeros((1, 2560), dtype=torch.bfloat16),
        logits=torch.zeros((1, 16), dtype=torch.float32),
        local_logits=torch.zeros((1, 16), dtype=torch.float32),
        hyperconnection=_DummyHCScratch(block_input=torch.zeros((tokens, 2560), dtype=torch.bfloat16)),
        qsa=SimpleNamespace(output=torch.zeros((tokens, 2560), dtype=torch.bfloat16)),
        moe=object(),
    )
    mtp_layer = SimpleNamespace(
        attn_hyper_connection=object(),
        mlp_hyper_connection=object(),
        self_attn=object(),
    )
    mtp_weights = SimpleNamespace(
        module=SimpleNamespace(layers=[mtp_layer], hyper_connection_mixer=object()),
        embedding=torch.empty((16, 2560), dtype=torch.bfloat16),
        attention={},
        moe=SimpleNamespace(),
        draft_head=None,
        lm_head=torch.empty((16, 2560), dtype=torch.bfloat16),
    )
    token_ids = _CudaDeviceTensor(torch.zeros((tokens,), dtype=torch.int64))
    target_hidden = _CudaDeviceTensor(torch.zeros((tokens, 10240), dtype=torch.bfloat16))
    metadata = SimpleNamespace(request_ids=_CudaDeviceTensor(torch.zeros((tokens,), dtype=torch.int32)))
    output_indices = _CudaDeviceTensor(torch.zeros((1,), dtype=torch.int64))
    mtp_mod.PreparedMTP(
        mtp_weights, mtp_scratch, token_ids, target_hidden, object(), metadata, object(),
        ScratchArena("cpu"), output_indices=output_indices, session=None, name=f"mtp{tokens}",
    )
    assert len(mtp_calls) == 1
    assert mtp_calls[0]["allow_combine_mix"] is expected_allow


def test_get_compiled_rejects_m_over_32_on_non_sm121(monkeypatch):
    """Defense-in-depth: direct _get_compiled rejects M>32 on non-SM121 devices."""
    import contextlib
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    monkeypatch.setattr(hc_pdl, "decode_combine_mix_pdl_max_tokens", lambda _d: 32)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: contextlib.nullcontext())
    # Pre-populate the combine_norm cache entry so _get_compiled reaches the Down branch.
    key_cn = ("cn", 0, 2560, False, False)
    monkeypatch.setitem(hc_pdl._CACHE, key_cn, object())
    monkeypatch.delitem(
        hc_pdl._CACHE, ("dn", 0, 10240, 320, True, False, 40, False), raising=False
    )
    with pytest.raises(ValueError, match="at most 32 tokens"):
        hc_pdl._get_compiled(
            device=torch.device("cuda", 0),
            tokens=40,
            hidden_size=2560,
            lowrank=320,
            has_next_injection=True,
            fuse_mlp=False,
            eps=1e-6,
            use_m1=False,
            use_pdl=False,
        )


def test_down_dsmem16_pdl_kernel_ast_orders_pdl_wait_before_gmem_and_launch():
    """DownDsmem16Pdl.kernel waits on prior PDL before global loads and _pdl_launch."""
    import ast
    import inspect
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    src = inspect.getsource(hc_pdl.DownDsmem16Pdl.kernel)
    tree = ast.parse(inspect.cleandoc(src))
    wait_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_pdl_wait"
    ]
    launch_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_pdl_launch"
    ]
    gmem_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id.startswith(("ld_global", "st_global"))
    ]
    assert wait_lines, "DownDsmem16Pdl.kernel must emit _pdl_wait()"
    assert launch_lines, "DownDsmem16Pdl.kernel must emit _pdl_launch()"
    assert gmem_lines, "DownDsmem16Pdl.kernel must emit global loads"
    assert min(wait_lines) < min(launch_lines)
    assert min(wait_lines) < min(gmem_lines)
