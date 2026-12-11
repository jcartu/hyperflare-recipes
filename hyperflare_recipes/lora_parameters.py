# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation CLI parameters for multi-LoRA serving and tiered AsyncTransfer swapping."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path
from typing import Any

from ignition.errors import UsageError
from ignition.parameters import (
    EXPLICIT_FLAGS_ATTR,
    OptionArity,
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    param,
)


class _RecordingAppendAction(argparse.Action):
    """Append repeatable option values and mark the destination explicit on the namespace."""

    def __call__(self, parser, namespace, values, option_string=None):
        items = list(getattr(namespace, self.dest, None) or ())
        items.append(values)
        setattr(namespace, self.dest, items)
        explicit = getattr(namespace, EXPLICIT_FLAGS_ATTR, None)
        if isinstance(explicit, set):
            explicit.add(self.dest)


def _normalize_adapter_paths(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, Path)):
        items = [str(raw)]
    else:
        items = [str(item) for item in raw]
    cleaned: list[str] = []
    for item in items:
        text = item.strip()
        if not text:
            raise UsageError("--lora requires a non-empty adapter directory path")
        cleaned.append(text)
    return tuple(cleaned)


def validate_device_slots(
    device_slots: int,
    adapter_count: int,
    max_concurrency: int,
    *,
    error_cls: type[Exception] = ValueError,
    label: str = "--lora-device-slots",
    concurrency_label: str = "max_concurrency",
) -> int:
    """Validate device-slot floor against min(max_concurrency, adapter_count) and return effective slots."""
    if type(adapter_count) is not int or adapter_count < 0:
        raise error_cls(f"adapter_count must be a non-negative integer, got {adapter_count!r}")
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise error_cls(f"{concurrency_label} must be a positive integer, got {max_concurrency!r}")
    if type(device_slots) is not int or device_slots < 0:
        raise error_cls(f"{label} must be a non-negative integer, got {device_slots!r}")
    if adapter_count == 0:
        return 0
    effective_slots = adapter_count if device_slots == 0 or device_slots >= adapter_count else device_slots
    min_required = min(max_concurrency, adapter_count)
    if effective_slots < min_required:
        raise error_cls(
            f"{label} ({effective_slots}) must be >= "
            f"min({concurrency_label}={max_concurrency}, adapters={adapter_count}) = {min_required} "
            "so no valid concurrent batch can exceed VRAM slot capacity"
        )
    return effective_slots


def member_digest(config_sha256: str, weights_sha256: str) -> str:
    return hashlib.sha256(f"{config_sha256}:{weights_sha256}".encode("ascii")).hexdigest()


def _file_digest(directory: Path, filename: str) -> str:
    path = directory / filename
    if not path.is_file():
        raise UsageError(f"--lora adapter directory is missing {filename}: {directory}")
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise UsageError(f"cannot read --lora input {path}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class _AdapterBank:
    """Selector-ordered paths and the content identities pinned at resolution."""

    paths: tuple[str, ...]
    digests: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        paths = _normalize_adapter_paths(self.paths)
        if len(paths) > 256:
            raise UsageError("at most 256 --lora adapters are supported per prepared core")
        digests = []
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_dir():
                raise UsageError(f"--lora adapter directory does not exist: {path}")
            digests.append(member_digest(_file_digest(path, "adapter_config.json"),
                                         _file_digest(path, "adapter_model.safetensors")))
        object.__setattr__(self, "paths", paths)
        object.__setattr__(self, "digests", tuple(digests))


@dataclass(frozen=True)
class LoRAParameters(ParameterGroup):
    """Optional multi-LoRA adapter bank and VRAM swap-slot budget."""

    default_group = "advanced options"
    manifest_prefix = "lora"

    _bank: _AdapterBank
    device_slots: int = param(
        0,
        flag="--lora-device-slots",
        metavar="N",
        min_value=0,
        scope=ParameterScope.DEPLOYMENT,
        help="hot VRAM LoRA adapter slots (0 or >= len(adapters) keeps all resident; min(max_concurrency, len(adapters)) <= N < len(adapters) enables tiered AsyncTransfer swapping)",
    )

    def __init__(self, adapters: tuple[str, ...] | None = None, device_slots: int = 0,
                 *, _bank: _AdapterBank = _AdapterBank(())):
        # replace() carries the resolved bank for placement changes. Explicit paths
        # always start a new resolution, even when they name the same directories.
        if adapters is not None:
            _bank = _AdapterBank(adapters)
        elif type(_bank) is not _AdapterBank:
            raise TypeError("expected a resolved LoRA adapter bank")
        object.__setattr__(self, "_bank", _bank)
        object.__setattr__(self, "device_slots", device_slots)

    @property
    def adapters(self) -> tuple[str, ...]:
        return self._bank.paths

    @property
    def enabled(self) -> bool:
        return len(self.adapters) > 0

    def effective_device_slots(self) -> int:
        if not self.adapters:
            return 0
        if self.device_slots <= 0 or self.device_slots >= len(self.adapters):
            return len(self.adapters)
        return int(self.device_slots)

    @property
    def tiered(self) -> bool:
        return bool(self.adapters) and 0 < self.device_slots < len(self.adapters)

    def option_arities(
        self, context: ParameterContext, *, include_multi_host: bool = True
    ) -> dict[str, OptionArity]:
        arities = super().option_arities(context, include_multi_host=include_multi_host)
        arities["--lora"] = OptionArity(1, 1)
        return arities

    def add_arguments(
        self,
        parser: argparse.ArgumentParser,
        context: ParameterContext,
        *,
        include_multi_host: bool = True,
    ) -> None:
        target = None
        for group in parser._action_groups:
            if group.title == self.default_group:
                target = group
                break
        if target is None:
            target = parser.add_argument_group(self.default_group)
        target.add_argument(
            "--lora",
            dest="lora_adapters",
            action=_RecordingAppendAction,
            default=None,
            metavar="PATH",
            help=(
                "path to a PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors); "
                "repeat to bundle multiple adapters selected per request via core_parameters.lora_adapter (1..N)"
            ),
        )
        super().add_arguments(parser, context, include_multi_host=include_multi_host)

    def resolve(
        self, args: Any, configuration: Any, alias: str, context: ParameterContext
    ) -> LoRAParameters:
        resolved = super().resolve(args, configuration, alias, context)
        explicit = getattr(args, EXPLICIT_FLAGS_ATTR, set())
        if "lora_adapters" in explicit or getattr(args, "lora_adapters", None) is not None:
            paths = getattr(args, "lora_adapters", None)
            resolved = replace(resolved, adapters=() if paths is None else paths)
        return resolved

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if type(self.device_slots) is not int or self.device_slots < 0:
            raise UsageError("--lora-device-slots must be a non-negative integer")
        if self.device_slots > 0 and not self.adapters:
            raise UsageError("--lora-device-slots requires at least one --lora adapter path")

    def load_bank(self, sites, *, shard, coordinator=None):
        from .components.lora.loader import load_lora_bank

        bank = load_lora_bank(self.adapters, sites, shard=shard)
        if coordinator is not None and not coordinator.same_on_every_rank(bank.bank_sha256):
            raise ValueError("LoRA adapter bank differs across preparation ranks")
        for adapter, pinned in zip(bank.adapters, self._bank.digests, strict=True):
            if adapter.sha256 != pinned:
                raise ValueError(f"LoRA adapter {adapter.adapter_id} differs from the preparation plan: {adapter.path}")
        return bank

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        if not self.adapters:
            return []
        return [
            ("lora.adapter_count", ParameterScope.COMBINE, len(self.adapters)),
            ("lora.member_sha256", ParameterScope.COMBINE, self._bank.digests),
            ("lora.device_slots", ParameterScope.DEPLOYMENT, self.effective_device_slots()),
            ("lora.tiered", ParameterScope.DEPLOYMENT, self.tiered),
        ]

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.adapters:
            return []
        args: list[str] = []
        for path in self.adapters:
            args.extend(("--lora", path))
        if self.device_slots > 0:
            args.extend(("--lora-device-slots", str(self.device_slots)))
        return args

    def status_parts(self, context: ParameterContext) -> list[str]:
        if not self.adapters:
            return []
        mode = (
            f"tiered ({self.effective_device_slots()}/{len(self.adapters)} VRAM slots)"
            if self.tiered
            else f"resident ({len(self.adapters)} adapters)"
        )
        return [f"lora {mode}"]

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        if not self.adapters:
            return {}
        return {
            "lora_adapters": list(self.adapters),
            "lora_device_slots": int(self.device_slots),
        }
