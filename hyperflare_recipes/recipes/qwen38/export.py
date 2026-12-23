# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Disposable Qwen storage cleared before publishing a runtime core."""

from ignition.preparation.disposable import storage_ranges


def disposable_ranges(*, cache):
    values = []
    for state in cache.values():
        for name, _, _ in state.page_fields():
            values.append(getattr(state, name))
        values.append(state.raw_k_ring)
    return storage_ranges(values)
