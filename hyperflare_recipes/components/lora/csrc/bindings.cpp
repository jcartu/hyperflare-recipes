// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "lora_common.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lora_init", &flare_lora::lora_init_launch,
          "Initialize tiered LoRA AsyncTransfer directory inside startup TuningGraph",
          py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"), py::arg("device_pool"),
          py::arg("vram_slot"), py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
          py::arg("ram_slot"), py::arg("ram_owner"), py::arg("ram_last_use"), py::arg("ram_pin_step"),
          py::arg("comp_expected"), py::arg("status_out"), py::arg("num_adapters"), py::arg("slab_bytes"),
          py::arg("configured_vram_slots"), py::arg("max_ram_slots"));

    m.def("lora_ensure_resident", &flare_lora::lora_ensure_resident_launch,
          "Ensure all active batch LoRA adapters are resident in VRAM via Helios AsyncTransfer LRU",
          py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"), py::arg("device_pool"),
          py::arg("vram_slot"), py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
          py::arg("ram_slot"), py::arg("ram_owner"), py::arg("ram_last_use"), py::arg("ram_pin_step"),
          py::arg("comp_expected"), py::arg("token_adapter_ids"), py::arg("token_scales"),
          py::arg("out_token_slots"), py::arg("num_adapters"), py::arg("slab_bytes"),
          py::arg("resident_mode"));

    m.def("lora_apply_add", &flare_lora::lora_apply_add_launch,
          "Apply heterogeneous per-token LoRA shrink + expand-add directly from DEVICE_POOL",
          py::arg("x"), py::arg("y"), py::arg("mid_scratch"), py::arg("device_pool"),
          py::arg("dir_meta"), py::arg("token_slots"), py::arg("token_scales"),
          py::arg("off_a"), py::arg("off_b"), py::arg("slab_bytes"), py::arg("pad_rank"),
          py::arg("in_features"), py::arg("out_features"), py::arg("out_col_offset"));
}
