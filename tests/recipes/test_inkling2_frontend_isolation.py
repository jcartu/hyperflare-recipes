# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 frontend declaration isolation and public behavior."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_declaration_import_and_lazy_frontend_without_torch():
    script = """
import sys
sys.modules['torch'] = None
from hyperflare_recipes.recipes.inkling2 import frontend, recipe
assert frontend.SAMPLING_DEFAULTS is recipe.RECIPE.sampling_defaults

del sys.modules['torch']
from hyperflare_recipes.recipes.inkling2.frontend import FRONTEND
assert FRONTEND == frontend.frontend()
assert FRONTEND is frontend.FRONTEND
assert FRONTEND != frontend.frontend(vision=False)
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=False,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_text_preparation_and_tokenizer_asset(tmp_path):
    from ignition.preparation.frontend import PromptEncoder
    from hyperflare_recipes.recipes.inkling2 import frontend

    vocab = {token: i for i, token in enumerate(frontend.CONTROL_TOKENS)}
    vocab[frontend.END_OF_TURN] = 200006
    tokenizer = {"model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}}
    data = json.dumps(tokenizer).encode()
    (tmp_path / "tokenizer.json").write_bytes(data)
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "config.json").write_text('{"eos_token_id": 200006}')
    settings = frontend.prepare(tmp_path, vision=False)
    assert settings["prompt_encoder"] == PromptEncoder.TML_V0
    assert settings["eos_token_ids"] == [200006]
    assert "image" not in settings

    assert frontend.runtime_assets(tmp_path) == {"tokenizer": {
        "path": str(tmp_path / "tokenizer.json"),
        "sha256": hashlib.sha256(data).hexdigest(),
    }}
