"""The latent qualifier installs recipe dependency policy before importing b12x."""

import json
import os
from pathlib import Path
import subprocess
import sys


def _scrubbed_env():
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith('B12X_') and key != 'CUDA_VISIBLE_DEVICES'
    }


def test_recipe_environment_is_applied_before_library_imports(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text(json.dumps({'architectures': ['KimiK31ForConditionalGeneration']}))
    configuration = tmp_path / 'configuration.toml'
    configuration.write_text('[paths]\nkernel_cache = "' + str(tmp_path / 'kernels') + '"\n')
    code = '''
import os
import sys
from types import ModuleType, SimpleNamespace
import torch

def no_cuda(*args, **kwargs):
    raise AssertionError('environment configuration must not initialize CUDA')
torch._C._cuda_init = no_cuda
torch.cuda._lazy_init = no_cuda
from ignition import runtime_patches
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE
from qualify.kimi_latent_prefill import configure_environment

def check_before_patches():
    assert all(os.environ[name] == value for name, value in RECIPE.b12x_environment.items())
    assert not any(name == 'b12x' or name.startswith('b12x.') for name in sys.modules)
runtime_patches.apply = check_before_patches
policy = configure_environment(sys.argv[1], sys.argv[2], [SimpleNamespace(uuid='GPU-selected')])
assert policy['recipe'] == 'kimi31'
assert policy['recipe_b12x'] == dict(RECIPE.b12x_environment)
assert policy['autotune_effort'] == 'default'
assert policy['effective_b12x']['B12X_W4A16_SMALL_M_HOST_BARRIER_RESET'] == '0'
assert policy['effective_b12x']['B12X_COMPILE_CACHE_DIR'].endswith('/kernels/b12x')
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-selected'
assert not torch.cuda.is_initialized()
sys.modules['b12x'] = ModuleType('b12x')
try:
    configure_environment(sys.argv[1], sys.argv[2], [SimpleNamespace(uuid='GPU-selected')])
except RuntimeError as error:
    assert 'before importing b12x' in str(error)
else:
    raise AssertionError('late dependency policy application was accepted')
'''
    result = subprocess.run([sys.executable, '-B', '-c', code, str(checkpoint), str(configuration)],
        cwd=Path(__file__).resolve().parents[1], env=_scrubbed_env(), text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_latent_qualifier_reads_configured_autotune_effort_and_rejects_invalid(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text(json.dumps({'architectures': ['KimiK31ForConditionalGeneration']}))
    valid_config = tmp_path / 'valid.toml'
    valid_config.write_text(
        f'[paths]\nkernel_cache = {json.dumps(str(tmp_path / "kernels"))}\n'
        '[preparation]\nautotune_effort = "audit"\n'
    )
    invalid_config = tmp_path / 'invalid.toml'
    invalid_config.write_text(
        f'[paths]\nkernel_cache = {json.dumps(str(tmp_path / "kernels"))}\n'
        '[preparation]\nautotune_effort = "bogus"\n'
    )
    code = '''
import os
import sys
from types import SimpleNamespace
import torch

def no_cuda(*args, **kwargs):
    raise AssertionError('environment configuration must not initialize CUDA')
torch._C._cuda_init = no_cuda
torch.cuda._lazy_init = no_cuda
from ignition import runtime_patches
from ignition.errors import UsageError
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE
from qualify.kimi_latent_prefill import configure_environment

patch_calls = 0
def check_before_patches():
    global patch_calls
    patch_calls += 1
    assert all(os.environ[name] == value for name, value in RECIPE.b12x_environment.items())
    assert not any(
        name == 'b12x' or name.startswith(('b12x.', 'flashinfer.experimental.b12x'))
        for name in sys.modules
    )
runtime_patches.apply = check_before_patches

policy = configure_environment(sys.argv[1], sys.argv[2], [SimpleNamespace(uuid='GPU-selected')])
assert patch_calls == 1
assert policy['recipe'] == 'kimi31'
assert policy['autotune_effort'] == 'audit'
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-selected'
assert not torch.cuda.is_initialized()

for key in [name for name in os.environ if name.startswith('B12X_')]:
    del os.environ[key]
os.environ.pop('CUDA_VISIBLE_DEVICES', None)

try:
    configure_environment(sys.argv[1], sys.argv[3], [SimpleNamespace(uuid='GPU-selected')])
except UsageError as error:
    assert 'autotune_effort' in str(error)
else:
    raise AssertionError('invalid autotune_effort was accepted')
assert patch_calls == 1
'''
    result = subprocess.run(
        [sys.executable, '-B', '-c', code, str(checkpoint), str(valid_config), str(invalid_config)],
        cwd=Path(__file__).resolve().parents[1], env=_scrubbed_env(), text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_query_qualifier_configure_applies_environment_and_reads_autotune_effort(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text(json.dumps({'architectures': ['KimiK31ForConditionalGeneration']}))
    default_config = tmp_path / 'default.toml'
    default_config.write_text(f'[paths]\nkernel_cache = {json.dumps(str(tmp_path / "kernels"))}\n')
    valid_config = tmp_path / 'valid.toml'
    valid_config.write_text(
        f'[paths]\nkernel_cache = {json.dumps(str(tmp_path / "kernels"))}\n'
        '[preparation]\nautotune_effort = "audit"\n'
    )
    invalid_config = tmp_path / 'invalid.toml'
    invalid_config.write_text(
        f'[paths]\nkernel_cache = {json.dumps(str(tmp_path / "kernels"))}\n'
        '[preparation]\nautotune_effort = "bogus"\n'
    )
    code = '''
import os
import sys
from types import SimpleNamespace
import torch

def no_cuda(*args, **kwargs):
    raise AssertionError('environment configuration must not initialize CUDA')
torch._C._cuda_init = no_cuda
torch.cuda._lazy_init = no_cuda
from ignition import runtime_patches
from ignition.cli import preparation
from ignition.errors import UsageError
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE
from qualify.kimi_query_prefill import WORLD, configure

gpus = [SimpleNamespace(uuid=f'GPU-{index}') for index in range(WORLD)]
preparation.Host.discover = classmethod(lambda cls: SimpleNamespace(gpus=gpus))

patch_calls = 0
def check_before_patches():
    global patch_calls
    patch_calls += 1
    assert all(os.environ[name] == value for name, value in RECIPE.b12x_environment.items())
    assert not any(
        name == 'b12x' or name.startswith(('b12x.', 'flashinfer.experimental.b12x'))
        for name in sys.modules
    )
runtime_patches.apply = check_before_patches

default_policy = configure(sys.argv[1], sys.argv[2])
assert patch_calls == 1
assert default_policy['recipe'] == 'kimi31'
assert default_policy['autotune_effort'] == 'default'
assert default_policy['b12x']['B12X_W4A16_SMALL_M_HOST_BARRIER_RESET'] == '0'
assert default_policy['b12x']['B12X_COMPILE_CACHE_DIR'].endswith('/kernels/b12x')

for key in [name for name in os.environ if name.startswith('B12X_')]:
    del os.environ[key]
os.environ.pop('CUDA_VISIBLE_DEVICES', None)

policy = configure(sys.argv[1], sys.argv[3])
assert patch_calls == 2
assert policy['recipe'] == 'kimi31'
assert policy['autotune_effort'] == 'audit'
assert policy['b12x']['B12X_W4A16_SMALL_M_HOST_BARRIER_RESET'] == '0'
assert policy['b12x']['B12X_COMPILE_CACHE_DIR'].endswith('/kernels/b12x')
assert policy['gpu_uuids'] == [f'GPU-{index}' for index in range(WORLD)]
assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(f'GPU-{index}' for index in range(WORLD))
assert not torch.cuda.is_initialized()

for key in [name for name in os.environ if name.startswith('B12X_')]:
    del os.environ[key]
os.environ.pop('CUDA_VISIBLE_DEVICES', None)

try:
    configure(sys.argv[1], sys.argv[4])
except UsageError as error:
    assert 'autotune_effort' in str(error)
else:
    raise AssertionError('invalid autotune_effort was accepted')
assert patch_calls == 2

preparation.Host.discover = classmethod(lambda cls: SimpleNamespace(gpus=gpus[:1]))
try:
    configure(sys.argv[1], sys.argv[3])
except ValueError as error:
    assert 'sixteen assigned GPUs' in str(error)
else:
    raise AssertionError('wrong GPU count was accepted')
assert patch_calls == 2
'''
    result = subprocess.run(
        [sys.executable, '-B', '-c', code, str(checkpoint), str(default_config), str(valid_config), str(invalid_config)],
        cwd=Path(__file__).resolve().parents[1], env=_scrubbed_env(), text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
