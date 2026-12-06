# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for ForwardCache, device relocation, and warmup fast paths."""

import ast
import pickle
import zlib
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from ignition.preparation import aot, compile_pool, device_binding, inductor_tuning
from ignition.preparation.execution import GraphSignature


def _ast_reference_device_source(source, original, target, kernel_keys=None):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets, offset = [], 0
    for line in lines:
        offsets.append(offset)
        offset += len(line.encode())
    replacements = []

    def replace(node, value):
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        replacements.append((start, end, value.encode()))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in ("torch.cuda.set_device", "torch.cuda._DeviceGuard", "get_raw_stream"):
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or node.args[0].value != original:
                raise ValueError(f"unsupported compiled CUDA device binding: {ast.unparse(node)}")
            replace(node.args[0], str(target))
        elif name == "DeviceProperties":
            for keyword in node.keywords:
                if keyword.arg == "index":
                    if not isinstance(keyword.value, ast.Constant) or keyword.value.value != original:
                        raise ValueError("compiled kernel spans multiple CUDA devices")
                    replace(keyword.value, str(target))
        elif name == "async_compile.triton":
            from torch._inductor.async_compile import CompiledTritonKernels

            kernel = node.args[1]
            rebound = _ast_reference_device_source(kernel.value, original, target)
            if kernel_keys is not None:
                kernel_keys[CompiledTritonKernels.key(kernel.value)] = CompiledTritonKernels.key(rebound)
            replace(kernel, repr(rebound))
    data = source.encode()
    parts, offset = [], 0
    for start, end, value in sorted(replacements):
        parts.extend((data[offset:start], value))
        offset = end
    parts.append(data[offset:])
    return b"".join(parts).decode()


@pytest.mark.parametrize("original,target", [(0, 0), (0, 3), (2, 0)])
def test_device_source_matches_ast_reference_across_strings_comments_and_triton(original, target):
    source = f"""
# comment mentioning get_raw_stream(99) and DeviceProperties(index=99) and '''
msg = "literal get_raw_stream(99) and ''' not triple"
doc = '''
triple string mentioning torch.cuda.set_device(99) and DeviceProperties(index=99)
'''
triton_k0 = async_compile.triton('triton_k0', '''
import triton
meta = dict(device=DeviceProperties(type='cuda', index={original}, cc=120))
''', device_str='cuda')

def call(args):
    with torch.cuda._DeviceGuard({original}):
        torch.cuda.set_device({original})
        stream0 = get_raw_stream({original})
        triton_k0.run(stream=stream0)
"""
    expected_keys, actual_keys = {}, {}
    expected = _ast_reference_device_source(source, original, target, expected_keys)
    actual = device_binding._device_source(source, original, target, actual_keys)
    assert actual == expected
    assert actual_keys == expected_keys


def test_device_source_rejects_mismatched_and_non_constant_bindings():
    with pytest.raises(ValueError, match="unsupported compiled CUDA device binding"):
        device_binding._device_source("s = get_raw_stream(1)\n", 0, 2)
    with pytest.raises(ValueError, match="unsupported compiled CUDA device binding"):
        device_binding._device_source("s = get_raw_stream(dev_id)\n", 0, 2)
    with pytest.raises(ValueError, match="multiple CUDA devices"):
        device_binding._device_source("p = DeviceProperties(type='cuda', index=1)\n", 0, 2)


def test_iter_triton_assignments_extracts_names_and_rejects_bad_targets():
    source = """
# fake = async_compile.triton('fake', '''ignored''')
doc = '''
ignored = async_compile.triton('ignored', 'nope')
'''
triton_a = async_compile.triton('triton_a', '''body_a''', device_str='cuda')
triton_b = async_compile.triton('triton_b', '''body_b''', device_str='cuda')
"""
    assert list(device_binding._iter_triton_assignments(source)) == [
        ("triton_a", "body_a"),
        ("triton_b", "body_b"),
    ]
    bad = "a, b = async_compile.triton('bad', '''x''', device_str='cuda')\n"
    with pytest.raises(ValueError, match="unsupported generated Inductor kernel assignment"):
        list(device_binding._iter_triton_assignments(bad))


def test_check_only_deserialization_skips_inductor_load_and_preserves_sizes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("_load_inductor must not run during check-only cache verification")

    monkeypatch.setattr(aot, "_load_inductor", forbidden)
    payload = pickle.dumps((
        b"unused-inductor-bytes",
        [],
        [],
        (((), (), 0, torch.float32, torch.device("cuda", 0), 0),),
        True,
        (4096, 8192),
    ))
    token = aot._CHECK_ONLY.set(True)
    try:
        with device_binding.bind_device("cuda:0"):
            fn = aot.StorageBackend.deserialize_compile_artifacts(payload)
    finally:
        aot._CHECK_ONLY.reset(token)
    assert fn.artifact is None
    assert fn._serialized_artifact is None
    assert fn.invocations == []
    assert fn._cuda_allocation_sizes == (4096, 8192)


def test_materialize_for_capture_disables_serialized_artifact_retention(tmp_path, monkeypatch):
    observed = []
    fake_bound = SimpleNamespace(
        cache_hit=False,
        execution_identity=None,
        prepare_capture=lambda: 0,
    )

    class FakeCache:
        root = tmp_path

        def _load(self, owner, path, *, required=False, before_run=None):
            observed.append(aot._RETAIN_SERIALIZED.get())
            return fake_bound

    deferred = aot.DeferredCompiledForward(
        cache=FakeCache(),
        owner=object(),
        path=tmp_path / "f.bin",
        cache_hit=True,
        capture_allocation_sizes=(1024,),
        execution_identity="exec-id",
    )
    assert aot._RETAIN_SERIALIZED.get() is True
    bound = deferred.materialize_for_capture()
    assert observed == [False]
    assert aot._RETAIN_SERIALIZED.get() is True
    assert bound.cache_hit is True
    assert bound.execution_identity == "exec-id"


def test_compile_priority_submits_largest_prefill_ahead_of_decode_and_vision(tmp_path, monkeypatch):
    submitted = []

    class Pool:
        workers = 1

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, owner, path):
            submitted.append(owner.name)
            path.write_bytes(b"compiled")
            future = Future()
            future.set_result(None)
            return future

    class Selections:
        def __init__(self, *args, **kwargs):
            pass

        def release(self, bound):
            pass

    def make_bound(name):
        backend = SimpleNamespace(_cuda_allocation_sizes=(64,), _tuning_frozen=True)
        artifact = SimpleNamespace(_artifacts=SimpleNamespace(compiled_fn=backend))
        return aot.BoundForward(artifact, SimpleNamespace(name=name), False, execution_identity=f"exec-{name}")

    monkeypatch.setattr(compile_pool, "CompilePool", Pool)
    monkeypatch.setattr(inductor_tuning, "InductorSelections", Selections)
    monkeypatch.setattr(aot, "_guard_code_cache", lambda path: nullcontext())
    monkeypatch.setattr(aot, "release_unused", lambda **kwargs: None)
    monkeypatch.setattr(aot.ForwardCache, "_restore", lambda self, fwd, *, name, **kw: (None, tmp_path / f"{name}.bin"))
    monkeypatch.setattr(aot.ForwardCache, "_load", lambda self, fwd, path, **kw: make_bound(fwd.name))
    monkeypatch.setattr(aot.ForwardCache, "_warm", lambda self, bound, path, **kw: bound)
    monkeypatch.setattr(aot.ForwardCache, "_allocation_sizes", lambda self, path: (64,))

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.root, cache.device, cache.headroom_bytes = tmp_path, "cpu", 0
    cache.options, cache.compile_workers, cache.lock_gpu_clocks = MappingProxyType({}), 1, False

    functions = {
        "vision256": SimpleNamespace(name="vision256"),
        "decode1": SimpleNamespace(name="decode1"),
        "speculative4x6": SimpleNamespace(name="speculative4x6"),
        "prefill512": SimpleNamespace(name="prefill512"),
        "prefill4096": SimpleNamespace(name="prefill4096"),
    }
    signatures = {
        "vision256": GraphSignature("vision", 1, 256),
        "decode1": GraphSignature("decode", 1, 1),
        "speculative4x6": GraphSignature("speculative", 4, 6),
        "prefill512": GraphSignature("prefill", 1, 512),
        "prefill4096": GraphSignature("prefill", 1, 4096),
    }

    cache._prepare_many(
        functions, signatures, progress=None, coordinator=None,
        materialize=None, warmup=nullcontext, before_run=None, stream=True,
    )
    assert submitted == ["prefill4096", "prefill512", "speculative4x6", "decode1", "vision256"]


def test_warm_skips_second_replay_and_disk_rewrite_on_unchanged_frozen_cache_hit(tmp_path, monkeypatch):
    replays = []
    saves = []
    freeze_calls = []

    class FakeSelections:
        def __init__(self, *args, **kwargs):
            pass

        def register(self, bound):
            pass

        def warm(self, bound, warmup, *, before_run=None):
            replays.append(bound.cache_hit)
            return False

        def freeze(self, bound, *, update_serialized=True):
            freeze_calls.append(update_serialized)
            bound.execution_identity = "frozen-exec"

    monkeypatch.setattr(inductor_tuning, "InductorSelections", FakeSelections)
    monkeypatch.setattr(aot, "_save_compiled_function", lambda artifact, path: saves.append(path))

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.device, cache.root, cache.lock_gpu_clocks = "cpu", tmp_path, False

    backend = SimpleNamespace(_tuning_frozen=True, artifact=SimpleNamespace(_flare_graph=object()))
    artifact = SimpleNamespace(_artifacts=SimpleNamespace(compiled_fn=backend))
    bound = aot.BoundForward(artifact, object(), cache_hit=True)
    result = cache._warm(bound, tmp_path / "cached.bin", name="decode1")

    assert result is bound
    assert result.execution_identity == "frozen-exec"
    assert replays == [True]
    assert freeze_calls == [False]
    assert saves == []

    # Fresh compile (cache_hit=False) still freezes serialized state and writes to disk.
    fresh = aot.BoundForward(artifact, object(), cache_hit=False)
    cache._warm(fresh, tmp_path / "fresh.bin", name="decode1")
    assert freeze_calls == [False, True]
    assert saves == [tmp_path / "fresh.bin"]
