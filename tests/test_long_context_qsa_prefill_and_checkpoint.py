"""Tests for long-context QSA prefill chunk capping, chunked pooled scoring, and periodic SSD prefill checkpoints."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import pytest

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.scheduler import Request, SamplingParams, Scheduler, SchedulerConfig
from test_mlx_vlm_qwen4_exp_compat import _tiny_config
from test_scheduler_boundary_completion import (
    _assert_restored_matches_cold,
    _chunked_scheduler_rig,
)


def test_pooled_selection_mask_chunked_matches_unchunked_exact(monkeypatch):
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer

    cfg = _tiny_config()
    indexer = Qwen4ExpQSAIndexer(cfg.text_config, rotary_emb=None)
    mx.random.seed(42)

    for past_len, seq_len in [(0, 29), (32, 23), (64, 37)]:
        key_len = past_len + seq_len
        blocks = key_len // indexer.compress_ratio
        query = mx.random.normal((1, indexer.n_heads, seq_len, indexer.head_dim)).astype(
            mx.float16
        )
        pooled_keys = mx.random.normal((1, blocks, indexer.head_dim)).astype(mx.float16)

        monkeypatch.setattr(indexer, "_POOLED_SCORE_MAX_ELEMENTS", 10**9, raising=False)
        expected = indexer._pooled_selection_mask(query, pooled_keys, past_len, key_len)

        monkeypatch.setattr(indexer, "_POOLED_SCORE_MAX_ELEMENTS", 64, raising=False)
        actual = indexer._pooled_selection_mask(query, pooled_keys, past_len, key_len)

        mx.eval(expected, actual)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert bool(mx.array_equal(actual, expected)), (
            f"Mismatch for past_len={past_len}, seq_len={seq_len}"
        )


def test_long_context_qsa_prefill_cap():
    sched = Scheduler.__new__(Scheduler)
    sched.config = SchedulerConfig(prefill_step_size=2048)
    sched._glm_dsa_adaptive_prefill = None
    sched._minimax_m3_adaptive_prefill = None
    sched._qwen35_ane_pipeline = None
    sched._qwen35_prefill_floor = 0
    sched._qwen4_wide_prefill_step = 0
    sched._qwen4_wide_first_chunk = False
    sched._contended_prefill_cap = lambda: 0

    monitor = MagicMock()
    monitor.is_qwen4_gathered_prefill_profile.return_value = True
    sched.memory_monitor = monitor

    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=0) == 2048
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=127_999) == 2048
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=128_000) == 1024
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=399_999) == 1024
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=400_000) == 512
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=800_000) == 512

    monitor.is_qwen4_gathered_prefill_profile.return_value = False
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=600_000) == 2048


@pytest.mark.parametrize("path", ["external", "chunked"])
@pytest.mark.parametrize(
    "chunk_ms, expected",
    [
        # A model at 3 ms/token settles at 1024 instead of running 6 s chunks.
        (lambda index, n: 3 * n, [2048, 1024, 1024, 1024, 1024, 1024, 1024]),
        (lambda index, n: 100 * n, [2048, 1024, 512, 256, 256]),
        # A cold first chunk does not leave the whole prompt on small chunks.
        (lambda index, n: 5000 if index == 0 else 200, [2048, 1024, 2048, 2048]),
        (lambda index, n: 3999, [2048, 2048, 2048, 2048]),
    ],
    ids=["slow", "floor", "cold_start", "within_limit"],
)
def test_slow_chunks_shrink_the_next_prefill_chunk(
    mock_tokenizer, monkeypatch, path, chunk_ms, expected
):
    now = [100.0]
    monkeypatch.setattr("omlx.scheduler.time.perf_counter", lambda: now[0])
    chunks = []

    def forward(tokens, **kwargs):
        now[0] += chunk_ms(len(chunks), tokens.shape[1]) / 1000.0
        chunks.append(tokens.shape[1])

    model = MagicMock(side_effect=forward, layers=[], spec=["layers"])
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(
            prefill_step_size=2048, chunked_prefill=True, paged_cache_block_size=0
        ),
    )
    prompt = [1] * (sum(expected) + 1)
    request = Request(
        request_id="slow", prompt=prompt, sampling_params=SamplingParams()
    )
    request.prompt_token_ids = prompt
    request.num_prompt_tokens = len(prompt)
    cache = [SimpleNamespace(state=mx.zeros(1), offset=0)]
    if path == "external":
        scheduler._do_external_prefill(request, prompt, cache)
    else:
        state = scheduler._begin_prefill(request, prompt, cache)
        while not scheduler._step_prefill_chunk(state):
            pass
    assert chunks == expected


def test_periodic_prefill_checkpoint_survives_metal_error(mock_tokenizer, tmp_path, monkeypatch):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    scheduler.config.chunked_prefill = False
    scheduler.config.prefill_step_size = 4
    scheduler.config.prefill_checkpoint_interval_tokens = 8

    prompt = [3 + (i * 5) % 11 for i in range(24)]
    calls = 0
    orig_call = type(model).__call__

    def fail_on_fourth_chunk(self_model, inputs, cache=None, **kwargs):
        nonlocal calls
        if self_model is model:
            calls += 1
            if calls == 4:
                raise RuntimeError(
                    "[METAL] Command buffer execution failed: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)."
                )
        return orig_call(self_model, inputs, cache=cache, **kwargs)

    monkeypatch.setattr(type(model), "__call__", fail_on_fourth_chunk)
    try:
        req = Request("req-metal-err", list(prompt), SamplingParams(max_tokens=4))
        scheduler.add_request(req)
        step_out = scheduler.step()
        assert calls == 4
        assert any(o.finish_reason == "error" for o in step_out.outputs)

        table, _ = prefix.fetch_cache("probe-metal", prompt)
        assert table is not None and table.num_tokens == 8, f"Expected 8 checkpointed tokens, got {table}"
        prefix.release_cache("probe-metal")

        monkeypatch.setattr(type(model), "__call__", orig_call)
        _assert_restored_matches_cold(model, scheduler, prefix, prompt, 8)
    finally:
        scheduler.shutdown()


def test_periodic_prefill_checkpoint_flushes_on_memory_abort(mock_tokenizer, tmp_path, monkeypatch):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    scheduler.config.chunked_prefill = False
    scheduler.config.prefill_step_size = 4
    scheduler.config.prefill_checkpoint_interval_tokens = 16

    prompt = [2 + (i * 7) % 11 for i in range(24)]
    orig_check = Scheduler._check_post_prefill_memory

    def abort_at_12(self, *, processed_tokens, **kwargs):
        if processed_tokens >= 12:
            raise RuntimeError("Hard memory limit reached during prefill")
        return orig_check(self, processed_tokens=processed_tokens, **kwargs)

    monkeypatch.setattr(Scheduler, "_check_post_prefill_memory", abort_at_12)
    try:
        req = Request("req-mem-abort", list(prompt), SamplingParams(max_tokens=4))
        scheduler.add_request(req)
        step_out = scheduler.step()
        assert any(o.finish_reason == "error" for o in step_out.outputs)

        table, _ = prefix.fetch_cache("probe-mem", prompt)
        assert table is not None and table.num_tokens == 12, f"Expected 12 flushed tokens, got {table}"
        prefix.release_cache("probe-mem")
        _assert_restored_matches_cold(model, scheduler, prefix, prompt, 12)
    finally:
        scheduler.shutdown()


def test_periodic_prefill_checkpoint_preserves_final_store(mock_tokenizer, tmp_path):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    scheduler.config.chunked_prefill = False
    scheduler.config.prefill_step_size = 4
    scheduler.config.prefill_checkpoint_interval_tokens = 8

    prompt = [4 + (i * 3) % 11 for i in range(24)]
    try:
        req = Request("req-normal", list(prompt), SamplingParams(max_tokens=2))
        scheduler.add_request(req)
        for _ in range(20):
            scheduler.step()
            if "req-normal" not in scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)

        # fetch_cache leaves >= 1 token to prefill on exact match, so query with an extra suffix token.
        probe_prompt = list(prompt) + [1]
        table, _ = prefix.fetch_cache("probe-normal", probe_prompt)
        assert table is not None and table.num_tokens == 23
        prefix.release_cache("probe-normal")
        _assert_restored_matches_cold(model, scheduler, prefix, probe_prompt, 23)
    finally:
        scheduler.shutdown()
