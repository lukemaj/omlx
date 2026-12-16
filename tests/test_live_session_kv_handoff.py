import concurrent.futures
import threading
import time
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from omlx.scheduler import CacheTypeRegistry
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.scheduler import Request, Scheduler


def _make_stub_scheduler():
    s = object.__new__(Scheduler)
    s.config = SimpleNamespace(paged_cache_block_size=2048)
    s.model = SimpleNamespace()
    s.block_aware_cache = object()
    s.paged_ssd_cache_manager = object()
    s.running = {"r1": object()}
    s.prefilling = []
    s.waiting = []
    s._prefix_cache_prepared = set()
    s._ssd_prefetches = {}
    s._live_session_kv_lock = threading.Lock()
    s._live_session_kv = None
    s._live_session_kv_timer = None
    s._admission_paused_flag = False
    s._pending_pressure_clear = False
    s._pending_reclaim_request = False
    s._memory_limit_bytes = 0
    s._unreconstructible_cache_model = False
    s._cache_probe_seqs = []
    s._last_prefix_cache_lookup = None
    s._prefix_cache_for = lambda req: s.block_aware_cache
    s._model_has_unreconstructible_cache = lambda: False
    return s


def _make_req(rid: str, tokens: list[int], bypass: bool = False):
    r = SimpleNamespace(
        request_id=rid,
        prompt_token_ids=list(tokens),
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
        bypass_prefix_cache=bypass,
        block_table=None,
        prompt_cache=None,
        cached_tokens=0,
        shared_prefix_blocks=0,
        remaining_tokens=[],
        pending_prefix_cache_tokens=0,
        memory_requeues=0,
    )
    return r


def _make_qwen4_cache_to_store(n_stored: int, n_total: int):
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import QSATurboQuantKVCache

    tq = QSATurboQuantKVCache(4.0, 42)
    k = mx.random.normal((1, 2, n_total, 256)).astype(mx.float16)
    v = mx.random.normal((1, 2, n_total, 256)).astype(mx.float16)
    tq.update_and_fetch(k, v)
    ik = mx.random.normal((1, n_total, 64)).astype(mx.float16)
    pos = mx.arange(n_total, dtype=mx.int32)[None, :]
    tq._restore_indexer_state(ik, pos)
    mx.eval(tq.packed, tq.index_keys, tq.index_position_ids)

    tq_h = CacheTypeRegistry.get_handler_by_class_name("QSATurboQuantKVCache")
    arr = ArraysCache(size=2)
    arr.cache[0] = mx.ones((1, 4, 8), dtype=mx.float16)
    arr.cache[1] = mx.full((1, 4, 8, 8), 2.5, dtype=mx.float16)
    mx.eval(arr.cache[0], arr.cache[1])
    arr_h = CacheTypeRegistry.get_handler_by_class_name("ArraysCache")

    return [
        {
            "state": tq_h.serialize_state(tq),
            "meta_state": tq_h.serialize_meta_state(tq),
            "class_name": "QSATurboQuantKVCache",
            "cache_type": "QSATurboQuantKVCache",
        },
        {
            "state": arr_h.serialize_state(arr),
            "meta_state": arr_h.serialize_meta_state(arr),
            "class_name": "ArraysCache",
            "cache_type": "ArraysCache",
        },
    ]


def test_live_session_hit_reconstructs_exact_boundary_and_skips_ssd_prefetch():
    s = _make_stub_scheduler()
    prefix = list(range(4200))
    cache_to_store = _make_qwen4_cache_to_store(n_stored=4200, n_total=4250)
    done_fut = concurrent.futures.Future()
    done_fut.set_result(None)

    r1 = _make_req("r1", prefix)
    s._retain_live_session_kv("r1", r1, prefix, cache_to_store, done_fut, finishing_count=1)
    assert s._live_session_kv is not None

    r2 = _make_req("r2", prefix + [9991, 9992, 9993])
    assert s._live_session_matches(r2) is True
    assert s._should_defer_for_ssd_prefetch(r2) is False

    ok = s._try_restore_from_live_session(r2, minimum_prefix=0)
    assert ok is True
    assert s._live_session_kv is None
    assert r2.cached_tokens == 4200
    assert r2.remaining_tokens == [9991, 9992, 9993]
    assert len(r2.prompt_cache) == 2
    tq_restored, arr_restored = r2.prompt_cache
    assert tq_restored.offset == 4200
    assert int(tq_restored.packed.shape[2]) == 4200
    assert int(tq_restored.index_keys.shape[1]) == 4200
    assert arr_restored.size() == 4200
    assert mx.array_equal(tq_restored.packed, cache_to_store[0]["state"][0][:, :, :4200, :]).item()
    assert mx.array_equal(arr_restored.cache[1], cache_to_store[1]["state"][1]).item()


def test_live_session_evicts_on_mismatch_pressure_and_shutdown():
    s = _make_stub_scheduler()
    prefix = list(range(4100))
    cache_to_store = _make_qwen4_cache_to_store(n_stored=4100, n_total=4110)
    done_fut = concurrent.futures.Future()
    done_fut.set_result(None)
    r1 = _make_req("r1", prefix)

    # Mismatch evicts immediately
    s._retain_live_session_kv("r1", r1, prefix, cache_to_store, done_fut, finishing_count=1)
    r_diff = _make_req("r_diff", [777] + prefix[1:] + [1])
    assert s._try_restore_from_live_session(r_diff, 0) is False
    assert s._live_session_kv is None

    # Exact-length prompt (0 suffix) does not match (avoids stateful N->N-1 trim)
    s._retain_live_session_kv("r1", r1, prefix, cache_to_store, done_fut, finishing_count=1)
    r_exact = _make_req("r_exact", prefix)
    assert s._live_session_matches(r_exact) is False

    # Soft pressure clears immediately and requests idle reclaim
    s._admission_paused = True
    assert s._live_session_kv is None
    assert s._pending_reclaim_request is True
    s._admission_paused = False
    s._pending_reclaim_request = False

    # Hard pressure clears immediately
    s._retain_live_session_kv("r1", r1, prefix, cache_to_store, done_fut, finishing_count=1)
    s.request_pressure_reclaim()
    assert s._live_session_kv is None
    s._pending_pressure_clear = False

    # Idle expiry callback clears and requests idle reclaim
    s._retain_live_session_kv("r1", r1, prefix, cache_to_store, done_fut, finishing_count=1)
    s._expire_live_session_kv()
    assert s._live_session_kv is None
    assert s._pending_reclaim_request is True


def test_live_session_preserves_qsa_spare_capacity_and_pooled_indexer():
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import QSATurboQuantKVCache

    s = _make_stub_scheduler()
    s._stream = mx.default_stream(mx.default_device())
    prefix = list(range(4200))

    tq = QSATurboQuantKVCache(4.0, 42)
    k = mx.random.normal((1, 2, 4250, 256)).astype(mx.float16)
    v = mx.random.normal((1, 2, 4250, 256)).astype(mx.float16)
    tq.update_and_fetch(k, v)
    ik = mx.random.normal((1, 4250, 128)).astype(mx.float16)
    pos = mx.arange(4250, dtype=mx.int32)[None, :]
    tq.update_indexer(ik, pos)
    # Simulate populated pooled indexer keys (compress_ratio=4 -> 1062 blocks)
    pooled = mx.random.normal((1, 2048, 128)).astype(mx.float16)
    tq._pooled_index_keys = pooled
    tq._pooled_index_offset = 4250 // 4
    tq._pooled_index_ratio = 4
    tq._pooled_index_tag = "tag1"
    mx.eval(tq.packed, tq._index_keys, tq._index_position_ids, pooled)

    extracted, _ = s._extract_cache_states([tq])
    assert "_live_backing" in extracted[0]

    done_fut = concurrent.futures.Future()
    done_fut.set_result(None)
    r1 = _make_req("r1", prefix)
    s._retain_live_session_kv("r1", r1, prefix, extracted, done_fut, finishing_count=1)

    r2 = _make_req("r2", prefix + [1, 2, 3, 4])
    assert s._try_restore_from_live_session(r2, minimum_prefix=0) is True
    restored = r2.prompt_cache[0]
    assert restored.offset == 4200
    assert int(restored.packed.shape[2]) >= 8192
    assert restored.prefill_capacity_bytes(4204) == 0
    assert restored._index_offset == 4200
    assert restored._index_capacity_managed is True
    assert int(restored._index_keys.shape[1]) >= 8192
    assert restored._pooled_index_offset == 4200 // 4
    assert restored._pooled_index_ratio == 4
    assert restored._pooled_index_keys is pooled
