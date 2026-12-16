# SPDX-License-Identifier: Apache-2.0
from collections import OrderedDict
import sys
import threading

from mlx_vlm.tools.parsers import qwen3_coder

from ...exceptions import InvalidRequestError
from ..ernie5_5.processing import TokenizedPrompt

_MAX_CACHED_SEGMENTS = 4096
_MAX_CACHED_TOKENS = 4_000_000


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    render = tokenizer.apply_chat_template

    # Wrap tokenizer._encode_chat_segments with a thread-safe LRU segment cache.
    # Each EncodeSegment(text, allow_special) is encoded independently by
    # Qwen4Tokenizer._encode_chat_segments, so caching per-segment IDs is bit-exact.
    seg_cache: OrderedDict[tuple[str, bool], tuple[int, ...]] = OrderedDict()
    seg_tokens = 0
    seg_lock = threading.Lock()
    orig_encode_segments = getattr(tokenizer, "_encode_chat_segments", None)

    if callable(orig_encode_segments):
        def _cached_encode_segments(segments):
            nonlocal seg_tokens
            token_ids: list[int] = []
            for segment in segments:
                text = segment.text
                if not text:
                    continue
                key = (text, bool(segment.allow_special))
                with seg_lock:
                    cached = seg_cache.get(key)
                    if cached is not None:
                        seg_cache.move_to_end(key)
                if cached is None:
                    ids = tuple(
                        tokenizer.tokenize_segment(
                            text, allow_special=segment.allow_special
                        )
                    )
                    if len(ids) <= _MAX_CACHED_TOKENS:
                        with seg_lock:
                            old = seg_cache.pop(key, None)
                            if old is not None:
                                seg_tokens -= len(old)
                            seg_cache[key] = ids
                            seg_tokens += len(ids)
                            while (
                                len(seg_cache) > _MAX_CACHED_SEGMENTS
                                or seg_tokens > _MAX_CACHED_TOKENS
                            ) and seg_cache:
                                _, evicted = seg_cache.popitem(last=False)
                                seg_tokens -= len(evicted)
                    cached = ids
                token_ids.extend(cached)
            return token_ids

        tokenizer._encode_chat_segments = _cached_encode_segments

    # Locate Qwen4ChatEncoder from tokenizer module so we run ONE encode pass
    # to produce both rendered text and token_ids (instead of calling render twice).
    tok_mod = sys.modules.get(type(tokenizer).__module__)
    encoder_cls = getattr(tok_mod, "Qwen4ChatEncoder", None) if tok_mod else None

    def apply_chat_template(
        messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        if continue_final_message:
            raise InvalidRequestError(
                "This model cannot continue a partial assistant message.",
                field="messages",
            )
        if (
            encoder_cls is not None
            and not tokenizer._is_batched_conversation(messages)
            and not kwargs.get("padding")
            and not kwargs.get("truncation")
            and kwargs.get("return_tensors") is None
            and not kwargs.get("return_dict")
        ):
            segments = encoder_cls(tokenizer).encode(
                list(messages),
                tools=kwargs.get("tools"),
                add_generation_prompt=kwargs.get("add_generation_prompt", True),
                enable_thinking=kwargs.get("enable_thinking"),
                reasoning_effort=kwargs.get("reasoning_effort"),
                preserve_thinking=kwargs.get("preserve_thinking", True),
            )
            token_ids = tokenizer._encode_chat_segments(segments)
            if tokenize:
                return token_ids
            rendered = "".join(s.text for s in segments)
            return TokenizedPrompt(rendered, token_ids)

        token_ids = render(messages, tokenize=True, return_dict=False, **kwargs)
        if tokenize:
            return token_ids
        return TokenizedPrompt(render(messages, tokenize=False, **kwargs), token_ids)

    processor.apply_chat_template = apply_chat_template
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = qwen3_coder.tool_call_start
    tokenizer.tool_call_end = qwen3_coder.tool_call_end
    tokenizer.tool_parser = qwen3_coder.parse_tool_call
