"""Parent-aware adaptive token chunks for MemSeeker's persistent index."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from .turns import turn_position


@dataclass(frozen=True)
class AdaptiveChunkConfig:
    """Soft-size chunk policy.

    ``target_tokens`` guides balanced chunk sizes. ``max_tokens`` is the only
    hard per-chunk ceiling; complete parent records below it remain intact.
    """

    target_tokens: int = 512
    min_tokens: int = 256
    max_tokens: int = 768
    overlap_tokens: int = 64

    def validate(self) -> None:
        if not (
            0 <= self.overlap_tokens
            < self.min_tokens
            <= self.target_tokens
            <= self.max_tokens
        ):
            raise ValueError(
                "chunk sizes must satisfy "
                "0 <= overlap < min <= target <= max"
            )


MEMSEEKER_CHUNK_CONFIG = AdaptiveChunkConfig(
    target_tokens=1024,
    min_tokens=768,
    max_tokens=1432,
    overlap_tokens=0,
)


def benchmark_chunks(target: int = 1024) -> AdaptiveChunkConfig:
    """Use proportional adaptive bounds and no overlap for both index variants."""
    if target == 1024:
        return MEMSEEKER_CHUNK_CONFIG
    if target == 512:
        return AdaptiveChunkConfig(512, 384, 716, 0)
    raise ValueError(f"unsupported chunk target: {target}")


TURN_CHUNK_CONFIG = benchmark_chunks(512)


@dataclass(frozen=True)
class MixedChunkConfig(AdaptiveChunkConfig):
    """Keep mixed document/turn indexes distinct from older single-policy caches."""

    turns: AdaptiveChunkConfig = field(default=TURN_CHUNK_CONFIG, init=False)


def corpus_chunk_config(
    docs: list[dict[str, Any]], default: AdaptiveChunkConfig,
) -> AdaptiveChunkConfig:
    """Resolve the cache policy for normalized turns, plain records or a mix."""
    if not docs or default == TURN_CHUNK_CONFIG or isinstance(default, MixedChunkConfig):
        return default
    first_is_turn = turn_position(docs[0].get("id")) is not None
    if any((turn_position(doc.get("id")) is not None) != first_is_turn for doc in docs):
        return MixedChunkConfig(
            default.target_tokens, default.min_tokens, default.max_tokens, default.overlap_tokens
        )
    return TURN_CHUNK_CONFIG if first_is_turn else default


class _TokenCodec:
    """Encode/decode text with a supplied tokenizer or the runtime fallback.

    MemSeeker estimates tokens as ``ceil(chars / 3)`` when no
    tokenizer is configured. Representing each three-character slice as one
    token keeps chunking and context accounting internally consistent.
    """

    def __init__(self, tokenizer: Any = None):
        self.tokenizer = tokenizer

    def encode(self, text: str) -> list[Any]:
        if self.tokenizer is not None:
            try:
                if hasattr(self.tokenizer, "encode"):
                    try:
                        encoded = self.tokenizer.encode(
                            text,
                            add_special_tokens=False,
                        )
                    except TypeError:
                        encoded = self.tokenizer.encode(text)
                    return list(encoded)
                encoded = self.tokenizer(
                    text,
                    add_special_tokens=False,
                )
                return list(encoded["input_ids"])
            except Exception:
                pass
        return [text[index : index + 3] for index in range(0, len(text), 3)]

    def decode(self, tokens: list[Any]) -> str:
        if self.tokenizer is not None and tokens:
            try:
                if hasattr(self.tokenizer, "decode"):
                    try:
                        decoded = self.tokenizer.decode(
                            tokens,
                            skip_special_tokens=True,
                        )
                    except TypeError:
                        decoded = self.tokenizer.decode(tokens)
                    return str(decoded)
            except Exception:
                pass
        return "".join(str(token) for token in tokens)


@lru_cache(maxsize=1)
def default_tokenizer() -> Any:
    """Load the local CL100K tokenizer proxy, falling back without network."""

    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _balanced_chunk_count(
    total_tokens: int,
    config: AdaptiveChunkConfig,
) -> int:
    if total_tokens <= config.max_tokens:
        return 1

    overlap = config.overlap_tokens
    minimum_count = math.ceil(
        (total_tokens - overlap) / (config.max_tokens - overlap)
    )
    maximum_count = max(
        minimum_count,
        math.floor(
            (total_tokens - overlap) / (config.min_tokens - overlap)
        ),
    )
    def chunk_size(count: int) -> float:
        return (
            total_tokens + (count - 1) * overlap
        ) / count

    return min(
        range(minimum_count, maximum_count + 1),
        key=lambda count: (
            abs(chunk_size(count) - config.target_tokens),
            count,
        ),
    )


def _balanced_windows(
    total_tokens: int,
    config: AdaptiveChunkConfig,
) -> list[tuple[int, int]]:
    count = _balanced_chunk_count(total_tokens, config)
    if count == 1:
        return [(0, total_tokens)]

    covered_tokens = (
        total_tokens + (count - 1) * config.overlap_tokens
    )
    base, extra = divmod(covered_tokens, count)
    sizes = [
        base + (1 if index < extra else 0)
        for index in range(count)
    ]
    # ``min_tokens`` is a soft anti-tail target.  A parent only slightly above
    # ``max_tokens`` can make it mathematically impossible for every child to
    # reach the minimum once overlap is included (for example 1457 tokens with
    # min=768, max=1432, overlap=64).  Balanced sub-minimum children are valid in
    # that narrow band; the maximum remains the sole hard size constraint.
    if min(sizes) <= 0 or max(sizes) > config.max_tokens:
        raise AssertionError(
            f"invalid adaptive chunk sizes: {sizes}"
        )

    windows: list[tuple[int, int]] = []
    start = 0
    for size in sizes:
        end = start + size
        windows.append((start, end))
        start = end - config.overlap_tokens
    if windows[-1][1] != total_tokens:
        raise AssertionError(
            f"chunk windows end at {windows[-1][1]}, expected {total_tokens}"
        )
    return windows


def _turn_windows(tokens: list[Any], tokenizer: Any) -> list[tuple[int, int]]:
    """Keep a UTF-8 character intact when its bytes span multiple tokens."""
    windows = _balanced_windows(len(tokens), TURN_CHUNK_CONFIG)
    token_bytes = getattr(tokenizer, "decode_single_token_bytes", None)
    if len(windows) == 1 or token_bytes is None or isinstance(tokens[0], str):
        return windows
    # A continuation byte (10xxxxxx) cannot begin a standalone chunk. Move
    # the entire character to the right chunk, retaining the original token IDs.
    for i in range(1, len(windows)):
        start, end = windows[i]
        while start > 0 and (token_bytes(tokens[start])[0] & 0xC0) == 0x80:
            start -= 1
        windows[i - 1] = (windows[i - 1][0], start)
        windows[i] = (start, end)
    return windows


def _compact_source_id(raw: Any, *, max_chars: int = 120) -> str:
    source = " ".join(str(raw or "").split())
    if len(source) <= max_chars:
        return source
    return source[: max(1, max_chars - 3)] + "..."


def chunk_documents(
    parent_docs: list[dict[str, Any]],
    *,
    config: AdaptiveChunkConfig | None = None,
    tokenizer: Any = None,
) -> list[dict[str, Any]]:
    """Create immutable child chunks without changing the parent corpus."""

    policy = config or AdaptiveChunkConfig()
    policy.validate()
    codec = _TokenCodec(tokenizer)
    chunks: list[dict[str, Any]] = []

    for parent_index, parent in enumerate(parent_docs, start=1):
        parent_ref = f"R{parent_index}"
        parent_id = _compact_source_id(parent.get("id"))
        body = str(parent.get("contents") or "")
        tokens = codec.encode(body)
        windows = (
            _turn_windows(tokens, tokenizer)
            if turn_position(parent_id)
            else _balanced_windows(len(tokens), policy)
        )
        total_chunks = len(windows)

        for chunk_index, (start, end) in enumerate(windows, start=1):
            ref = f"{parent_ref}.{chunk_index}"
            chunk_body = codec.decode(tokens[start:end])
            chunks.append(
                {
                    "id": ref,
                    "ref": ref,
                    "parent_ref": parent_ref,
                    "parent_id": parent_id or None,
                    "chunk_index": chunk_index,
                    "num_chunks": total_chunks,
                    "token_start": start,
                    "token_end": end,
                    "body_tokens": end - start,
                    # Stable refs remain in the catalog fields but are excluded
                    # from BM25's indexed text. Search returns the fields and
                    # text separately, while Bash can resolve refs through the
                    # read-only catalog.
                    "contents": chunk_body,
                }
            )
    return chunks


def truncate_text_tokens(
    text: str,
    *,
    max_tokens: int,
    tokenizer: Any = None,
) -> tuple[str, bool, int]:
    """Hard-prefix truncate text using the same token codec as chunking."""

    codec = _TokenCodec(tokenizer)
    tokens = codec.encode(text)
    total = len(tokens)
    limit = max(1, int(max_tokens))
    if total <= limit:
        return text, False, total
    return codec.decode(tokens[:limit]), True, total


def token_count(text: str, tokenizer: Any = None) -> int:
    """Count with the chunk codec so all retrieval token limits share one unit."""

    if not text:
        return 0
    return len(_TokenCodec(tokenizer).encode(text))


__all__ = [
    "AdaptiveChunkConfig",
    "MEMSEEKER_CHUNK_CONFIG",
    "TURN_CHUNK_CONFIG",
    "MixedChunkConfig",
    "corpus_chunk_config",
    "benchmark_chunks",
    "chunk_documents",
    "default_tokenizer",
    "token_count",
    "truncate_text_tokens",
]
