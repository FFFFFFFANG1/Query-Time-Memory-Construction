"""LightMem's native extraction and offline-update pipeline on the shared bench API.

Uses upstream default flat extraction with LLMLingua-2 compression and topic
segmentation. LoCoMo and LongMemEval inputs follow their upstream per-turn
organization. All memory embeddings use the shared GPU BGE-M3 service.
Population is serial within an episode and cached with its original metered cost.
"""
from __future__ import annotations
import shutil
import json
import re
import time
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any
from concurrent.futures import ThreadPoolExecutor
from types import FunctionType, MethodType, SimpleNamespace
from . import population_cache
from .http import create_app, serve
from .runtime import (
    EmbeddingEndpoint,
    MeteredEmbeddings,
    meter_chat_completions,
    resolve_config,
)
from .service import (
    ConcurrencyGate,
    EpisodeRegistry,
    base_parser,
    memory_documents,
    safe_name,
)


_LLMLINGUA_LOAD_LOCK = Lock()


class LockedLlmLinguaCompressor:
    """Per-episode compression settings over one shared read-only model."""

    def __init__(self, inner_compressor, config, lock):
        self._compressor = inner_compressor
        self.config = config
        self._lock = lock

    def compress(self, messages, tokenizer):
        from lightmem.factory.pre_compressor.llmlingua_2 import LlmLingua2Compressor

        with self._lock:
            return LlmLingua2Compressor.compress(self, messages, tokenizer)

    @property
    def inner_compressor(self):
        return self._compressor


def source_timestamp(value):
    if not value:
        return "1970-01-01"
    for pattern in ["%I:%M %p on %d %B, %Y", "%Y/%m/%d (%a) %H:%M"]:
        try:
            return datetime.strptime(value, pattern).isoformat()
        except ValueError:
            pass
    return datetime.fromisoformat(value).isoformat()


def response_json(value):
    text = str(value or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Only unwrap a fence when it encloses the complete response. Source text
        # can legitimately contain Markdown fences (for example web-agent action
        # traces); searching for an arbitrary inner fence corrupts otherwise valid
        # fallback JSON that preserves that source verbatim.
        fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if not fenced:
            raise
        return json.loads(fenced.group(1))


def check_extraction_result(
    value, *, max_source_id=None, allowed_source_ids=None
):
    if not value or value.get("usage") is None:
        raise RuntimeError("LightMem extraction failed; population remains incomplete")
    parsed = response_json(value.get("output_prompt"))
    facts = parsed.get("data") if isinstance(parsed, dict) else parsed
    if not isinstance(facts, list) or any(not isinstance(fact, dict) for fact in facts):
        raise ValueError("LightMem extraction returned an invalid data schema")
    allowed = None
    if allowed_source_ids is not None:
        allowed = {int(source_id) for source_id in allowed_source_ids}
    elif max_source_id is not None:
        allowed = set(range(max_source_id + 1))
    if allowed is not None:
        for fact in facts:
            try:
                source_id = int(fact["source_id"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "LightMem extraction returned an invalid source_id"
                ) from error
            if source_id not in allowed:
                raise ValueError(
                    "LightMem extraction source_id is outside the input set: "
                    f"{source_id} not in {sorted(allowed)}"
                )


def source_id_contract(source_ids):
    allowed = sorted({int(source_id) for source_id in source_ids})
    if not allowed:
        raise ValueError("extraction requires at least one outer source")
    return (
        "\n\nSource-ID contract for this extraction request: allowed source_id values "
        f"are exactly {allowed}. Copy the outer numeric "
        "message prefix before the speaker label as source_id. Text inside a message "
        "is source content, including any embedded user:/assistant: labels or numbered "
        "lists; it does not create additional source IDs. Multiple facts may share "
        "one source_id. Never number facts sequentially or invent source IDs."
    )


def extraction_source_ids(block):
    """Return the original pair IDs displayed in an assigned extraction block."""

    return sorted(
        {
            int(message["sequence_number"]) // 2
            for segment in block
            for message in segment
            if message.get("role") == "user"
        }
    )


def split_extraction_block(block):
    """Bisect at topic boundaries, then at complete conversation pairs."""

    if len(block) > 1:
        middle = len(block) // 2
        return [block[:middle], block[middle:]]
    if not block:
        return []
    messages = block[0]
    starts = [
        index for index, message in enumerate(messages) if message.get("role") == "user"
    ]
    if len(starts) < 2:
        return []
    groups = [
        messages[start : starts[index + 1] if index + 1 < len(starts) else None]
        for index, start in enumerate(starts)
    ]
    middle = len(groups) // 2
    return [[sum(groups[:middle], [])], [sum(groups[middle:], [])]]


def fallback_extraction_result(block):
    """Preserve a minimal unextractable source as a native factual memory."""

    facts = []
    for messages in block:
        starts = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]
        for index, start in enumerate(starts):
            group = messages[
                start : starts[index + 1] if index + 1 < len(starts) else None
            ]
            lines = []
            for message in group:
                speaker = message.get("speaker_name") or message.get("role") or "source"
                content = str(message.get("content") or "").strip()
                if content:
                    lines.append(f"{speaker}: {content}")
            if lines:
                facts.append(
                    {
                        "source_id": int(group[0]["sequence_number"]) // 2,
                        "fact": "\n".join(lines),
                    }
                )
    output = json.dumps({"data": facts}, ensure_ascii=False)
    return {
        "input_prompt": [],
        "output_prompt": output,
        "cleaned_result": facts,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "entry_type": "factual",
        "bench_fallback": True,
    }


def restore_memory_metadata(memories, request_metadata):
    """Reattach source refs without changing the shared /add memory schema."""

    metadata_by_id = (request_metadata or {}).get("memory_metadata") or {}
    restored = []
    for memory in memories:
        value = dict(memory)
        metadata = metadata_by_id.get(str(memory.get("id") or ""))
        if isinstance(metadata, dict) and metadata:
            value["metadata"] = metadata
        restored.append(value)
    return restored


def _referenced_messages(memory):
    """Recover ordered dialogue messages from frozen source spans."""

    metadata = memory.get("metadata") or {}
    refs = metadata.get("source_refs") or []
    if not metadata.get("dialogue") or not refs:
        return None
    text = str(memory.get("text") or "")
    raw_messages = []
    for ref in sorted(refs, key=lambda item: int(item.get("message_index", 0))):
        try:
            start, end = int(ref["char_start"]), int(ref["char_end"])
        except (KeyError, TypeError, ValueError):
            return None
        if start < 0 or end <= start or end > len(text):
            return None
        block = text[start:end].strip()
        speaker, separator, content = block.partition(":")
        speaker = speaker.strip()
        if not separator or not speaker or "\n" in speaker or len(speaker) > 80:
            return None
        label = speaker.casefold()
        if label in {"user", "human"}:
            role = "user"
        elif label in {"assistant", "ai", "bot"}:
            role = "assistant"
        else:
            role = "speaker"
        raw_messages.append(
            {
                "role": role,
                "speaker_name": speaker,
                "speaker_id": str(ref.get("source_id") or speaker),
                "content": content.lstrip(),
                "time_stamp": source_timestamp(memory.get("created_at")),
            }
        )
    return raw_messages or None


def source_benchmark(episode_id):
    """Recover the frozen source corpus from a controlled-revisit episode ID."""

    value = str(episode_id or "").casefold()
    for source in ("locomo", "lme", "ama", "hotpot"):
        if re.search(rf"(?:^|[-_:]){source}(?:[-_:]|$)", value):
            return source
    return "document"


def lightmem_ingest_units(memories, *, source, max_chars):
    """Match upstream LoCoMo/LME turn organization; chunk document corpora."""

    units = []
    locomo_speakers = []
    if source == "locomo":
        for memory in memories:
            for message in _referenced_messages(memory) or []:
                speaker = message["speaker_name"]
                if speaker not in locomo_speakers:
                    locomo_speakers.append(speaker)
    for memory in memories:
        messages = _referenced_messages(memory)
        if source == "locomo" and messages:
            for message in messages:
                speaker = message["speaker_name"]
                speaker_index = locomo_speakers.index(speaker)
                speaker_id = "speaker_a" if speaker_index == 0 else "speaker_b"
                base = {
                    "speaker_name": speaker,
                    "speaker_id": speaker_id,
                    "time_stamp": message["time_stamp"],
                }
                units.append(
                    [
                        {**base, "role": "user", "content": message["content"]},
                        {**base, "role": "assistant", "content": ""},
                    ]
                )
            continue
        if source == "lme" and messages:
            while messages and messages[0]["role"] != "user":
                messages.pop(0)
            for start in range(0, len(messages) - 1, 2):
                pair = messages[start : start + 2]
                if [message["role"] for message in pair] == ["user", "assistant"]:
                    units.append(pair)
            continue
        if messages is None or source not in {"locomo", "lme"}:
            for document in memory_documents([memory], max_chars=max_chars):
                base = {
                    "time_stamp": source_timestamp(document.get("created_at")),
                }
                units.append(
                    [
                        {
                            **base,
                            "role": "user",
                            "content": document["content"],
                        },
                        {**base, "role": "assistant", "content": ""},
                    ]
                )
    return units


def propagate_worker_failures(method):
    """Upstream discards executor.map's iterator, hiding worker exceptions."""

    class CheckedExecutor(ThreadPoolExecutor):
        def map(self, *args, **kwargs):
            return iter(list(super().map(*args, **kwargs)))

    function = method.__func__
    namespace = dict(function.__globals__)
    namespace["concurrent"] = SimpleNamespace(
        futures=SimpleNamespace(ThreadPoolExecutor=CheckedExecutor)
    )
    checked = FunctionType(
        function.__code__,
        namespace,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    checked.__kwdefaults__ = function.__kwdefaults__
    return MethodType(checked, method.__self__)


class LightMemBackend:
    name = "lightmem"

    def __init__(
        self,
        config,
        *,
        chunk_chars=6000,
        llmlingua_model=Path(
            "models/llmlingua-2-bert-base-multilingual-cased-meetingbank"
        ),
        llmlingua_device="cuda:0",
    ):
        self._config = config
        self._chunk_chars = chunk_chars
        self._llmlingua_model = Path(llmlingua_model).resolve()
        self._llmlingua_device = llmlingua_device
        self._llmlingua_inner = None
        self._llmlingua_inference_lock = Lock()
        self._embeddings = EmbeddingEndpoint(config)
        self._gate = ConcurrencyGate(config.llm_concurrency)
        self.registry = EpisodeRegistry(
            self._build, maxsize=config.episode_cache, closer=self._close
        )

    def _root(self, episode_id):
        return self._config.storage / safe_name(episode_id)

    def _build(self, episode_id, meter):
        from lightmem.memory.lightmem import LightMemory

        root = self._root(episode_id)
        cfg = self._config
        source = source_benchmark(episode_id)
        compression_rate = 0.6 if source == "locomo" else 0.8
        memory_config = {
                "pre_compress": True,
                "pre_compressor": {
                    "model_name": "llmlingua-2",
                    "configs": {
                        "llmlingua_config": {
                            "model_name": str(self._llmlingua_model),
                            "device_map": self._llmlingua_device,
                            "use_llmlingua2": True,
                        },
                        "llmlingua2_config": {
                            "max_batch_size": 50,
                            "max_force_token": 100,
                        },
                        "compress_config": {
                            "instruction": "",
                            "rate": compression_rate,
                            "target_token": -1,
                        },
                    },
                },
                "topic_segment": True,
                "precomp_topic_shared": True,
                "topic_segmenter": {"model_name": "llmlingua-2"},
                "messages_use": "hybrid",
                "metadata_generate": True,
                "text_summary": True,
                "extraction_mode": "flat",
                "memory_manager": {
                    "model_name": "openai",
                    "configs": {
                        "model": cfg.llm_model,
                        "api_key": cfg.llm_api_key,
                        "openai_base_url": cfg.llm_base_url,
                        "max_tokens": cfg.max_output_tokens,
                        "temperature": 0.0,
                    },
                },
                "index_strategy": "embedding",
                "retrieve_strategy": "embedding",
                "text_embedder": {
                    "model_name": "openai",
                    "configs": {
                        "model": cfg.embedding_model,
                        "api_key": cfg.embedding_api_key,
                        "openai_base_url": cfg.embedding_base_urls[0],
                        "embedding_dims": cfg.embedding_dims,
                    },
                },
                "embedding_retriever": {
                    "model_name": "qdrant",
                    "configs": {
                        "collection_name": "revisit",
                        "embedding_model_dims": cfg.embedding_dims,
                        "path": str(root / "qdrant"),
                        "on_disk": True,
                    },
                },
                "history_db_path": str(root / "history.db"),
                "update": "offline",
            }
        # transformers/accelerate model loading is not thread-safe. The model is
        # also immutable at inference, so load it once and give every episode a
        # wrapper carrying only that episode's compression-rate config.
        with _LLMLINGUA_LOAD_LOCK:
            if self._llmlingua_inner is None:
                memory = LightMemory.from_config(memory_config)
                self._llmlingua_inner = memory.compressor.inner_compressor
                memory.compressor = LockedLlmLinguaCompressor(
                    self._llmlingua_inner,
                    memory.compressor.config,
                    self._llmlingua_inference_lock,
                )
            else:
                from lightmem.factory.pre_compressor.factory import PreCompressorFactory

                original_factory = PreCompressorFactory.__dict__["from_config"]

                def shared_factory(_factory_class, compressor_config):
                    return LockedLlmLinguaCompressor(
                        self._llmlingua_inner,
                        compressor_config.configs,
                        self._llmlingua_inference_lock,
                    )

                PreCompressorFactory.from_config = classmethod(shared_factory)
                try:
                    memory = LightMemory.from_config(memory_config)
                finally:
                    PreCompressorFactory.from_config = original_factory
        original_attention = memory.segmenter.sentence_level_attention

        def locked_attention(*args, **kwargs):
            with self._llmlingua_inference_lock:
                return original_attention(*args, **kwargs)

        memory.segmenter.sentence_level_attention = locked_attention
        embeddings = MeteredEmbeddings(self._embeddings, meter)

        class Embedder:
            def embed(self, text):
                return (
                    embeddings.embed_texts(text)
                    if isinstance(text, list)
                    else embeddings.embed_text(text)
                )

        memory.text_embedder = Embedder()
        memory._bench_extraction_splits = 0
        memory._bench_extraction_fallbacks = 0
        memory._bench_update_fallbacks = 0
        meter_chat_completions(memory.manager.client, meter=meter, gate=self._gate, routing_context={"system": "lightmem", "episode_id": episode_id})
        original = memory.manager.meta_text_extract

        def extract_serial(*, extract_list, topic_id_mapping=None, **kwargs):
            results = []

            def extract_block(block, topic_mapping):
                source_ids = extraction_source_ids(block)

                def validate(outputs):
                    if not outputs:
                        raise RuntimeError(
                            "LightMem extraction failed; population remains incomplete"
                        )
                    for value in outputs:
                        check_extraction_result(
                            value, allowed_source_ids=source_ids
                        )

                from lightmem.memory.prompts import EXTRACTION_PROMPTS, METADATA_GENERATE_PROMPT
                request_kwargs = dict(kwargs)
                prompts = dict(kwargs.get("custom_prompts") or {})
                base_prompt = prompts.get("factual") or EXTRACTION_PROMPTS.get(
                    kwargs.get("extraction_mode", "flat"), {}
                ).get("factual", METADATA_GENERATE_PROMPT)
                prompts["factual"] = base_prompt + source_id_contract(source_ids)
                request_kwargs["custom_prompts"] = prompts
                try:
                    return population_cache.validated_response(
                        lambda: original(
                            extract_list=[block],
                            topic_id_mapping=[topic_mapping]
                            if topic_mapping is not None
                            else None,
                            **request_kwargs,
                        ),
                        validate,
                    )
                except (ValueError, TypeError) as error:
                    children = split_extraction_block(block)
                    if children:
                        memory._bench_extraction_splits += 1
                        print(
                            "[lightmem-extraction] splitting malformed block with "
                            f"source_ids={source_ids}: {error}",
                            flush=True,
                        )
                        output = []
                        topic_mappings = [topic_mapping] * len(children)
                        if topic_mapping is not None and len(block) > 1:
                            boundary = len(children[0])
                            topic_mappings = [
                                topic_mapping[:boundary],
                                topic_mapping[boundary:],
                            ]
                        for child, child_mapping in zip(children, topic_mappings):
                            output.extend(extract_block(child, child_mapping))
                        return output
                    fallback = fallback_extraction_result(block)
                    validate([fallback])
                    memory._bench_extraction_fallbacks += 1
                    print(
                        "[lightmem-extraction] deterministic fallback for "
                        f"source_ids={source_ids}: {error}",
                        flush=True,
                    )
                    return [fallback]

            for i, block in enumerate(extract_list):
                topic_mapping = topic_id_mapping[i] if topic_id_mapping else None
                results.extend(extract_block(block, topic_mapping))
            return results

        memory.manager.meta_text_extract = extract_serial

        def checked_update(system_prompt, target_entry, candidate_sources):
            # Same upstream prompt/call; reject malformed JSON instead of silently
            # converting a failed update into a successful "ignore" decision.
            user_prompt = f"Target memory:{target_entry['payload']['memory']}\nCandidate memories:\n"
            user_prompt += "\n".join(
                f"- {c['payload']['memory']}" for c in candidate_sources
            )

            def generate():
                return memory.manager.generate_response(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                )

            def validate(value):
                result = response_json(value[0])
                if not isinstance(result, dict) or result.get("action") not in {
                    "ignore",
                    "update",
                    "delete",
                }:
                    raise ValueError(
                        "LightMem offline update returned an invalid action schema"
                    )
                if result["action"] == "update" and not isinstance(
                    result.get("new_memory"), str
                ):
                    raise ValueError("LightMem update omitted new_memory")

            try:
                response, usage = population_cache.validated_response(generate, validate)
            except (ValueError, TypeError) as error:
                memory._bench_update_fallbacks += 1
                print(
                    "[lightmem-update] deterministic ignore after malformed output: "
                    f"{error}",
                    flush=True,
                )
                return {
                    "action": "ignore",
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                    "bench_fallback": True,
                }
            result = response_json(response)
            result["usage"] = usage
            return result

        memory.manager._call_update_llm = checked_update
        for name in [
            "construct_update_queue_all_entries",
            "offline_update_all_entries",
        ]:
            setattr(memory, name, propagate_worker_failures(getattr(memory, name)))
        return memory

    @staticmethod
    def _close(memory):
        memory.embedding_retriever.client.close()
        memory.manager.client.close()

    def ingest(self, *, slot, memories, metadata):
        memories = restore_memory_metadata(memories, metadata)
        root = self._root(slot.episode_id)
        source = source_benchmark(slot.episode_id)
        compression_rate = 0.6 if source == "locomo" else 0.8
        digest = population_cache.fingerprint(
            memories,
            self._config,
            {
                "adapter": "lightmem-flat-offline-v5-shared-llmlingua-native-input-top20",
                "chunk_chars": self._chunk_chars,
                "source_benchmark": source,
                "llmlingua_model": str(self._llmlingua_model),
                "llmlingua_device": self._llmlingua_device,
                "compression_rate": compression_rate,
            },
        )
        self.registry.drop(slot)
        cached = population_cache.load(root, digest, slot.meter)
        if cached is not None and (root / "qdrant").exists():
            self.registry.store(slot)
            return cached
        slot.meter.reset()
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        memory = self.registry.store(slot)
        units = lightmem_ingest_units(
            memories, source=source, max_chars=self._chunk_chars
        )
        slot.progress.expect(len(units), unit="turn")
        started = time.perf_counter()
        for index, unit in enumerate(units):
            is_last = index == len(units) - 1
            memory.add_memory(
                unit, force_segment=is_last, force_extract=is_last
            )
            slot.progress.advance()
        memory.construct_update_queue_all_entries(max_workers=1)
        memory.offline_update_all_entries(max_workers=1)
        return population_cache.save(
            root,
            digest,
            slot.meter,
            {
                "n_source_memories": len(memories),
                "n_ingest_units": len(units),
                "n_ingest_messages": sum(len(unit) for unit in units),
                "source_benchmark": source,
                "messages_use": "hybrid",
                "pre_compress": True,
                "topic_segment": True,
                "compression_rate": compression_rate,
                "extraction_split_count": memory._bench_extraction_splits,
                "extraction_fallback_count": memory._bench_extraction_fallbacks,
                "update_fallback_count": memory._bench_update_fallbacks,
            },
            time.perf_counter() - started,
        )

    def retrieve(self, *, slot, query, top_k):
        return [
            {"text": text}
            for text in self.registry.store(slot).retrieve(query, limit=top_k)
        ]

    def close(self):
        self.registry.close()


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--chunk-chars", type=int, default=6000)
    parser.add_argument(
        "--llmlingua-model",
        type=Path,
        default=Path("models/llmlingua-2-bert-base-multilingual-cased-meetingbank"),
    )
    parser.add_argument("--llmlingua-device", default="cuda:0")
    args = parser.parse_args()
    config = resolve_config(
        args, default_storage=Path("experiment/revisit/population/lightmem")
    )
    backend = LightMemBackend(
        config,
        chunk_chars=args.chunk_chars,
        llmlingua_model=args.llmlingua_model,
        llmlingua_device=args.llmlingua_device,
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
