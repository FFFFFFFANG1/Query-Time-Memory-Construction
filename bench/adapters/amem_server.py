"""A-MEM note analysis/evolution with isolated persistent stores and GPU BGE-M3."""
from __future__ import annotations
import json
import os
import uuid
import threading
import time
from datetime import datetime
from pathlib import Path
from . import population_cache
from .lightmem_server import source_timestamp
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

_CONTEXT = threading.local()


def install_factories():
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import chromadb
    from chromadb.config import Settings
    import agentic_memory.memory_system as module
    from agentic_memory.retrievers import ChromaRetriever
    from openai import OpenAI
    from bench.scoring import parse_json

    class PersistentRetriever(ChromaRetriever):
        def __init__(self, collection_name="memories", model_name="bge-m3"):
            root, meter, backend = _CONTEXT.value
            embeddings = MeteredEmbeddings(backend._embeddings, meter)

            class EmbeddingFunction:
                def __call__(self, input):
                    return embeddings.embed_texts(list(input))

            client = chromadb.PersistentClient(
                path=str(root / "chroma"),
                settings=Settings(anonymized_telemetry=False, allow_reset=False),
            )

            class Client:
                def reset(self):
                    pass  # upstream constructor reset must not erase a cached episode

                def __getattr__(self, name):
                    return getattr(client, name)

            self.client = Client()
            self.embedding_function = EmbeddingFunction()
            self.collection = client.get_or_create_collection(
                name="memories", embedding_function=self.embedding_function
            )

        def search(self, query, k=5):
            count = self.collection.count()
            if not count:
                return {
                    "ids": [[]],
                    "documents": [[]],
                    "metadatas": [[]],
                    "distances": [[]],
                }
            return super().search(query, min(k, count))

    class Controller:
        def __init__(self, *args, **kwargs):
            root, meter, backend = _CONTEXT.value
            self.config = backend._config
            self.failed = False
            self.llm = self
            self.client = OpenAI(
                api_key=self.config.llm_api_key,
                base_url=self.config.llm_base_url,
                timeout=300,
            )
            meter_chat_completions(self.client, meter=meter, gate=backend._gate, routing_context={"system": "amem", "store": str(root)})

        def get_completion(
            self, prompt, response_format=None, temperature=1.0, **kwargs
        ):
            try:
                # Keep the upstream schema and prompts; normalize JSON framing
                # because this endpoint does not require OpenAI strict schemas.
                if response_format:
                    prompt += "\nRequired JSON schema: " + json.dumps(
                        response_format.get("json_schema", {}).get("schema", {})
                    )

                def generate():
                    return self.client.chat.completions.create(
                        model=self.config.llm_model,
                        messages=[
                            {
                                "role": "system",
                                "content": "You must respond with a JSON object.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        temperature=temperature,
                        max_tokens=self.config.max_output_tokens,
                    )

                def validate(response):
                    value = parse_json(response.choices[0].message.content or "")
                    schema = (
                        (response_format or {}).get("json_schema", {}).get("schema")
                    )
                    if schema:
                        import jsonschema

                        try:
                            jsonschema.validate(value, schema)
                        except jsonschema.ValidationError as error:
                            raise ValueError(str(error)) from error

                response = population_cache.validated_response(generate, validate)
                value = parse_json(response.choices[0].message.content or "")
                return json.dumps(value)
            except Exception:
                self.failed = True
                raise

    module.ChromaRetriever = PersistentRetriever
    module.LLMController = Controller
    return module


class AMemBackend:
    name = "amem"

    def __init__(self, config, *, chunk_chars=6000):
        self._config = config
        self._chunk_chars = chunk_chars
        self._embeddings = EmbeddingEndpoint(config)
        self._gate = ConcurrencyGate(config.llm_concurrency)
        self.module = install_factories()
        self.registry = EpisodeRegistry(
            self._build, maxsize=config.episode_cache, closer=self._close
        )

    def _root(self, episode_id):
        return self._config.storage / safe_name(episode_id)

    @staticmethod
    def _active_root(root):
        pointer = root / "active-store.json"
        if pointer.exists():
            return root / json.loads(pointer.read_text())["directory"]
        return root  # existing completed stores remain readable

    @staticmethod
    def _new_store(root):
        directory = "store-" + uuid.uuid4().hex
        (root / directory).mkdir(parents=True, exist_ok=True)
        pointer = root / "active-store.json"
        temporary = pointer.with_suffix(".tmp")
        temporary.write_text(json.dumps({"directory": directory}))
        os.replace(temporary, pointer)

    def _build(self, episode_id, meter):
        root = self._active_root(self._root(episode_id))
        root.mkdir(parents=True, exist_ok=True)
        _CONTEXT.value = (root, meter, self)
        memory = self.module.AgenticMemorySystem(
            model_name=self._config.embedding_model,
            llm_model=self._config.llm_model,
            api_key=self._config.llm_api_key,
        )
        state = root / "notes.json"
        if state.exists():
            saved = json.loads(state.read_text())
            memory.memories = {
                key: self.module.MemoryNote(**value)
                for key, value in saved["notes"].items()
            }
            memory.evo_cnt = saved["evo_cnt"]
        memory._bench_root = root
        return memory

    @staticmethod
    def _save(memory):
        path = memory._bench_root / "notes.json"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(
                {
                    "notes": {key: vars(note) for key, note in memory.memories.items()},
                    "evo_cnt": memory.evo_cnt,
                },
                stream,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def _close(self, memory):
        self._save(memory)
        memory.llm_controller.client.close()

    def ingest(self, *, slot, memories, metadata):
        root = self._root(slot.episode_id)
        digest = population_cache.fingerprint(
            memories,
            self._config,
            {"adapter": "amem-source-time-v2", "chunk_chars": self._chunk_chars},
        )
        self.registry.drop(slot)
        cached = population_cache.load(root, digest, slot.meter)
        active = self._active_root(root)
        if (
            cached is not None
            and (active / "notes.json").exists()
            and (active / "chroma").exists()
        ):
            self.registry.store(slot)
            return cached
        slot.meter.reset()
        (root / "population-cache.json").unlink(missing_ok=True)
        # A fresh generation avoids Chroma's process-wide stale client handles
        # after an interrupted or invalidated population. Complete stores reuse
        # their original generation; previous generations remain on disk.
        self._new_store(root)
        memory = self.registry.store(slot)
        started = time.perf_counter()
        documents = memory_documents(memories, max_chars=self._chunk_chars)
        slot.progress.expect(len(documents), unit="note")
        for document in documents:
            source_time = datetime.fromisoformat(
                source_timestamp(document.get("created_at"))
            ).strftime("%Y%m%d%H%M")
            memory.add_note(document["content"], time=source_time)
            if memory.llm_controller.failed:
                raise RuntimeError(
                    "A-MEM evolution/API failure; population remains incomplete"
                )
            self._save(memory)
            slot.progress.advance()
        return population_cache.save(
            root,
            digest,
            slot.meter,
            {"n_notes": len(memory.memories)},
            time.perf_counter() - started,
        )

    def retrieve(self, *, slot, query, top_k):
        return [
            {"id": row["id"], "text": row["content"], "score": row["score"]}
            for row in self.registry.store(slot).search(query, k=top_k)
        ]

    def close(self):
        self.registry.close()


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--chunk-chars", type=int, default=6000)
    args = parser.parse_args()
    config = resolve_config(
        args, default_storage=Path("experiment/revisit/population/amem")
    )
    backend = AMemBackend(config, chunk_chars=args.chunk_chars)
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
