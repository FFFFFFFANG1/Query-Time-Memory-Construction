"""Strict search-summary agent with phase-isolated three-layer memory."""
from __future__ import annotations

import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .bm25 import count_tokens
from .chunking import AdaptiveChunkConfig, benchmark_chunks, corpus_chunk_config, default_tokenizer
from .corpus import load_corpus_docs
from .modes import MEMORY, het_mode
from .indexing import ensure_child_index, load_child_index
from .llm import FailoverChat

from .history import build_search_messages, build_summary_messages
from .het_update import claim_reference_map, mention_dates, validate_known
from .het_retrieval import HierarchicalEvidenceTreeMemory
from .memory import (
    L0Memory,
    L1CitationFIFO,
    L2History,
    execute_l0_file_tool,
    citations_in_known,
    persist_memory_layers,
)
from .parse import parse_native_tool_calls, validate_phase_actions
from .prompt_block import build_error_feedback
from .speculative import run_speculative_retrieval
from .tools import (
    SEARCH_TOOL_NAMES,
    SUMMARY_TOOL_NAMES,
    ToolRuntime,
    build_tool_schemas,
    render_retrieval_results,
    schemas_for_phase,
)
from .workspace import resolve_workspace_dir


UNCHANGED_L0_LIMIT = 5


@dataclass
class GeneratedTurn:
    content: str
    reasoning: Optional[str]
    tool_calls: list[Any]
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        serialized: list[Any] = []
        for call in self.tool_calls:
            if isinstance(call, dict):
                serialized.append(call)
            elif hasattr(call, "model_dump"):
                serialized.append(call.model_dump())
            else:
                function = getattr(call, "function", None)
                serialized.append(
                    {
                        "id": getattr(call, "id", None),
                        "type": getattr(call, "type", "function"),
                        "function": {
                            "name": getattr(function, "name", None),
                            "arguments": getattr(function, "arguments", None),
                        },
                    }
                )
        return {
            "content": self.content,
            "reasoning_content": self.reasoning,
            "tool_calls": serialized,
            "latency_s": self.latency_s,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
        }


@dataclass
class AgentConfig:
    max_budget: int = 15
    max_known: int = 20
    max_gap: int = 20
    max_hypotheses: int = 20
    max_item_chars: int = 500
    l1_capacity: int = 10
    history_request_tokens: int = 100
    reasoning_effort: str | None = None
    max_new_tokens: int = 4096
    temperature: float = 0.3
    model: str = "deepseek-v4-flash"
    base_url: str = "http://127.0.0.1:10730/v1"
    api_key: str = "EMPTY"
    llm_timeout: float = 300.0
    api_gate_dir: str | None = None
    backup_model: Optional[str] = None
    backup_base_url: Optional[str] = None
    backup_api_key: Optional[str] = None
    search_max_turns: int = 20
    bm25_topk: int = 10
    search_mode: str = "rrf"
    embedding_base_urls: tuple[str, ...] = ("http://127.0.0.1:18080/v1",)
    embedding_model: str = "bge-m3"
    embedding_api_key: str = "EMPTY"
    embedding_batch_size: int = 32
    embedding_timeout: float = 60.0
    rrf_k: int = 60
    max_parallel_searches: int = 4
    max_parallel_retrievals: Optional[int] = None
    bash_timeout_s: float = 20.0
    max_script_chars: int = 16_000
    max_tool_retries: int = 2
    speculative_retrieval: bool = True
    speculative_topk: int = 8
    chunk_target: int = 1024
    het_retrieval: bool = False
    mode: str | None = None
    het_topk: int = 8
    het_root: Optional[Path] = None
    workspace_dir: Optional[Path] = None
    tokenizer: Any = None

    def resolved_max_iterations(self) -> int:
        return max(1, int(self.max_budget))

    def resolved_l1_capacity(self) -> int:
        return max(0, min(10, int(self.l1_capacity)))

    def resolved_max_parallel_retrievals(self) -> int:
        configured = (
            self.max_parallel_retrievals
            if self.max_parallel_retrievals is not None
            else self.max_parallel_searches
        )
        return max(1, min(4, int(configured)))

    def resolved_search_mode(self) -> str:
        mode = str(self.search_mode or "bm25").strip().lower()
        if mode not in {"bm25", "embedding", "rrf"}:
            raise ValueError(f"invalid search_mode={self.search_mode!r}")
        return mode

    @property
    def het_mode(self) -> str:
        return het_mode(self.mode) if self.het_retrieval and self.mode else "static"

    def resolved_chunk_config(self) -> AdaptiveChunkConfig:
        return benchmark_chunks(512 if self.mode == MEMORY else self.chunk_target)

    def resolved_workspace_dir(self) -> Path:
        return resolve_workspace_dir(self.workspace_dir)

    def resolved_het_root(self) -> Path:
        configured = self.het_root
        if configured is not None:
            return Path(configured).expanduser().resolve()
        return self.resolved_workspace_dir() / "hierarchical-evidence-tree"

@dataclass
class AgentResult:
    question: str
    prediction: Optional[str]
    finish_reason: str
    memory: dict[str, Any]
    l1: dict[str, Any]
    l2: list[dict[str, Any]]
    budget_used: int
    n_bashes: int
    n_searches: int
    n_file_edits: int
    n_turns: int
    n_llm_calls: int
    llm_time_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    context_tokens_max: int
    context_tokens_sent: int
    speculative_retrieval_enabled: bool = False
    speculative_retrieval_used: bool = False
    speculative_retrieval_time_s: float = 0.0
    het_retrieval_enabled: bool = False
    het_retrieval_used: bool = False
    het_claims_returned: int = 0
    steps: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    total_time_s: float = 0.0
    max_budget: int = 15
    max_tool_retries: int = 2
    search_mode: str = "bm25"
    corpus_chunking: dict[str, Any] = field(default_factory=dict)
    memory_dir: Optional[str] = None
    workspace_dir: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "prediction": self.prediction,
            "natural_prediction": self.prediction,
            "finish_reason": self.finish_reason,
            "memory": self.memory,
            "l0": self.memory,
            "l1": self.l1,
            "l2": self.l2,
            "budget_used": self.budget_used,
            "natural_budget_used": self.budget_used,
            "total_budget_used": self.budget_used,
            "n_bashes": self.n_bashes,
            "n_searches": self.n_searches,
            "n_file_edits": self.n_file_edits,
            "n_turns": self.n_turns,
            "n_llm_calls": self.n_llm_calls,
            "llm_time_s": self.llm_time_s,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "context_tokens_max": self.context_tokens_max,
            "context_tokens_sent": self.context_tokens_sent,
            "speculative_retrieval_enabled": self.speculative_retrieval_enabled,
            "speculative_retrieval_used": self.speculative_retrieval_used,
            "speculative_retrieval_time_s": self.speculative_retrieval_time_s,
            "het_retrieval_enabled": self.het_retrieval_enabled,
            "het_retrieval_used": self.het_retrieval_used,
            "het_claims_returned": self.het_claims_returned,
            "steps": self.steps,
            "error": self.error,
            "total_time_s": self.total_time_s,
            "max_budget": self.max_budget,
            "max_tool_retries": self.max_tool_retries,
            "search_mode": self.search_mode,
            "corpus_chunking": self.corpus_chunking,
            "context": "phase_isolated_l0_l1_l2",
            "retrieval_profile": (
                "raw_plus_het_claim_peaks"
                if self.het_retrieval_enabled
                else "search_bash"
            ),
            "agent": "memseeker",
            "memory_dir": self.memory_dir,
            "workspace_dir": self.workspace_dir,
        }


class MemSeekerAgent:
    """Alternate search and summary while propagating no raw retrieval text."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.llm = FailoverChat(
            model=config.model,
            base_url=config.base_url,
            api_key=config.api_key,
            backup_model=config.backup_model,
            backup_base_url=config.backup_base_url,
            backup_api_key=config.backup_api_key,
            timeout=config.llm_timeout,
            api_gate_dir=config.api_gate_dir,
        )
        self.tool_schemas = build_tool_schemas(
            max_known=config.max_known,
            max_gap=config.max_gap,
            max_hypotheses=config.max_hypotheses,
            max_item_chars=config.max_item_chars,
            chunked_corpus=True,
        )

    def _generate(
        self,
        messages: list[dict[str, str]],
        *,
        phase: str,
        tool_names: Optional[tuple[str, ...]] = None,
    ) -> GeneratedTurn:
        schemas = schemas_for_phase(self.tool_schemas, phase)
        if tool_names is not None:
            allowed = set(tool_names)
            schemas = [
                schema
                for schema in schemas
                if schema.get("function", {}).get("name") in allowed
            ]
        if not schemas:
            raise ValueError(f"phase {phase!r} exposes no tool schemas")
        tool_choice: Any = "required"
        if len(schemas) == 1:
            tool_choice = {
                "type": "function",
                "function": {"name": schemas[0]["function"]["name"]},
            }
        started = time.time()
        response = self.llm.chat_completions_create(
            messages=messages,
            tools=schemas,
            tool_choice=tool_choice,
            parallel_tool_calls=phase == "search",
            temperature=float(self.config.temperature),
            max_tokens=max(1, int(self.config.max_new_tokens)),
            **({"reasoning_effort": self.config.reasoning_effort} if self.config.reasoning_effort else {}),
        )
        latency_s = time.time() - started
        if not response.choices:
            raise IndexError("chat.completions returned empty choices")
        message = response.choices[0].message
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
            or prompt_tokens + completion_tokens
        )
        return GeneratedTurn(
            content=message.content or "",
            reasoning=(
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
            ),
            tool_calls=list(getattr(message, "tool_calls", None) or []),
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def run(
        self,
        question: str,
        corpus_dir: str | Path,
        *,
        system_prompt: str = "",
        memory_dir: str | Path | None = None,
        scratch_dir: str | Path | None = None,
        require_cached_index: bool = False,
        audit_key: Optional[str] = None,
        corpus_id: str | None = None,
        trajectory_order: int | None = None,
    ) -> AgentResult:
        del audit_key
        started = time.time()
        corpus_path = Path(corpus_dir)
        parent_docs = load_corpus_docs(corpus_path, mode=self.config.mode)
        workspace_path = self.config.resolved_workspace_dir()
        workspace_path.mkdir(parents=True, exist_ok=True)
        chunk_config = corpus_chunk_config(parent_docs, self.config.resolved_chunk_config())
        chunk_tokenizer = default_tokenizer()
        index_loader = load_child_index if require_cached_index else ensure_child_index
        bundle = index_loader(
            corpus_dir=corpus_path,
            parent_docs=parent_docs,
            chunk_config=chunk_config,
            tokenizer=chunk_tokenizer,
            workspace_dir=workspace_path,
        )
        docs = bundle.chunks
        runtime_bm25 = bundle.bm25
        runtime_embedding_cache_dir = bundle.index_dir
        runtime_corpus_path = bundle.corpus_dir
        corpus_chunking: dict[str, Any] = {
            "enabled": True,
            **asdict(chunk_config),
            "tokenizer": str(getattr(chunk_tokenizer, "name", "fallback_chars_per_3")),
            "n_parent_docs": len(parent_docs),
            "n_child_chunks": len(docs),
            "index_dir": str(bundle.index_dir),
        }
        temporary_scratch: tempfile.TemporaryDirectory[str] | None = None
        if scratch_dir is None:
            temporary_scratch = tempfile.TemporaryDirectory(prefix="memseeker-")
            resolved_scratch = Path(temporary_scratch.name)
        else:
            resolved_scratch = Path(scratch_dir)
            resolved_scratch.mkdir(parents=True, exist_ok=True)
        temporary_memory: tempfile.TemporaryDirectory[str] | None = None
        if memory_dir is None:
            temporary_memory = tempfile.TemporaryDirectory(prefix="memseeker-l0-")
            resolved_memory = Path(temporary_memory.name)
        else:
            resolved_memory = Path(memory_dir)
            resolved_memory.mkdir(parents=True, exist_ok=True)
        l0_path = resolved_memory / "l0.txt"

        max_iterations = self.config.resolved_max_iterations()
        max_parallel = self.config.resolved_max_parallel_retrievals()
        runtime = ToolRuntime(
            corpus_dir=runtime_corpus_path,
            docs=docs,
            scratch_dir=resolved_scratch,
            search_max_turns=max(1, int(self.config.search_max_turns)),
            bm25_topk=max(1, int(self.config.bm25_topk)),
            search_mode=self.config.resolved_search_mode(),
            embedding_base_urls=self.config.embedding_base_urls,
            embedding_model=self.config.embedding_model,
            embedding_api_key=self.config.embedding_api_key,
            embedding_batch_size=max(1, int(self.config.embedding_batch_size)),
            embedding_timeout=max(1.0, float(self.config.embedding_timeout)),
            embedding_cache_dir=runtime_embedding_cache_dir,
            require_embedding_cache=bool(require_cached_index),
            rrf_k=max(1, int(self.config.rrf_k)),
            max_parallel_retrievals=max_parallel,
            bash_timeout_s=max(0.1, float(self.config.bash_timeout_s)),
            max_script_chars=max(1, int(self.config.max_script_chars)),
            tokenizer=self.config.tokenizer,
            bm25=runtime_bm25,
        )
        l0 = L0Memory(
            het_mode=self.config.het_mode,
            max_known=self.config.max_known,
            max_gap=self.config.max_gap,
            max_hypotheses=self.config.max_hypotheses,
            max_item_chars=self.config.max_item_chars,
        )
        l0.seed_root_gap(question)
        l1 = L1CitationFIFO(
            docs=docs,
            capacity=self.config.resolved_l1_capacity(),
        )
        l2 = L2History(
            request_max_tokens=max(1, int(self.config.history_request_tokens)),
            tokenizer=self.config.tokenizer,
        )

        steps: list[dict[str, Any]] = []
        prediction: Optional[str] = None
        finish_reason = "max_iterations"
        error: Optional[str] = None
        budget_used = 0
        n_bashes = 0
        n_searches = 0
        n_file_edits = 0
        n_llm_calls = 0
        llm_time_s = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        context_tokens_max = 0
        context_tokens_sent = 0
        speculative_retrieval_used = False
        speculative_retrieval_time_s = 0.0
        het_retrieval_used = False
        het_claims_returned = 0

        def record_generation(
            generated: GeneratedTurn,
            *,
            phase: str,
            iteration: int,
            messages: list[dict[str, str]],
        ) -> None:
            nonlocal n_llm_calls, llm_time_s, prompt_tokens, completion_tokens
            nonlocal total_tokens, context_tokens_max, context_tokens_sent
            context_tokens = count_tokens(
                "\n\n".join(str(message.get("content") or "") for message in messages),
                self.config.tokenizer,
            )
            n_llm_calls += 1
            llm_time_s += generated.latency_s
            prompt_tokens += generated.prompt_tokens
            completion_tokens += generated.completion_tokens
            total_tokens += generated.total_tokens
            context_tokens_max = max(context_tokens_max, context_tokens)
            context_tokens_sent += context_tokens
            steps.append(
                {
                    "type": "llm",
                    "phase": phase,
                    "iteration": iteration,
                    "messages": messages,
                    "estimated_context_tokens": context_tokens,
                    **generated.to_dict(),
                }
            )

        def persist() -> None:
            persist_memory_layers(resolved_memory, l0=l0, l1=l1, l2=l2)

        def retry_detail(
            actions: list[Any],
            *,
            allowed: tuple[str, ...],
            payloads: list[dict[str, Any]] | None = None,
        ) -> str:
            lines = [f"allowed_tools: {', '.join(allowed)}", "attempted_calls:"]
            for index, action in enumerate(actions, start=1):
                rendered = str(action.tool_call_only or "").strip() or "(no valid call)"
                lines.append(f"- call #{index}: {rendered}")
                if action.error:
                    lines.append(f"  parse_error: {action.error}")
                if payloads is not None and index <= len(payloads):
                    payload = payloads[index - 1]
                    lines.append(
                        "  execution: "
                        + ("ok" if payload.get("ok") else f"error: {payload.get('error')}")
                    )
            lines.append(
                "This retry does not cost an iteration or change L0 or L1."
            )
            return "\n".join(lines)

        def record_retry_error(
            *,
            phase: str,
            iteration: int,
            attempt: int,
            message: str,
            detail: str,
        ) -> None:
            steps.append(
                {
                    "type": "error_feedback",
                    "phase": phase,
                    "iteration": iteration,
                    "attempt": attempt,
                    "error": message,
                    "detail": detail,
                    "ephemeral": True,
                }
            )

        persist()
        try:
            consecutive_summary_noop_rounds = 0
            unchanged_l0_rounds = 0
            max_retries = max(0, int(self.config.max_tool_retries))
            speculative = None
            if self.config.speculative_retrieval and max_iterations >= 2:
                het_retriever = None
                het_setup_error: str | None = None
                if self.config.het_retrieval:
                    try:
                        het_retriever = HierarchicalEvidenceTreeMemory(
                            graph_root=self.config.resolved_het_root(),
                            mode=self.config.het_mode,
                            corpus_id=str(corpus_id or corpus_path.resolve()),
                            embedding_base_urls=self.config.embedding_base_urls,
                            embedding_model=self.config.embedding_model,
                            embedding_api_key=self.config.embedding_api_key,
                            embedding_batch_size=max(
                                1, int(self.config.embedding_batch_size)
                            ),
                            embedding_timeout=max(
                                1.0, float(self.config.embedding_timeout)
                            ),
                            rrf_k=max(1, int(self.config.rrf_k)),
                        )
                    except Exception as exc:
                        het_setup_error = f"{type(exc).__name__}: {exc}"
                speculative = run_speculative_retrieval(
                    runtime=runtime,
                    question=question,
                    topk=max(1, int(self.config.speculative_topk)),
                    het_retriever=het_retriever,
                    het_topk=max(0, int(self.config.het_topk)),
                    before_trajectory_order=trajectory_order,
                )
                if het_setup_error:
                    steps.append(
                        {
                            "type": "het_retrieval_fallback",
                            "phase": "search",
                            "iteration": 1,
                            "error": het_setup_error,
                            "ephemeral": True,
                        }
                    )
                speculative_retrieval_time_s += speculative.latency_s
                if speculative.used:
                    speculative_retrieval_used = True
                    het_retrieval_used = speculative.het_used
                    het_claims_returned = int(
                        (speculative.het or {}).get("n_returned") or 0
                    )
                else:
                    steps.append(
                        {
                            "type": "speculative_retrieval_fallback",
                            "phase": "search",
                            "iteration": 1,
                            "error": speculative.error,
                            "latency_s": speculative.latency_s,
                            "ephemeral": True,
                        }
                    )
            visible_claims = claim_reference_map(
                (speculative.het or {}).get("claim_hits", []) if speculative else []
            )
            retrieval_result = "(no retrieval result)"
            while budget_used < max_iterations:
                iteration = budget_used + 1
                search_feedback: str | None = None
                calls: list[tuple[str, dict[str, Any]]] = []
                payloads: list[dict[str, Any]] = []
                abort_iteration = False
                stalled = unchanged_l0_rounds >= UNCHANGED_L0_LIMIT
                if iteration == max_iterations or stalled:
                    # Reuse the last batch without another search or L2 entry.
                    retrieval_iteration = iteration - 1
                    speculative_iteration = False
                else:
                    speculative_iteration = bool(
                        iteration == 1 and speculative is not None and speculative.used
                    )
                    if speculative_iteration:
                        calls = speculative.calls
                        payloads = speculative.payloads
                    for attempt in range(0 if speculative_iteration else max_retries + 1):
                        search_messages = build_search_messages(
                            question=question,
                            system_prompt=system_prompt,
                            l0=l0,
                            l1=l1,
                            l2=l2,
                            iteration=iteration,
                            max_iterations=max_iterations,
                            max_parallel_retrievals=max_parallel,
                            max_item_chars=self.config.max_item_chars,
                            error_feedback=search_feedback,
                        )
                        try:
                            generated_search = self._generate(
                                search_messages,
                                phase="search",
                                tool_names=SEARCH_TOOL_NAMES,
                            )
                        except Exception as exc:
                            finish_reason = "api_error"
                            error = f"{type(exc).__name__}: {exc}"
                            steps.append(
                                {
                                    "type": "api_error",
                                    "phase": "search",
                                    "iteration": iteration,
                                    "error": error,
                                }
                            )
                            abort_iteration = True
                            break
                        record_generation(
                            generated_search,
                            phase="search",
                            iteration=iteration,
                            messages=search_messages,
                        )
                        search_actions = parse_native_tool_calls(
                            content=generated_search.content,
                            tool_calls=generated_search.tool_calls,
                            reasoning=generated_search.reasoning,
                        )
                        issue = validate_phase_actions(
                            search_actions,
                            phase="search",
                            max_parallel_retrievals=max_parallel,
                        )
                        attempted_payloads: list[dict[str, Any]] | None = None
                        if not issue:
                            calls = [
                                (str(action.name), dict(action.arguments))
                                for action in search_actions
                            ]
                            payloads = runtime.execute_retrieval_batch(calls)
                            attempted_payloads = payloads
                            failures = [
                                str(payload.get("error") or "retrieval failed")
                                for payload in payloads
                                if not payload.get("ok")
                            ]
                            if failures:
                                issue = "; ".join(failures)
                        if not issue:
                            break
                        detail = retry_detail(
                            search_actions,
                            allowed=SEARCH_TOOL_NAMES,
                            payloads=attempted_payloads,
                        )
                        record_retry_error(
                            phase="search",
                            iteration=iteration,
                            attempt=attempt + 1,
                            message=issue,
                            detail=detail,
                        )
                        if attempt >= max_retries:
                            # Summarize any usable results in the last batch. Invalid
                            # requests were never executed and have no payload.
                            if attempted_payloads is None:
                                calls, payloads = [], []
                            break
                        if attempted_payloads is not None:
                            l2.append_iteration(
                                iteration=iteration, calls=calls, payloads=payloads,
                                promoted_refs=set(), retry=True,
                            )
                        search_feedback = build_error_feedback(
                            phase="search",
                            error=issue,
                            detail=detail,
                        )
                    if abort_iteration:
                        break

                    retrieval_result = (
                        speculative.rendered_result
                        if speculative_iteration
                        else render_retrieval_results(
                            calls,
                            payloads,
                        )
                    )
                    budget_used += 1
                    n_searches += sum(name == "search" for name, _ in calls)
                    n_bashes += sum(name == "bash" for name, _ in calls)
                    steps.append(
                        {
                            "type": "retrieval",
                            "phase": "search",
                            "iteration": iteration,
                            "speculative": speculative_iteration,
                            "het": speculative.het if speculative_iteration else None,
                            "het_error": (
                                speculative.het_error if speculative_iteration else None
                            ),
                            "calls": [
                                {
                                    "name": name,
                                    "arguments": arguments,
                                    "payload": payload,
                                }
                                for (name, arguments), payload in zip(calls, payloads)
                            ],
                            "ephemeral_result": retrieval_result,
                            "ephemeral_result_tokens": count_tokens(
                                retrieval_result, self.config.tokenizer
                            ),
                        }
                    )

                    retrieval_iteration = iteration
                iteration = budget_used + 1
                answer_trigger = None
                if iteration == max_iterations:
                    answer_trigger = "final_iteration"
                elif stalled:
                    answer_trigger = "unchanged_l0"
                answer_only = answer_trigger is not None
                l0_before = l0.to_dict()
                known_before = l0_before["known"]
                refs_before = set(citations_in_known(l0.known))
                summary_feedback: str | None = None
                summary_committed = False
                summary_noop = False
                write_failed = False
                action: Any = None
                promoted_refs: set[str] = set()
                used_refs: set[str] = set()
                summary_payload: dict[str, Any] = {}

                def summary_context(only_answer, feedback):
                    return build_summary_messages(
                        question=question,
                        system_prompt=system_prompt,
                        l0=l0,
                        l1=l1,
                        retrieval_result=retrieval_result,
                        initial_retrieval=speculative_iteration,
                        iteration=iteration,
                        max_iterations=max_iterations,
                        max_parallel_retrievals=max_parallel,
                        max_item_chars=self.config.max_item_chars,
                        error_feedback=feedback,
                        answer_only=only_answer,
                    )

                for attempt in range(max_retries + 1):
                    summary_messages = summary_context(answer_only, summary_feedback)
                    allowed_summary_tools = ("answer",) if answer_only else SUMMARY_TOOL_NAMES
                    try:
                        generated_summary = self._generate(
                            summary_messages,
                            phase="summary",
                            tool_names=allowed_summary_tools,
                        )
                    except Exception as exc:
                        finish_reason = "api_error"
                        error = f"{type(exc).__name__}: {exc}"
                        steps.append(
                            {
                                "type": "api_error",
                                "phase": "summary",
                                "iteration": iteration,
                                "error": error,
                            }
                        )
                        abort_iteration = True
                        break
                    record_generation(
                        generated_summary,
                        phase="summary",
                        iteration=iteration,
                        messages=summary_messages,
                    )
                    summary_actions = parse_native_tool_calls(
                        content=generated_summary.content,
                        tool_calls=generated_summary.tool_calls,
                        reasoning=generated_summary.reasoning,
                    )
                    issue = validate_phase_actions(
                        summary_actions,
                        phase="summary",
                        max_parallel_retrievals=max_parallel,
                    )
                    action = summary_actions[0]
                    if not issue and answer_only and action.name != "answer":
                        issue = "answer-only phase requires an answer"
                    if not issue and action.name == "write_file":
                        try:
                            if self.config.het_mode == "temporal":
                                proposed = l0.parse(str(action.arguments.get("content") or ""))
                                validate_known(proposed["known"], visible_claims)
                            before = execute_l0_file_tool(
                                l0,
                                l0_path,
                                name=str(action.name),
                                arguments=dict(action.arguments),
                                citation_catalog=l1.catalog_refs,
                            )
                        except ValueError as exc:
                            issue = str(exc)
                        else:
                            if before is None:
                                consecutive_summary_noop_rounds += 1
                                summary_noop = True
                                summary_payload = {
                                    "ok": True,
                                    "no_change": True,
                                    "consecutive_noop_rounds": (
                                        consecutive_summary_noop_rounds
                                    ),
                                    "positive_evidence_progress": False,
                                    "workspace_file": "l0.txt",
                                    "l1_refs": l1.refs,
                                }
                                summary_committed = True
                                break
                            consecutive_summary_noop_rounds = 0
                            refs_after = set(citations_in_known(l0.known))
                            promoted_refs = refs_after - refs_before
                            added_known = [
                                item for item in l0.known if item not in known_before
                            ]
                            used_refs = set(citations_in_known(added_known))
                            positive_evidence_progress = bool(
                                len(l0.known) > len(known_before) or promoted_refs
                            )
                            n_file_edits += 1
                            summary_payload = {
                                "ok": True,
                                "before": before,
                                "l0": l0.to_dict(),
                                "workspace_file": "l0.txt",
                                "added_known": added_known,
                                "promoted_refs": [
                                    f"[R{ref}]" for ref in sorted(promoted_refs)
                                ],
                                "positive_evidence_progress": positive_evidence_progress,
                            }
                            summary_committed = True
                            break
                    elif not issue:
                        answer = str(action.arguments.get("answer") or "").strip()
                        if not answer:
                            issue = "answer must not be empty"
                        else:
                            prediction = answer
                            summary_payload = {
                                "ok": True,
                                "answer": answer,
                                "forced": answer_trigger is not None,
                                **({"trigger": answer_trigger} if answer_trigger else {}),
                            }
                            summary_committed = True
                            break

                    # The function name survives malformed JSON. Once the model
                    # tries to answer, never let a retry edit L0 or resume search.
                    if any(a.name == "answer" for a in summary_actions):
                        answer_only = True
                    detail = (
                        "Return one complete answer call with valid JSON. Keep it concise."
                        if answer_only else retry_detail(summary_actions, allowed=allowed_summary_tools)
                    )
                    record_retry_error(
                        phase="summary",
                        iteration=iteration,
                        attempt=attempt + 1,
                        message=str(issue),
                        detail=detail,
                    )
                    if attempt >= max_retries:
                        if not answer_only:
                            # No invalid edit is committed. This summary still costs
                            # one iteration, including when every retry failed.
                            write_failed = True
                            summary_committed = True
                            summary_payload = {
                                "ok": False,
                                "no_change": True,
                                "error": str(issue),
                            }
                            break
                        finish_reason = "tool_retry_exhausted"
                        error = str(issue)
                        abort_iteration = True
                        break
                    summary_feedback = build_error_feedback(
                        phase="summary",
                        error=str(issue),
                        detail=detail,
                    )
                if abort_iteration or not summary_committed:
                    if answer_only:
                        # A suite retry resumes this exact final summary. Keep
                        # the checkpoint out of the model's memory layers.
                        feedback = build_error_feedback(
                            phase="summary", error=error or "invalid answer",
                            detail="Return one complete answer call with valid JSON. Keep it concise.",
                        )
                        steps[-1]["answer_retry"] = {
                            "messages": summary_context(True, feedback),
                            "trigger": answer_trigger,
                        }
                        l2.append_iteration(
                            iteration=retrieval_iteration, calls=calls, payloads=payloads,
                            promoted_refs=set(), answer_failed=True,
                        )
                        persist()
                    break

                budget_used += 1
                if not write_failed:
                    l1.observe(payloads)
                    l1.sync(l0.known)
                answered = not write_failed and action.name == "answer"
                if not answered:
                    l0.seed_root_gap(question)
                    summary_payload["l1_refs"] = l1.refs
                    summary_payload["l0"] = l0.to_dict()
                    # Count batches, including speculative retrieval, only after
                    # the final summary attempt and canonical gap restoration.
                    unchanged_l0_rounds = (
                        unchanged_l0_rounds + 1 if summary_payload["l0"] == l0_before else 0
                    )
                    summary_payload["unchanged_l0_rounds"] = unchanged_l0_rounds
                    if self.config.het_mode == "temporal" and not summary_noop and not write_failed:
                        dates = mention_dates(citations_in_known(l0.known), parent_docs)
                        if dates:
                            summary_payload["mention_dates"] = dates

                if summary_noop:
                    steps.append(
                        {
                            "type": "summary_noop",
                            "phase": "summary",
                            "iteration": iteration,
                            "name": action.name,
                            "arguments": action.arguments,
                            "consecutive_noop_rounds": (
                                consecutive_summary_noop_rounds
                            ),
                        }
                    )

                l2.append_iteration(
                    iteration=retrieval_iteration,
                    calls=calls,
                    payloads=payloads,
                    promoted_refs=used_refs,
                    answered=answered,
                    write_failed=write_failed,
                )
                persist()
                steps.append({
                    "type": "summary_commit",
                    "phase": "summary",
                    "iteration": iteration,
                    "name": "summary_skipped" if write_failed else action.name,
                    "arguments": {} if write_failed else action.arguments,
                    "payload": summary_payload,
                    "l2_appended": len(calls),
                })
                if answered:
                    finish_reason = "terminate"
                    break
            else:
                finish_reason = "max_iterations"
        finally:
            if temporary_scratch is not None:
                temporary_scratch.cleanup()
            if temporary_memory is not None:
                temporary_memory.cleanup()

        return AgentResult(
            question=question,
            prediction=prediction,
            finish_reason=finish_reason,
            memory=l0.to_dict(),
            l1=l1.to_dict(),
            l2=l2.to_dict(),
            budget_used=budget_used,
            n_bashes=n_bashes,
            n_searches=n_searches,
            n_file_edits=n_file_edits,
            n_turns=n_llm_calls,
            n_llm_calls=n_llm_calls,
            llm_time_s=llm_time_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            context_tokens_max=context_tokens_max,
            context_tokens_sent=context_tokens_sent,
            speculative_retrieval_enabled=bool(self.config.speculative_retrieval),
            speculative_retrieval_used=speculative_retrieval_used,
            speculative_retrieval_time_s=speculative_retrieval_time_s,
            het_retrieval_enabled=bool(self.config.het_retrieval),
            het_retrieval_used=het_retrieval_used,
            het_claims_returned=het_claims_returned,
            steps=steps,
            error=error,
            total_time_s=time.time() - started,
            max_budget=max_iterations,
            max_tool_retries=max_retries,
            search_mode=self.config.resolved_search_mode(),
            corpus_chunking=corpus_chunking,
            memory_dir=str(Path(memory_dir).resolve()) if memory_dir is not None else None,
            workspace_dir=str(workspace_path),
        )


__all__ = ["AgentConfig", "AgentResult", "GeneratedTurn", "MemSeekerAgent"]
