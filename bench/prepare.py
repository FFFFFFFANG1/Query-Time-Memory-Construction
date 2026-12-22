from __future__ import annotations

import argparse
import ast
import copy
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .constants import DATA_ROOT, OFFICIAL_SOURCES
from .io import dump_json, iter_jsonl, load_dataset, load_json
from .schema import dataset, memory, question, validate_dataset


CL_TASK_DELIMITER = "<|TASK|>"
LOCOMO_EVIDENCE_ID = re.compile(r"D(\d+):0*(\d+)")


def _text_messages(messages: Iterable[dict[str, Any]]) -> str:
    lines = []
    for message in messages:
        speaker = message.get("speaker", message.get("role", "unknown"))
        text = message.get("text", message.get("message", message.get("content", "")))
        lines.append(f"{speaker}: {text}")
        caption = message.get("blip_caption")
        if caption:
            lines.append(f"image caption: {caption}")
    return "\n".join(lines)


def _text_messages_with_refs(
    messages: Iterable[dict[str, Any]],
    *,
    source_id_key: str | None = None,
    source_id_prefix: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Render messages while retaining source-message character boundaries."""

    blocks: list[str] = []
    refs: list[dict[str, Any]] = []
    cursor = 0
    for message_index, message in enumerate(messages):
        speaker = message.get("speaker", message.get("role", "unknown"))
        value = message.get("text", message.get("message", message.get("content", "")))
        lines = [f"{speaker}: {value}"]
        caption = message.get("blip_caption")
        if caption:
            lines.append(f"image caption: {caption}")
        block = "\n".join(lines)
        if blocks:
            cursor += 1  # Separator inserted by the final join.
        start = cursor
        blocks.append(block)
        cursor += len(block)
        source_id = str(message.get(source_id_key) or "") if source_id_key else ""
        if not source_id and source_id_prefix:
            source_id = f"{source_id_prefix}:turn-{message_index}"
        refs.append(
            {
                "source_id": source_id,
                "message_index": message_index,
                "char_start": start,
                "char_end": cursor,
                "has_answer": bool(message.get("has_answer", False)),
            }
        )
    return "\n".join(blocks), refs


def _locomo_evidence_ids(values: Any) -> list[str]:
    """Canonicalize known formatting noise in upstream LoCoMo evidence IDs."""

    raw_values = values if isinstance(values, list) else [values]
    result: list[str] = []
    for value in raw_values:
        for session, turn in LOCOMO_EVIDENCE_ID.findall(str(value)):
            source_id = f"D{int(session)}:{int(turn)}"
            if source_id not in result:
                result.append(source_id)
    return result


def prepare_locomo(source: Path, *, benchmark: str = "locomo") -> dict[str, Any]:
    rows = load_json(source)
    episodes = []
    for conversation_index, row in enumerate(rows):
        episode_id = str(row.get("sample_id", f"conv-{conversation_index}"))
        conversation = row["conversation"]
        memories = []
        source_ref_index: dict[str, dict[str, Any]] = {}
        session_numbers = sorted(
            int(key.removeprefix("session_"))
            for key in conversation
            if key.startswith("session_") and not key.endswith("_date_time")
        )
        for number in session_numbers:
            messages = conversation.get(f"session_{number}")
            if not isinstance(messages, list):
                continue
            memory_id = f"{episode_id}:session-{number}"
            rendered, source_refs = _text_messages_with_refs(
                messages,
                source_id_key="dia_id",
            )
            for ref in source_refs:
                source_id = str(ref.get("source_id") or "")
                if source_id:
                    source_ref_index[source_id] = {
                        "source_id": source_id,
                        "memory_id": memory_id,
                        "char_start": ref["char_start"],
                        "char_end": ref["char_end"],
                        "kind": "supporting",
                        "provenance": "upstream",
                    }
            memories.append(
                memory(
                    memory_id,
                    rendered,
                    created_at=str(conversation.get(f"session_{number}_date_time", "")),
                    metadata={"session_index": number, "source_refs": source_refs},
                )
            )
        questions = []
        for qa_index, qa in enumerate(row.get("qa", [])):
            raw_answer = qa.get("answer", [])
            answers = raw_answer if isinstance(raw_answer, list) else [raw_answer]
            raw_evidence = [str(value) for value in qa.get("evidence", [])]
            native_evidence = _locomo_evidence_ids(raw_evidence)
            evidence_refs = [
                source_ref_index[source_id]
                for source_id in native_evidence
                if source_id in source_ref_index
            ]
            questions.append(
                question(
                    str(qa.get("qa_id") or f"{episode_id}#q{qa_index:04d}"),
                    qa.get("question", ""),
                    gold_answers=[str(value) for value in answers],
                    category=str(qa.get("category", "")),
                    judge={"type": "aml_binary"},
                    metadata={
                        "evidence": raw_evidence,
                        "evidence_source_ids": native_evidence,
                        "evidence_refs": evidence_refs,
                        "is_multi_modality": bool(qa.get("is_multi_modality", False)),
                    },
                )
            )
        episodes.append(
            {
                "episode_id": episode_id,
                "memories": memories,
                "questions": questions,
                "metadata": {
                    "speaker_a": conversation.get("speaker_a", ""),
                    "speaker_b": conversation.get("speaker_b", ""),
                },
            }
        )
    return dataset(benchmark, episodes, source=OFFICIAL_SOURCES[benchmark])


def prepare_longmemeval(source: Path) -> dict[str, Any]:
    episodes = []
    for row in load_json(source):
        episode_id = str(row["question_id"])
        is_abstention = episode_id.endswith("_abs")
        memories = []
        sessions = row.get("haystack_sessions", [])
        ids = row.get("haystack_session_ids", [])
        dates = row.get("haystack_dates", [])
        memory_ids: set[str] = set()
        source_refs_by_memory: dict[str, list[dict[str, Any]]] = {}
        for index, messages in enumerate(sessions):
            memory_id = str(ids[index] if index < len(ids) else f"{episode_id}:session-{index}")
            rendered, source_refs = _text_messages_with_refs(
                messages,
                source_id_prefix=memory_id,
            )
            memory_ids.add(memory_id)
            source_refs_by_memory[memory_id] = source_refs
            memories.append(
                memory(
                    memory_id,
                    rendered,
                    created_at=str(dates[index] if index < len(dates) else ""),
                    metadata={
                        "session_index": index,
                        "source_refs": source_refs,
                        "answer_turn_indices": [
                            ref["message_index"] for ref in source_refs if ref["has_answer"]
                        ],
                    },
                )
            )
        answer_session_ids = [str(value) for value in row.get("answer_session_ids", [])]
        evidence_refs = []
        for source_id in answer_session_ids:
            if source_id not in memory_ids:
                continue
            answer_turns = [
                ref
                for ref in source_refs_by_memory.get(source_id, [])
                if ref["has_answer"]
            ]
            if not is_abstention and answer_turns:
                for turn in answer_turns:
                    evidence_refs.append(
                        {
                            "source_id": str(turn["source_id"]),
                            "parent_source_id": source_id,
                            "memory_id": source_id,
                            "char_start": turn["char_start"],
                            "char_end": turn["char_end"],
                            "kind": "supporting",
                            "provenance": "upstream",
                        }
                    )
            else:
                evidence_refs.append(
                    {
                        "source_id": source_id,
                        "memory_id": source_id,
                        "kind": "negative" if is_abstention else "supporting",
                        "provenance": "upstream",
                    }
                )
        episodes.append(
            {
                "episode_id": episode_id,
                "memories": memories,
                "questions": [
                    question(
                        episode_id,
                        row["question"],
                        gold_answers=[str(row.get("answer", ""))],
                        category=str(row.get("question_type", "")),
                        judge={"type": "aml_binary"},
                        metadata={
                            "question_date": row.get("question_date", ""),
                            "answer_session_ids": answer_session_ids,
                            "evidence_refs": evidence_refs,
                            "is_abstention": is_abstention,
                        },
                    )
                ],
                "metadata": {},
            }
        )
    return dataset("longmemeval", episodes, source=OFFICIAL_SOURCES["longmemeval"])


def prepare_hotpotqa_source(source: Path) -> dict[str, Any]:
    """Preserve official HotpotQA QA/evidence before shared-store repacking."""

    episodes = []
    if source.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(source).to_pylist()
    else:
        rows = load_json(source)
    for row in rows:
        question_id = str(row.get("_id", row.get("id")))
        memories = []
        sentence_index: dict[tuple[str, int], dict[str, Any]] = {}
        paragraph_index_by_title: dict[str, str] = {}
        raw_context = row.get("context", [])
        if isinstance(raw_context, dict):
            raw_context = list(zip(raw_context.get("title", []), raw_context.get("sentences", [])))
        for paragraph_index, paragraph in enumerate(raw_context):
            title, sentences = paragraph
            memory_id = f"hotpot:{question_id}:paragraph-{paragraph_index}"
            paragraph_index_by_title[str(title)] = memory_id
            blocks = [str(title)]
            cursor = len(blocks[0]) + 1
            source_refs = []
            for sentence_id, sentence in enumerate(sentences):
                text = str(sentence)
                start = cursor
                blocks.append(text)
                cursor += len(text) + 1
                source_id = f"{title}::sent-{sentence_id}"
                ref = {
                    "source_id": source_id,
                    "title": str(title),
                    "sentence_id": sentence_id,
                    "message_index": sentence_id,
                    "char_start": start,
                    "char_end": start + len(text),
                }
                source_refs.append(ref)
                sentence_index[(str(title), sentence_id)] = {
                    "source_id": source_id,
                    "memory_id": memory_id,
                    "char_start": start,
                    "char_end": start + len(text),
                    "kind": "supporting",
                    "provenance": "upstream",
                }
            memories.append(
                memory(
                    memory_id,
                    "\n".join(blocks),
                    metadata={
                        "title": str(title),
                        "paragraph_index": paragraph_index,
                        "source_refs": source_refs,
                    },
                )
            )
        raw_supporting = row.get("supporting_facts", [])
        if isinstance(raw_supporting, dict):
            raw_supporting = list(
                zip(raw_supporting.get("title", []), raw_supporting.get("sent_id", []))
            )
        supporting_facts = [
            [str(title), int(sentence_id)] for title, sentence_id in raw_supporting
        ]
        evidence_refs = []
        for title, sentence_id in supporting_facts:
            exact = sentence_index.get((title, sentence_id))
            if exact is not None:
                evidence_refs.append(exact)
                continue
            memory_id = paragraph_index_by_title.get(title)
            if memory_id:
                evidence_refs.append(
                    {
                        "source_id": f"{title}::sent-{sentence_id}",
                        "memory_id": memory_id,
                        "kind": "supporting",
                        "provenance": "upstream_malformed",
                        "granularity": "paragraph",
                        "annotation_error": "sentence_id_out_of_range",
                    }
                )
        episodes.append(
            {
                "episode_id": f"hotpot:{question_id}",
                "memories": memories,
                "questions": [
                    question(
                        question_id,
                        str(row.get("question") or ""),
                        gold_answers=[str(row.get("answer") or "")],
                        category=str(row.get("type") or ""),
                        judge={"type": "hotpotqa_official"},
                        metadata={
                            "level": str(row.get("level") or ""),
                            "supporting_facts": supporting_facts,
                            "evidence_source_ids": [
                                f"{title}::sent-{sentence_id}"
                                for title, sentence_id in supporting_facts
                            ],
                            "evidence_refs": evidence_refs,
                        },
                    )
                ],
                "metadata": {"source_question_id": question_id},
            }
        )
    return dataset(
        "hotpotqa-source",
        episodes,
        source=OFFICIAL_SOURCES["hotpotqa-source"],
    )


def prepare_hotpotqa_shared(
    source: Path,
    *,
    question_count: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Pack native HotpotQA questions into one shared corpus.

    The source is the already-normalized ``hotpotqa-source.json``.  We retain
    every context paragraph for each selected question (including official
    distractors), deduplicate byte-identical paragraphs, and remap supporting
    evidence to the shared memory IDs.  One episode is intentional: it is the
    minimum possible corpus count for the requested 300-query general suite.
    """

    value = load_dataset(source)
    candidates = [
        episode
        for episode in value.get("episodes", [])
        if episode.get("questions") and episode.get("memories")
    ]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:question_count]
    if len(selected) != question_count:
        raise ValueError(
            f"hotpotqa-shared needs {question_count} questions, found {len(selected)}"
        )

    shared_memories: list[dict[str, Any]] = []
    text_to_memory_id: dict[str, str] = {}
    questions: list[dict[str, Any]] = []
    for source_episode in selected:
        memory_id_map: dict[str, str] = {}
        for source_memory in source_episode.get("memories", []):
            text = str(source_memory.get("text") or "")
            shared_id = text_to_memory_id.get(text)
            if shared_id is None:
                shared_id = f"hotpotqa-general:paragraph-{len(shared_memories):05d}"
                text_to_memory_id[text] = shared_id
                shared_memory = copy.deepcopy(source_memory)
                shared_memory["id"] = shared_id
                metadata = dict(shared_memory.get("metadata") or {})
                metadata["source"] = "hotpotqa-source"
                shared_memory["metadata"] = metadata
                shared_memories.append(shared_memory)
            memory_id_map[str(source_memory.get("id") or "")] = shared_id

        source_question = copy.deepcopy(source_episode["questions"][0])
        metadata = dict(source_question.get("metadata") or {})
        remapped_refs = []
        for ref in metadata.get("evidence_refs", []):
            source_memory_id = str(ref.get("memory_id") or "")
            if source_memory_id not in memory_id_map:
                raise ValueError(
                    f"missing HotpotQA evidence memory {source_memory_id!r}"
                )
            remapped_refs.append(
                {
                    **ref,
                    "memory_id": memory_id_map[source_memory_id],
                    "provenance": "hotpotqa_general_shared_remap",
                }
            )
        metadata.update(
            {
                "evidence_refs": remapped_refs,
                "source_episode_id": str(source_episode.get("episode_id") or ""),
                "source_question_id": str(source_question.get("idx") or ""),
            }
        )
        source_question["metadata"] = metadata
        source_question["judge"] = {
            "type": "hotpotqa_llm",
            "diagnostic": "hotpotqa_official",
        }
        questions.append(source_question)

    result = dataset(
        "hotpotqa-shared",
        [
            {
                "episode_id": "hotpotqa-general-shared-300",
                "memories": shared_memories,
                "questions": questions,
                "metadata": {
                    "packing": "single_shared_corpus",
                    "question_seed": seed,
                    "source_questions": question_count,
                },
            }
        ],
        source=OFFICIAL_SOURCES["hotpotqa-shared"],
    )
    result["status"] = "native_300_single_shared_corpus"
    result["packing"] = {
        "question_count": len(questions),
        "episode_count": 1,
        "source_paragraph_count": sum(
            len(episode.get("memories", [])) for episode in selected
        ),
        "deduplicated_paragraph_count": len(shared_memories),
        "seed": seed,
    }
    return result


def prepare_ama(source: Path) -> dict[str, Any]:
    episodes = []
    for row in iter_jsonl(source):
        episode_id = str(row["episode_id"])
        memories = []
        for step in row.get("trajectory", []):
            turn = step.get("turn_idx", len(memories))
            memories.append(
                memory(
                    f"{episode_id}:step-{turn}",
                    f"Step {turn}\nAction: {step.get('action', '')}\nObservation: {step.get('observation', '')}",
                    metadata={"turn_idx": turn},
                )
            )
        questions = []
        for qa_index, qa in enumerate(row.get("qa_pairs", [])):
            idx = str(qa.get("question_uuid") or f"ama:{episode_id}#q{qa_index:04d}")
            questions.append(
                question(
                    idx,
                    qa["question"],
                    gold_answers=[str(qa.get("answer", ""))],
                    category=str(qa.get("type", "")),
                    judge={"type": "ama_official"},
                    metadata={},
                )
            )
        episodes.append(
            {
                "episode_id": episode_id,
                "memories": memories,
                "questions": questions,
                "metadata": {
                    key: row.get(key)
                    for key in ("task", "task_type", "domain", "success")
                },
            }
        )
    return dataset("ama", episodes, source=OFFICIAL_SOURCES["ama"])


def prepare_memora(source_root: Path) -> dict[str, Any]:
    episodes = []
    for timeline in ("weekly", "monthly", "quarterly"):
        timeline_dir = source_root / timeline
        if not timeline_dir.exists():
            continue
        for persona_dir in sorted(path for path in timeline_dir.iterdir() if path.is_dir()):
            persona = persona_dir.name
            question_path = persona_dir / f"evaluation_questions_{persona}.json"
            conversation_dir = persona_dir / "conversations"
            if not question_path.exists() or not conversation_dir.exists():
                continue
            memories = []
            for conversation_path in sorted(conversation_dir.glob("session_*.json")):
                row = load_json(conversation_path)
                session_id = row.get("session_id", conversation_path.stem)
                rendered, refs = _text_messages_with_refs(row.get("conversation", []))
                memories.append(
                    memory(
                        f"{timeline}:{persona}:session-{session_id}",
                        rendered,
                        created_at=str(row.get("date", "")),
                        metadata={
                            "session_id": session_id,
                            "message_ends": [r["char_end"] for r in refs],
                            "session_type": row.get("session_type", ""),
                            "operation": row.get("operation"),
                            "operation_details": row.get("operation_details", {}),
                        },
                    )
                )
            payload = load_json(question_path)
            questions = []
            for task, task_questions in payload.get("questions", {}).items():
                for item in task_questions:
                    idx = f"{timeline}:{persona}:{item['question_id']}"
                    questions.append(
                        question(
                            idx,
                            item["question"],
                            category=task,
                            judge={
                                "type": "memora_official",
                                "evaluation_questions": item.get("evaluation", {}).get(
                                    "evaluation_questions", []
                                ),
                            },
                            metadata={"question_date": item.get("question_date", "")},
                        )
                    )
            episodes.append(
                {
                    "episode_id": f"{timeline}:{persona}",
                    "memories": memories,
                    "questions": questions,
                    "metadata": {"timeline": timeline, "persona": persona},
                }
            )
    return dataset("memora", episodes, source=OFFICIAL_SOURCES["memora"])


def _message_content(message: dict[str, Any]) -> str:
    return str(message.get("content", message.get("text", message.get("message", ""))))


def _system_prompt(messages: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        _message_content(item) for item in messages if item.get("role") == "system"
    )


def _turn_memories(
    episode_id: str,
    messages: list[dict[str, Any]],
    *,
    appended_context: tuple[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Preserve non-system turn boundaries and source metadata losslessly."""

    result = []
    for turn_index, item in enumerate(messages):
        if item.get("role") == "system":
            continue
        metadata = {key: value for key, value in item.items() if key != "content"}
        metadata["turn_index"] = turn_index
        result.append(
            memory(
                f"{episode_id}:turn-{turn_index}",
                _text_messages([item]),
                created_at=str(
                    item.get("created_at", item.get("timestamp", item.get("date", "")))
                ),
                metadata=metadata,
            )
        )
    if appended_context is not None:
        context_text, context_metadata = appended_context
        result.append(
            memory(
                f"{episode_id}:context",
                context_text,
                metadata={"part": "context", **context_metadata},
            )
        )
    return result


def _split_terminal_task(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str, tuple[str, dict[str, Any]] | None] | None:
    """Separate the terminal task without guessing an undocumented boundary."""

    if not messages:
        return None
    terminal = messages[-1]
    terminal_text = _message_content(terminal)
    if CL_TASK_DELIMITER in terminal_text:
        # A small number of official Life single-turn rows start with a stray
        # delimiter and contain the real context/task boundary near the end.
        # The rightmost delimiter is therefore the only lossless split point.
        context_text, task_text = terminal_text.rsplit(CL_TASK_DELIMITER, 1)
        return (
            messages[:-1],
            task_text.strip(),
            (
                context_text,
                {
                    "role": terminal.get("role", "user"),
                    "turn_index": len(messages) - 1,
                },
            ),
        )
    if len(messages) < 2:
        return None
    # CL-bench's two-message form combines context and task in the final user
    # message without a boundary marker. It cannot be adapted losslessly.
    non_system = [item for item in messages[:-1] if item.get("role") != "system"]
    if not non_system:
        return None
    return messages[:-1], terminal_text.strip(), None


def _validate_no_retrieval_leakage(
    episode_id: str,
    memories: list[dict[str, Any]],
    question_text: str,
) -> None:
    normalized = question_text.strip()
    if CL_TASK_DELIMITER in normalized:
        raise ValueError(f"{episode_id}: task delimiter remains in question")
    if len(normalized) < 32:
        return
    for item in memories:
        if normalized in str(item.get("text") or ""):
            raise ValueError(f"{episode_id}: question is embedded in retrieval memory")


def _prepare_cl_family_row(
    *,
    benchmark: str,
    row_index: int,
    row: dict[str, Any],
    episode_prefix: str,
    reasoning_effort: str,
) -> dict[str, Any] | None:
    messages = row.get("messages", [])
    if not isinstance(messages, list) or not all(isinstance(item, dict) for item in messages):
        raise TypeError(f"{benchmark}:{row_index}: messages must be a list of objects")
    split = _split_terminal_task(messages)
    if split is None:
        return None
    prior_messages, question_text, appended_context = split
    source_metadata = row.get("metadata", {})
    task_id = str(
        source_metadata.get("task_id") or row.get("idx") or f"{benchmark}:{row_index}"
    )
    episode_id = f"{episode_prefix}:{task_id}"
    memories = _turn_memories(
        episode_id,
        prior_messages,
        appended_context=appended_context,
    )
    if not memories:
        raise ValueError(f"{episode_id}: task has no retrievable context")
    _validate_no_retrieval_leakage(episode_id, memories, question_text)
    category = str(source_metadata.get("context_category", ""))
    subcategory = str(
        source_metadata.get("context_subcategory", source_metadata.get("sub_category", ""))
    )
    return {
        "episode_id": episode_id,
        "memories": memories,
        "questions": [
            question(
                task_id,
                question_text,
                category=category,
                judge={
                    "type": "clbench_official",
                    "rubrics": row.get("rubrics", []),
                    "reasoning_effort": reasoning_effort,
                },
                metadata={
                    "system_prompt": _system_prompt(messages),
                    "subcategory": subcategory,
                    "source_message_count": len(messages),
                },
            )
        ],
        "metadata": {
            "task_id": task_id,
            "context_id": str(source_metadata.get("context_id") or task_id),
            "context_category": category,
            "context_subcategory": subcategory,
            "retrieval_adaptation": True,
        },
    }


def prepare_clbench(source: Path) -> dict[str, Any]:
    episodes = []
    skipped_unsplittable = 0
    for row_index, row in enumerate(iter_jsonl(source)):
        episode = _prepare_cl_family_row(
            benchmark="clbench",
            row_index=row_index,
            row=row,
            episode_prefix="cl",
            reasoning_effort="low",
        )
        if episode is None:
            skipped_unsplittable += 1
            continue
        episodes.append(episode)
    value = dataset("clbench", episodes, source=OFFICIAL_SOURCES["clbench"])
    value["adaptation"] = {
        "protocol": "retrieval-adapted",
        "one_episode_per_task": True,
        "skipped_unsplittable_single_turn": skipped_unsplittable,
    }
    return value


def prepare_clbench_life(source: Path) -> dict[str, Any]:
    episodes = []
    for row_index, row in enumerate(iter_jsonl(source)):
        episode = _prepare_cl_family_row(
            benchmark="clbench-life",
            row_index=row_index,
            row=row,
            episode_prefix="cl-life",
            reasoning_effort="high",
        )
        if episode is None:
            raise ValueError(
                f"clbench-life:{row_index}: single-turn sample is missing {CL_TASK_DELIMITER}"
            )
        episodes.append(episode)
    value = dataset(
        "clbench-life", episodes, source=OFFICIAL_SOURCES["clbench-life"]
    )
    value["adaptation"] = {
        "protocol": "retrieval-adapted",
        "one_episode_per_task": True,
        "single_turn_delimiter": CL_TASK_DELIMITER,
    }
    return value


def _beam_questions(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        raw = ast.literal_eval(raw)
    if not isinstance(raw, dict):
        raise TypeError("BEAM probing_questions must be a mapping")
    return raw


def prepare_beam(source: Path) -> dict[str, Any]:
    rows = load_json(source)
    if isinstance(rows, dict) and "data" in rows:
        rows = rows["data"]
    episodes = []
    for row_index, row in enumerate(rows):
        chat_size = str(row.get("chat_size") or "100K")
        episode_id = f"beam:{chat_size}:{row.get('conversation_id', row_index)}"
        memories = []
        for batch_index, batch in enumerate(row.get("chat", [])):
            messages = batch if isinstance(batch, list) else batch.get("messages", [])
            # Some releases wrap each message pair one level deeper.
            if messages and isinstance(messages[0], list):
                flat = []
                for pair in messages:
                    if len(pair) == 2 and all(isinstance(value, str) for value in pair):
                        flat.extend(({"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}))
                    else:
                        flat.extend(pair)
                messages = flat
            # BEAM dates a whole batch on its first user turn.
            anchor = messages[0].get("time_anchor") if messages else None
            created_at = datetime.strptime(anchor, "%B-%d-%Y").date().isoformat() if anchor else ""
            rendered, refs = _text_messages_with_refs(messages)
            memories.append(
                memory(
                    f"{episode_id}:batch-{batch_index}",
                    rendered,
                    created_at=created_at,
                    metadata={
                        "batch_index": batch_index,
                        "time_anchor": anchor,
                        "message_ends": [r["char_end"] for r in refs],
                    },
                )
            )
        questions = []
        for category, items in _beam_questions(row.get("probing_questions", {})).items():
            for item_index, item in enumerate(items):
                idx = str(item.get("id") or f"{episode_id}:{category}:{item_index}")
                answer_value = item.get(
                    "answer", item.get("reference_answer", item.get("ideal_response", ""))
                )
                answers = answer_value if isinstance(answer_value, list) else [answer_value]
                rubrics = item.get("rubric_nuggets", item.get("rubrics", item.get("rubric", [])))
                if isinstance(rubrics, str):
                    rubrics = [rubrics]
                questions.append(
                    question(
                        idx,
                        item.get("question", ""),
                        gold_answers=[str(value) for value in answers if str(value)],
                        category=str(category),
                        judge={"type": "beam_official", "rubrics": rubrics},
                        metadata={},
                    )
                )
        seed = row.get("conversation_seed", {})
        episodes.append(
            {
                "episode_id": episode_id,
                "memories": memories,
                "questions": questions,
                "metadata": {"chat_size": chat_size, "category": seed.get("category", "")},
            }
        )
    return dataset("beam", episodes, source=OFFICIAL_SOURCES["beam"])


def build_all(
    *,
    raw_root: Path = DATA_ROOT / "raw",
    output_root: Path = DATA_ROOT,
    clean_raw: bool = False,
    benchmarks: set[str] | None = None,
) -> dict[str, Any]:
    builders: dict[str, tuple[Any, Path]] = {
        "longmemeval": (
            prepare_longmemeval,
            raw_root / "longmemeval/longmemeval_s_cleaned.json",
        ),
        "locomo-refined": (
            lambda path: prepare_locomo(path, benchmark="locomo-refined"),
            raw_root / "locomo-refined/locomo_refined.json",
        ),
        "clbench": (prepare_clbench, raw_root / "clbench/CL-bench.jsonl"),
        "clbench-life": (
            prepare_clbench_life,
            raw_root / "clbench-life/CL-bench-Life.jsonl",
        ),
        "beam": (prepare_beam, raw_root / "beam/beam.json"),
        "ama": (prepare_ama, raw_root / "ama/open_end_qa_set.jsonl"),
        "memora": (prepare_memora, raw_root / "memora"),
        "hotpotqa-source": (
            prepare_hotpotqa_source,
            raw_root / "hotpotqa-source/validation.parquet",
        ),
        "hotpotqa-shared": (
            prepare_hotpotqa_shared,
            output_root / "hotpotqa-source.json",
        ),
    }
    manifest_path = output_root / "manifest.json"
    if benchmarks and manifest_path.exists():
        manifest = load_json(manifest_path)
        manifest.setdefault("datasets", {})
        manifest.setdefault("missing", [])
        manifest["missing"] = [
            item
            for item in manifest["missing"]
            if str(item.get("benchmark") or "") not in benchmarks
        ]
    else:
        manifest = {"datasets": {}, "missing": []}
    for benchmark, (builder, source) in builders.items():
        if benchmarks and benchmark not in benchmarks:
            continue
        target = output_root / f"{benchmark}.json"
        if not source.exists():
            if target.exists():
                value = load_dataset(target)
                counts = validate_dataset(value, benchmark)
                manifest["datasets"][benchmark] = {
                    "path": str(target),
                    **counts,
                    "reused_normalized": True,
                }
                if value.get("adaptation"):
                    manifest["datasets"][benchmark]["adaptation"] = value[
                        "adaptation"
                    ]
            else:
                manifest["missing"].append(
                    {"benchmark": benchmark, "path": str(source)}
                )
            continue
        value = builder(source)
        counts = validate_dataset(value, benchmark)
        dump_json(target, value)
        manifest["datasets"][benchmark] = {"path": str(target), **counts}
        if value.get("adaptation"):
            manifest["datasets"][benchmark]["adaptation"] = value["adaptation"]
        if clean_raw and source.is_relative_to(raw_root):
            source.unlink()
    dump_json(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Normalize official corpora into bench/data/*.json")
    parser.add_argument("--raw-root", type=Path, default=DATA_ROOT / "raw")
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=tuple(OFFICIAL_SOURCES),
        help="rebuild only this benchmark (repeatable)",
    )
    parser.add_argument(
        "--clean-raw",
        action="store_true",
        help="remove downloaded raw JSON after its normalized JSON is validated",
    )
    args = parser.parse_args(argv)
    manifest = build_all(
        raw_root=args.raw_root,
        output_root=args.output_root,
        clean_raw=args.clean_raw,
        benchmarks=set(args.benchmark) if args.benchmark else None,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
