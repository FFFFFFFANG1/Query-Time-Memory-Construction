from __future__ import annotations

from typing import Any

# Evaluation prompt provenance:
# - ACCURACY_PROMPT: AML public pipeline, commit 5761ed58502d24153115cbdc010e44957,
#   data/{locomo-refined,longmemeval-s}/pipeline.py.
# - BEAM_RUBRIC: AML's batched adaptation of BEAM src/prompts.py at upstream
#   commit 3e12035532eb85768f1a7cd779832b650c4b2ef9.
# - CLBENCH_JUDGE: AML data/clbench/pipeline.py at the AML commit above.
# - AMA_JUDGE: AMA-Bench utils/evaluation_metrics.py compute_llm_as_judge.
# - MEMORA_*: Memora evals/model_eval/model_based_evaluator.py ModelEvaluator.
# - HOTPOTQA_JUDGE: project-defined semantic-answer adaptation of ACCURACY_PROMPT;
#   official normalized EM/F1 is retained as a diagnostic metric.


OPEN_ENDED_ANSWER = """You are asked to answer a question based on retrieved memories.

Use only the memories below. Prefer direct evidence, handle updates by using the latest supported state, preserve names and temporal granularity, and include every required list item. Keep the final answer concise.

<memories>
{memories}
</memories>

Question: {question}
Answer with the shortest correct phrase or sentence. No preamble:"""

CL_FAMILY_ANSWER = """{system_prompt}

<context>
The following memories from previous conversations may provide additional context:

{memories}
</context>

<task>
Answer the question below thoroughly and completely.
- Cover every aspect asked in the question.
- Follow all formatting and style rules defined above.
- Do not truncate the response.
</task>

{question}"""

ACCURACY_PROMPT = """Your task is to label an answer as ’CORRECT’ or ’WRONG’ given:
(1) a question,
(2) a gold (ground truth) answer,
(3) a generated answer.

Core principle — Inclusion + Non-contradiction
- Be GENEROUS: if the generated answer clearly includes the gold’s key content (or a clear paraphrase of the same content) and does not contradict it, mark CORRECT — even if extra details are added.
- Mark WRONG only when the generated answer does not include the gold’s content, changes it, or contradicts it.

TIME (strict granularity; relative form equivalence; no calendar math)
- Granularity must match exactly: HOUR↔HOUR, DAY↔DAY, MONTH↔MONTH, YEAR↔YEAR.
  Do not answer a gold at a different time unit — even if the numeric value overlaps. Do not answer a month-level gold with a specific day, nor a year with a specific month/day/hour, etc.
  (e.g., gold = "July 26, 2019" [DAY]; generated = "2019-07-26 08:09:17" [includes Second] → WRONG)
- Do NOT convert relative ↔ absolute. If the gold uses a relative time expression, the generated answer must also use a relative form.
- Treat harmless modifiers in relative forms (e.g., “the/last/previous/just prior”) as equivalent when both the anchor date and the time unit are the same.

Lists of DISTINCT facts:
- If the gold answer lists multiple distinct facts, the generated answer must cover all of them.
- Extra non-contradictory items generally count as WRONG.
    - Example: gold = A, B, C ; gen = A, B, C → CORRECT
    - Example: gold = A, B, C ; gen = A, B, C, D → WRONG
- Exception: If a gold element is elaborated or split into finer details in the generated answer, it is still considered CORRECT.

Preference/Benefit Questions:
- If gold lists multiple reasons/aspects, the generated answer only needs any one without contradiction.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label":

```json
{{
    "label": "CORRECT" or "WRONG"
}}
```"""

HOTPOTQA_JUDGE = """You are grading a concise multi-hop question-answering response.

Inputs:
- Question: {question}
- Reference answer: {gold_answer}
- Predicted answer: {generated_answer}

Judge whether the predicted answer is semantically equivalent to the reference
answer in the context of the question.

Rules:
- Accept aliases, abbreviations, paraphrases, and harmless explanatory text.
- For yes/no questions, the polarity must match exactly.
- Named entities, numbers, dates, and comparison direction must be factually
  consistent with the reference.
- Extra text is acceptable only when it does not contradict or replace the
  reference answer.
- Do not require the prediction to reproduce supporting facts or reasoning when
  the requested answer is concise.
- Mark WRONG if the prediction is missing, ambiguous, answers a different
  relation, or contradicts the reference.

Return JSON only:
{{"label": "CORRECT"}} or {{"label": "WRONG"}}"""


QUERY_DEDUP_JUDGE = """You are checking whether two benchmark questions are
semantic duplicates.

Question A: {question_a}
Expected answer A: {answer_a}

Question B: {question_b}
Expected answer B: {answer_b}

Label them DUPLICATE only when they ask for the same information and a correct
answer to one would answer the other, apart from wording or harmless answer
formatting. Also label them DUPLICATE when they have the same answer and use the
same distinguishing relation or evidence, but one merely adds redundant
qualifiers or restates the relation more narrowly or broadly. Label them
DISTINCT only when the changed relation, direction, entity, attribute,
comparison, temporal scope, or answer creates a materially different information
need. Sharing only a topic, entities, phrasing template, or supporting evidence
is not sufficient for DUPLICATE.

Return JSON only:
{{"label": "DUPLICATE" or "DISTINCT", "reason": "brief explanation"}}"""

AMA_JUDGE = """You are an expert evaluator. You will be given a question, a reference answer, and a predicted answer.
Your task is to determine if the predicted answer is correct based on:
1. Factual correctness compared to the reference
2. Completeness of the answer
3. Relevance to the question

{context}

Question: {question}

Reference Answer: {gold_answer}

Predicted Answer: {generated_answer}

Is the predicted answer correct? Respond with ONLY "yes" or "no". Do not include any thinking process, explanation, or additional text.

Answer:<think></think>"""

MEMORA_SYSTEM = """You are an expert evaluator assessing AI assistant responses. Your task is to answer a YES/NO evaluation question about a given response.

You must provide your answer in the following JSON format:
{{
    "answer": "yes" or "no",
    "confidence": 0.0 to 1.0,
    "explanation": "Brief explanation of your reasoning"
}}

Be objective and thorough in your evaluation."""

MEMORA_USER = """Please evaluate the following AI response against the evaluation question.

AI RESPONSE TO EVALUATE:
{generated_answer}

EVALUATION QUESTION:
{evaluation_question}
{context}

Provide your evaluation in JSON format with answer (yes/no), confidence (0.0-1.0), and explanation."""

BEAM_RUBRIC = """Evaluate every indexed RUBRIC CRITERION independently. Apply the complete protocol below separately to each criterion; do not let one criterion affect another.

You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## EVALUATION INPUTS
- QUESTION (what the user asked): {question}
- RUBRIC CRITERION (what to check):
{rubrics}
- RESPONSE TO EVALUATE: {generated_answer}

## EVALUATION RUBRIC:
The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate.

**IMPORTANT**: Pay careful attention to whether the rubric specifies positive requirements or negative constraints.

## RESPONSIVENESS REQUIREMENT (anchored to the QUESTION)
A compliant response must be on-topic with respect to the QUESTION and attempt to answer it.
- If the response does not address the QUESTION, score 0.0 and stop.
- For negative constraints, both must hold: the response is responsive and the prohibited element is absent.

## SEMANTIC TOLERANCE RULES
Judge by meaning, not exact wording. Accept paraphrases and synonyms. Ignore case, punctuation, and whitespace. Treat numerically equivalent numbers, currencies, and dates as equal.

## STYLE NEUTRALITY
Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format or structure.

## SCORING SCALE
- 1.0: complete compliance.
- 0.5: partial compliance.
- 0.0: no compliance.

Parse compound statements, check every required element, assign a score, and provide reasoning.

## OUTPUT FORMAT
Return one independent evaluation for every indexed rubric criterion in JSON:
{{
  "scores": [
    {{"index": 0, "score": 1.0, "reason": "detailed justification"}}
  ]
}}
Include every index exactly once. Each score must be 1.0, 0.5, or 0.0.
ONLY output the json object."""

CLBENCH_JUDGE = """Starting now, you are a rigorous instruction-following grading teacher. Your task is to accurately grade and score student answers based on the 【Rubrics】.

Grading Criteria
This is a strict, all-or-nothing grading system. The final score is binary.
To receive a score of 1, the student's answer must perfectly satisfy every single requirement listed in the 【Rubrics】.
If even one requirement is not fully met, the final score will be 0.
Grading Process
Step 1: Analyze the Standard Answer
List all explicit requirements in the 【Rubrics】 item by item (including format, content, quantity, order, etc.). Identify implicit requirements and define specific evaluation criteria.
Step 2: Check Each Requirement Against the Student's Answer
For every requirement, verify one by one whether the student's answer fully satisfies it.
Step 3: Self-Reflection
Check completeness, strictness, consistency, and objectivity before giving the final score.

【Rubrics】:
{rubrics}
【Student Response】:
{generated_answer}

Please strictly output ONLY the following JSON format (do not output any other content):
{{
  "Grading Rationale": "detailed rationale",
  "List of Requirement Satisfaction Status": ["yes", "no"],
  "Overall Score": 0 or 1
}}"""


def render_answer_prompt(benchmark: str, item: dict[str, Any], memories: list[dict[str, Any]]) -> str:
    memory_text = "\n\n".join(
        f"[{value.get('created_at', '')}] {value.get('text', '')}".strip()
        for value in memories
    ) or "(no memories)"
    if benchmark in {"clbench", "clbench-life"}:
        return CL_FAMILY_ANSWER.format(
            system_prompt=item.get("metadata", {}).get("system_prompt", ""),
            memories=memory_text,
            question=item["question"],
        )
    return OPEN_ENDED_ANSWER.format(memories=memory_text, question=item["question"])


def gold_text(item: dict[str, Any]) -> str:
    answers = item.get("gold_answers", [])
    # LoCoMo-Refined uses a list of alternative complete answers, not a list of
    # facts that must all be present. Its first public candidate is canonical.
    return str(answers[0]) if answers else ""
