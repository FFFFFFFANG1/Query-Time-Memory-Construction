"""Show a real BM25 hit and the surrounding messages without an API key."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from .chunking import TURN_CHUNK_CONFIG, chunk_documents
from .corpus import load_corpus_docs
from .tools import ToolRuntime, render_tool_body
from .workspace import default_workspace_dir


def demo(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    corpus = [
        {
            "id": "planning",
            "messages": [
                {"role": "Mia", "content": "Meet at the north entrance at 8:30."},
                {"role": "Leo", "content": "For the lighthouse tour?"},
                {"role": "Mia", "content": "Yes, bring a raincoat."},
            ],
        },
        {
            "id": "dinner",
            "messages": [
                {"role": "Leo", "content": "Dinner is at seven."},
            ],
        },
    ]
    (directory / "corpus.jsonl").write_text("".join(json.dumps(row) + "\n" for row in corpus))
    docs = chunk_documents(load_corpus_docs(directory), config=TURN_CHUNK_CONFIG)
    runtime = ToolRuntime(directory, docs, search_mode="bm25")
    result = runtime.execute_controller_search(query="lighthouse", topk=1)
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Also ask the configured agent to answer (uses the API)",
    )
    parser.add_argument("--env", type=Path)
    args = parser.parse_args()
    directory = default_workspace_dir() / "demo"
    result = demo(directory / "corpus")
    question = "Where and when do we meet for the lighthouse tour? What should I bring?"
    print(question)
    print(render_tool_body(result))
    if args.answer:
        from .run import main as run

        source = directory / "questions.jsonl"
        source.write_text(
            json.dumps(dict(id="demo", question=question, corpus_dir=str(directory / "corpus")))
            + "\n"
        )

        output = Path(mkdtemp(dir=directory, prefix="run-"))
        run(
            [
                "--input",
                str(source),
                "--out_dir",
                str(output),
                "--search-mode",
                "bm25",
                "--speculative-retrieval",
                "--max-iter",
                "30",
                "--reasoning-effort",
                "low",
                *(["--env", str(args.env)] if args.env else []),
            ]
        )
        print(json.loads((output / "predictions.jsonl").read_text())["prediction"])


if __name__ == "__main__":
    main()
