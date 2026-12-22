from __future__ import annotations

import argparse
import sys

from . import (
    download,
    evidence,
    prepare,
    revisit,
    revisit_generate,
    revisit_suite,
    runner,
    sampling,
)


def main() -> None:
    commands = (
        "download",
        "prepare",
        "evidence-audit",
        "revisit",
        "revisit-generate",
        "revisit-merge",
        "revisit-repair-evidence",
        "revisit-build",
        "sample",
        "answer",
        "evaluate",
        "report",
    )
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(prog="python -m bench")
        parser.add_argument("command", choices=commands)
        parser.print_help()
        return
    command, rest = sys.argv[1], sys.argv[2:]
    if command not in commands:
        raise SystemExit(f"unknown command {command!r}; choose from {', '.join(commands)}")
    if command == "download":
        download.main(rest)
    elif command == "prepare":
        prepare.main(rest)
    elif command == "evidence-audit":
        evidence.main(rest)
    elif command == "revisit":
        revisit.main(rest)
    elif command == "revisit-generate":
        revisit_generate.main(rest)
    elif command == "revisit-merge":
        revisit_generate.merge_main(rest)
    elif command == "revisit-repair-evidence":
        revisit_generate.repair_main(rest)
    elif command == "revisit-build":
        revisit_suite.main(rest)
    elif command == "sample":
        sampling.main(rest)
    else:
        runner.main([command, *rest])


if __name__ == "__main__":
    main()
