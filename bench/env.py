from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BENCH_ENV = Path(__file__).resolve().parent / ".env"
BENCH_ENV_EXAMPLE = Path(__file__).resolve().parent / ".env.example"


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def first_nonempty(*values: str | None) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def env_flag(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ChatEndpoint:
    model: str
    api_key: str
    base_url: str


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    local: bool
    model_path: str
    api_key: str
    base_url: str


@dataclass(frozen=True)
class BenchEnv:
    judge: ChatEndpoint
    agent: ChatEndpoint
    embedding: EmbeddingConfig
    path: Path
    values: dict[str, str]


def _endpoint(
    values: dict[str, str],
    *,
    model_keys: tuple[str, ...],
    key_keys: tuple[str, ...],
    base_keys: tuple[str, ...],
) -> ChatEndpoint:
    return ChatEndpoint(
        model=first_nonempty(*(values.get(key) for key in model_keys)),
        api_key=first_nonempty(*(values.get(key) for key in key_keys)),
        base_url=first_nonempty(*(values.get(key) for key in base_keys)),
    )


def load_bench_env(path: Path = BENCH_ENV) -> BenchEnv:
    values = load_env_file(path)
    return BenchEnv(
        judge=_endpoint(
            values,
            model_keys=("JUDGE_LLM", "JUDGE_MODEL_ENDPOINT"),
            key_keys=("JUDGE_API_KEY", "API_KEY"),
            base_keys=("JUDGE_LLM_BASE", "LLM_BASE", "API_BASE"),
        ),
        agent=_endpoint(
            values,
            model_keys=("MEM_AGENT_LLM", "ANSWER_MODEL", "LLM_MODEL"),
            key_keys=("MEM_API_KEY", "ANSWER_API_KEY", "LLM_API_KEY"),
            base_keys=("MEM_LLM_BASE", "ANSWER_API_BASE", "LLM_BASE_URL"),
        ),
        embedding=EmbeddingConfig(
            model=first_nonempty(values.get("EMBEDDING_MODEL")) or "bge-m3",
            local=env_flag(values.get("EMBEDDING_LOCAL")),
            model_path=first_nonempty(values.get("EMBEDDING_MODEL_PATH")),
            api_key=first_nonempty(values.get("EMBEDDING_API_KEY")),
            base_url=first_nonempty(
                values.get("EMBEDDING_BASE"),
                values.get("EMBEDDING_BASE_URLS"),
                values.get("EMBEDDING_BASE_URL"),
            ),
        ),
        path=path,
        values=values,
    )


def require_endpoint(
    endpoint: ChatEndpoint,
    *,
    path: Path,
    required: tuple[tuple[str, str], ...],
) -> ChatEndpoint:
    missing = [name for name, value in required if not value]
    if missing:
        raise RuntimeError(
            f"{path} must define non-empty {', '.join(missing)} "
            f"(see {BENCH_ENV_EXAMPLE.name})"
        )
    return endpoint


def require_judge_endpoint(path: Path = BENCH_ENV) -> ChatEndpoint:
    loaded = load_bench_env(path)
    return require_endpoint(
        loaded.judge,
        path=path,
        required=(
            ("JUDGE_LLM", loaded.judge.model),
            ("JUDGE_API_KEY", loaded.judge.api_key),
            ("JUDGE_LLM_BASE", loaded.judge.base_url),
        ),
    )


def require_agent_endpoint(path: Path = BENCH_ENV) -> ChatEndpoint:
    loaded = load_bench_env(path)
    return require_endpoint(
        loaded.agent,
        path=path,
        required=(
            ("MEM_AGENT_LLM", loaded.agent.model),
            ("MEM_API_KEY", loaded.agent.api_key),
            ("MEM_LLM_BASE", loaded.agent.base_url),
        ),
    )


def default_env_path(repo: Path) -> Path:
    if BENCH_ENV.exists():
        return BENCH_ENV
    return repo / ".env"
