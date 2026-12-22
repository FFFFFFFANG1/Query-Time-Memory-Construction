"""Participant adapters that expose baseline memory systems on the bench API.

Each adapter is a standalone HTTP server speaking the bench `/add` + `/search`
contract and reporting ingest/search LLM usage. Retrieval-only adapters return
memories; agent adapters (MemR3, DCI) also return `answer` so the harness does
not generate a second response. Adapters run inside the baseline's own uv
virtualenv where one exists, so this package must stay import-light.
"""
