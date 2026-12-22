import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench.adapters import provider_fallback
from bench.adapters.runtime import meter_chat_completions
from bench.adapters.service import ConcurrencyGate, UsageMeter
from bench.adapters.simplemem_server import honor_thinking_config


def response(reason, tokens):
    usage = SimpleNamespace(
        prompt_tokens=tokens,
        completion_tokens=0,
        total_tokens=tokens,
        model_dump=lambda: {"total_tokens": tokens},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=reason)],
        usage=usage,
        model_dump=lambda: {"finish_reason": reason},
    )


class ProviderFallbackTests(unittest.TestCase):
    def test_success_never_routes(self):
        original = response("stop", 3)
        with patch.object(provider_fallback, "_client") as factory:
            self.assertIs(
                provider_fallback.complete(
                    original,
                    {},
                    meter=UsageMeter(),
                    gate=ConcurrencyGate(1),
                    primary_base="https://example.test",
                ),
                original,
            )
            factory.assert_not_called()

    def test_filter_routes_same_model_meters_both_and_preserves_disabled_thinking(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            base = "https://ark.volces.com/v1/"
            config.write_text(
                json.dumps(
                    {
                        "primary_base": base,
                        "primary_model": "flash",
                        "model": "deepseek/flash",
                        "base_url": "https://other.test/v1",
                        "credentials_file": "unused",
                        "api_key_name": "unused",
                        "journal_dir": str(root / "journal"),
                    }
                )
            )
            primary = SimpleNamespace(
                base_url=base,
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=Mock(return_value=response("content_filter", 2))
                    )
                ),
            )
            alternate_create = Mock(return_value=response("stop", 7))
            alternate = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=alternate_create)
                )
            )
            meter = UsageMeter()
            meter_chat_completions(
                primary,
                meter=meter,
                gate=ConcurrencyGate(1),
                routing_context={"episode_id": "e"},
            )
            honor_thinking_config(primary, enabled=False, base_url=base)
            with patch.dict(
                "os.environ", {"REVISIT_PROVIDER_FALLBACK": str(config)}
            ), patch.object(provider_fallback, "_client", return_value=alternate):
                primary.chat.completions.create(
                    model="flash", messages=[{"role": "user", "content": "source"}]
                )
            self.assertEqual(meter.n_llm_calls, 2)
            self.assertEqual(meter.total_tokens, 9)
            request = alternate_create.call_args.kwargs
            self.assertEqual(request["model"], "deepseek/flash")
            self.assertEqual(request["extra_body"], {"reasoning": {"enabled": False}})
            event = json.loads((root / "journal/routes.jsonl").read_text())
            self.assertEqual(event["context"]["episode_id"], "e")
            self.assertEqual(event["finish_reason"], "stop")

    def test_unmatched_model_keeps_original_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.json"
            config.write_text(
                json.dumps(
                    {"primary_model": "flash", "primary_base": "https://example.test"}
                )
            )
            original = response("content_filter", 0)
            with patch.dict(
                "os.environ", {"REVISIT_PROVIDER_FALLBACK": str(config)}
            ), patch.object(provider_fallback, "_client") as factory:
                self.assertIs(
                    provider_fallback.complete(
                        original,
                        {"model": "other"},
                        meter=UsageMeter(),
                        gate=ConcurrencyGate(1),
                        primary_base="https://example.test",
                    ),
                    original,
                )
                factory.assert_not_called()
