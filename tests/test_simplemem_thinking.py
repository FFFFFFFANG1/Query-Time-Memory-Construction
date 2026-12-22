from types import SimpleNamespace
import unittest
from bench.adapters.simplemem_server import honor_thinking_config


class ThinkingConfigTests(unittest.TestCase):
    def test_explicit_native_flag_is_mapped_without_losing_other_options(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: kw))
        )
        honor_thinking_config(
            client,
            enabled=False,
            base_url="https://ark.cn-beijing.volces.com/api/coding/v3",
        )
        result = client.chat.completions.create(extra_body={"other": 1})
        self.assertEqual(
            result["extra_body"], {"other": 1, "thinking": {"type": "disabled"}}
        )

    def test_other_providers_are_unchanged(self):
        create = lambda **kw: kw
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        honor_thinking_config(client, enabled=False, base_url="https://example.test/v1")
        self.assertIs(client.chat.completions.create, create)
