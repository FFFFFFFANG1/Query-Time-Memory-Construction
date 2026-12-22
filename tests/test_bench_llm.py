from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench.llm import ChatModel


class ChatModelTests(unittest.TestCase):
    def test_rate_limit_is_retried_inside_same_completion(self) -> None:
        error = RuntimeError("429 AccountRateLimitExceeded")
        response = SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        )
        create = Mock(side_effect=[error, response])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with (
            patch("bench.llm.OpenAI", return_value=client),
            patch("bench.llm.time.sleep") as sleep,
            patch("bench.llm.random.uniform", return_value=0.0),
        ):
            model = ChatModel(model="deepseek-v4-pro", api_key="test")
            result = model.complete(prompt="judge")

        self.assertEqual(result, "ok")
        self.assertEqual(create.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_rate_limit_retry_budget_is_bounded(self) -> None:
        error = RuntimeError("429 AccountRateLimitExceeded")
        create = Mock(side_effect=error)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with (
            patch("bench.llm.OpenAI", return_value=client),
            patch("bench.llm.time.sleep") as sleep,
            patch("bench.llm.random.uniform", return_value=0.0),
        ):
            model = ChatModel(
                model="deepseek-v4-pro",
                api_key="test",
                max_rate_limit_retries=2,
            )
            with self.assertRaisesRegex(RuntimeError, "429"):
                model.complete(prompt="judge")

        self.assertEqual(create.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
