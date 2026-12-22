from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from memseeker.src.llm import FailoverChat


class FailoverChatTests(unittest.TestCase):
    def test_rate_limit_is_retried_without_dropping_prediction(self) -> None:
        error = RuntimeError("429 AccountRateLimitExceeded")
        expected = SimpleNamespace(choices=[])
        create = Mock(side_effect=[error, expected])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with (
            patch("memseeker.src.llm.OpenAI", return_value=client),
            patch("memseeker.src.llm.time.sleep") as sleep,
            patch("memseeker.src.llm.random.uniform", return_value=0.0),
        ):
            chat = FailoverChat(
                model="deepseek-v4-flash",
                base_url="https://example.invalid/v1",
                api_key="test",
            )
            result = chat.chat_completions_create(messages=[])

        self.assertIs(result, expected)
        self.assertEqual(create.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_account_quota_wait_does_not_exhaust_rate_limit_retries(self) -> None:
        error = RuntimeError("429 AccountQuotaExceeded")
        expected = SimpleNamespace(choices=[])
        create = Mock(side_effect=[error, error, expected])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with (
            patch("memseeker.src.llm.OpenAI", return_value=client),
            patch("memseeker.src.llm.time.sleep") as sleep,
            patch("memseeker.src.llm.random.uniform", return_value=0.0),
        ):
            chat = FailoverChat(
                model="deepseek-v4-flash",
                base_url="https://example.invalid/v1",
                api_key="test",
            )
            result = chat.chat_completions_create(messages=[])

        self.assertIs(result, expected)
        self.assertEqual(create.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list], [60.0, 60.0]
        )


if __name__ == "__main__":
    unittest.main()
