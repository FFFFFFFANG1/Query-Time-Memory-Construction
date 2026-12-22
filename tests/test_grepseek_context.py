import unittest
from bench.adapters.grepseek_server import create_with_context_room


class ContextRoomTests(unittest.TestCase):
    def test_native_no_answer_remains_in_denominator_and_cost(self):
        from bench.metrics import collect_run_metrics

        result = collect_run_metrics(
            [
                {"prediction": "[NO_ANSWER]", "n_llm_calls": 3, "total_tokens": 600},
                {"prediction": "Paris", "n_llm_calls": 1, "total_tokens": 200},
            ]
        )
        self.assertEqual(result["n_total"], 2)
        self.assertEqual(result["n_answered"], 1)
        self.assertEqual(result["mean_total_tokens"], 400)

    def test_vllm_clamp_leaves_template_margin_and_preserves_messages(self):
        calls = []

        class Overflow(Exception):
            status_code = 400

        def create(**request):
            calls.append(request)
            if len(calls) == 1:
                raise Overflow(
                    "You passed 14337 input tokens; context length is only 16384"
                )
            return "ok"

        messages = [{"role": "user", "content": "question"}]
        self.assertEqual(
            create_with_context_room(create, messages=messages, max_tokens=2048), "ok"
        )
        self.assertEqual(calls[1]["max_tokens"], 1919)
        self.assertIs(calls[1]["messages"], messages)

    def test_unrelated_api_failure_is_not_hidden(self):
        error = RuntimeError("connection lost")

        def create(**request):
            raise error

        with self.assertRaises(RuntimeError) as result:
            create_with_context_room(create, max_tokens=2048)
        self.assertIs(result.exception, error)
