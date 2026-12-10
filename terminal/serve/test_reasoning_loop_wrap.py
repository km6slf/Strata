"""CPU-only regression for reasoning_loop_recovery "wrap": python -m unittest serve.test_reasoning_loop_wrap.

Seen with Qwen4-35B-A3B over OpenCode (a browsing agent comparing 36V chargers): the thinking became "Hmm. Hmm. OK."
over and over, ran into the thinking budget, and after the wrap-up the answer went on with the same words until
max_tokens (8,192), so the client got thousands of "Hmm" and no answer.  "recover" needs Strata's effort sentence in
the system prompt, which a client's own prompt (OpenCode's) does not have, and "stop" leaves no answer.
"""
import random
import threading
import unittest

from serve.server import ByteTokenizer, MockEngine, Service, reasoning_repeat_coverage
from serve.server_parts.base import LOOP_ANSWER_COVERAGE, LOOP_WRAP_MIN_WORDS


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


def hmm_loop(n, seed=1):
    """The loop as it was written: a few short pieces in no fixed order."""
    rnd = random.Random(seed)
    return " ".join(rnd.choice(["Hmm.", "Hmm, hmm.", "OK.", "Hmm. OK.", "Hmm."]) for _ in range(n))


def varied(n, seed=2):
    rnd = random.Random(seed)
    words = ("charger battery 36V LFP reviews price amp rating output voltage cells pack seller warranty stars "
             "cheaper option compare fan cooling plug waterproof aluminum").split()
    return " ".join(rnd.choice(words) for _ in range(n)) + ". "


class LoopWrap(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        # a client's own system prompt: no Strata effort sentence, so "recover" could not run
        self.ids = self.tok.encode('<|im_start|>system\nYou are a browsing assistant.<|im_end|>\n'
                                   '<|im_start|>user\nFind a good 36V charger<|im_end|>\n'
                                   '<|im_start|>assistant\n<think>\n', parse_special=True)

    def run_with(self, scripts, mode="wrap", max_new=40000):
        engine = RecordingEngine(self.tok, scripts)
        service = Service(engine, self.tok, None)
        service.answer_room = False
        service.reasoning_loop_recovery = mode
        events = list(service.run(self.ids, True, [], max_new, {}, threading.Event()))
        answer = "".join(x.text or "" for k, x in events if k == "event" and x.kind == "content")
        return engine, events, answer

    def test_the_measure_sees_the_loop_after_a_short_thinking(self):
        self.assertEqual(reasoning_repeat_coverage(hmm_loop(300)), 0)                  # under 2,000 words: not looked at
        self.assertGreater(reasoning_repeat_coverage(hmm_loop(300), LOOP_WRAP_MIN_WORDS), .9)
        self.assertLess(reasoning_repeat_coverage(varied(700), LOOP_WRAP_MIN_WORDS), .05)

    def test_a_looping_thinking_is_wrapped_up_and_the_model_answers(self):
        engine, events, answer = self.run_with([varied(300) + hmm_loop(6000), "The XT60 one at $45.\n"])
        self.assertEqual(len(engine.calls), 2)                    # the loop's pass, then the answer after the wrap-up
        self.assertIn("</think>", self.tok.decode(engine.calls[1]))
        self.assertIn("The XT60 one at $45.", answer)
        self.assertEqual(events[-1][1]["finish"], "stop")
        self.assertLess(events[-1][1]["completion_tokens"], 15000)   # the loop's 6,000 pieces were not all written

    def test_a_looping_answer_ends_as_length(self):
        engine, events, answer = self.run_with([varied(200) + "\n</think>\n\nHere is what I found. " + hmm_loop(5000)])
        self.assertEqual(events[-1][1]["finish"], "length")
        self.assertLess(len(answer), len(hmm_loop(5000)) // 2)

    def test_a_long_table_is_not_a_loop(self):
        rows = "".join(f"| Charger {i} | {36 + i % 7}V | ${20 + i * 3} | {3 + i % 2}.{i % 10} stars |\n" for i in range(400))
        answer_in = "| Name | Volts | Price | Rating |\n|---|---|---|---|\n" + rows
        self.assertLess(reasoning_repeat_coverage(answer_in, LOOP_WRAP_MIN_WORDS), LOOP_ANSWER_COVERAGE)
        engine, events, answer = self.run_with([varied(200) + "\n</think>\n\n" + answer_in])
        self.assertEqual(events[-1][1]["finish"], "stop")
        self.assertIn("Charger 399", answer)

    def test_other_modes_are_unchanged(self):
        # off: the loop runs on (to the end of the script here); the answer is not watched
        engine, events, _ = self.run_with([varied(200) + "\n</think>\n\nFound it. " + hmm_loop(3000)], mode=False)
        self.assertEqual(events[-1][1]["finish"], "stop")


if __name__ == "__main__":
    unittest.main()
