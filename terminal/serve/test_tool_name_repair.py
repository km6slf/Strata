"""A slip of a letter or two in a declared tool's name runs that tool; no model or GPU required.

Seen with Qwen4-35B-A3B over OpenCode: the model wrote `<function=nobrowser_tabs>` for the declared `nanobrowser_tabs`,
the call went back as text, and the turn ended with nothing run; in the next turn it copied its own spelling.
"""
import os
import unittest
from unittest import mock

from serve.frontend import OutputParser, near_tool_name

NAMES = ["nanobrowser_tabs", "nanobrowser_find", "nanobrowser_read", "read"]
TOOLS = [{"name": n, "parameters": {"properties": {"action": {"type": "string"}, "url": {"type": "string"}}}}
         for n in NAMES]
SLIP = ("I'll search for ESP32-C5 modules on Amazon.<tool_call>\n<function=nobrowser_tabs>\n<parameter=action>\nopen\n"
        "</parameter>\n<parameter=url>\nhttps://www.amazon.com\n</parameter>\n</function>\n</tool_call>")


def run(tools, text, step=7):
    parser = OutputParser(thinking=False, tools=tools, declared_only=True)
    events = []
    for i in range(0, len(text), step):
        events += parser.feed(text[i:i + step])
    events += parser.finish("stop")
    return parser, [e.call for e in events if e.kind == "tool_call"]


class NearToolName(unittest.TestCase):
    def test_the_one_close_declared_name(self):
        schemas = dict.fromkeys(NAMES)
        self.assertEqual(near_tool_name("nobrowser_tabs", schemas), "nanobrowser_tabs")
        self.assertEqual(near_tool_name("nanobrowsr_read", schemas), "nanobrowser_read")

    def test_no_guess_when_unclear(self):
        schemas = dict.fromkeys(NAMES)
        for name in ("nobrowser_ta",       # half written: the last part must match exactly
                     "nanobrowser_list",   # another action
                     "browser_tabs",       # four letters off
                     "foo_tabs", "read_file", "tabs", "mcp__flies__read_file"):
            self.assertIsNone(near_tool_name(name, schemas), name)
        # two declared names fit: neither is guessed
        self.assertIsNone(near_tool_name("nanobrowser_tabs", dict.fromkeys(["nanobrowserx_tabs", "nanobrowsery_tabs"])))

    def test_the_setting_turns_it_off(self):
        with mock.patch.dict(os.environ, {"STRATA_TOOL_NAME_REPAIR": "0"}):
            self.assertIsNone(near_tool_name("nobrowser_tabs", dict.fromkeys(NAMES)))


class Parser(unittest.TestCase):
    def test_the_slip_is_a_call_of_the_declared_tool(self):
        parser, calls = run(TOOLS, SLIP)
        self.assertEqual([c.name for c in calls], ["nanobrowser_tabs"])
        self.assertEqual(calls[0].arguments, {"action": "open", "url": "https://www.amazon.com"})
        self.assertEqual(parser.unread, 0)

    def test_a_name_nothing_is_close_to_stays_text(self):
        parser, calls = run([{"name": "other_tool"}], SLIP)
        self.assertEqual(calls, [])
        self.assertEqual((parser.unread, parser.unread_names), (1, ["nobrowser_tabs"]))


if __name__ == "__main__":
    unittest.main()
