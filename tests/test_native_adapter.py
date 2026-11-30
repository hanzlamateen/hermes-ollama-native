"""Tests for the vendored Ollama native adapter's two translation patches:

  (A) reasoning replay in _to_ollama_messages: OpenAI `reasoning_content` /
      `reasoning` on assistant messages → Ollama-native `thinking` key.
  (B) cached-token usage in _usage_from: `prompt_eval_cached_count` →
      usage.prompt_tokens_details.cached_tokens.
plus integration via build_ollama_request and neighbour regressions
(assistant tool_calls reshape, tool-role tool_name).

Self-contained: stdlib + the imported module only. No network, no file writes.
The owner's bar: every test must FAIL if its mapping line is deleted, zeroed,
or bypassed — so assertions check EXACT output dicts/attributes, never merely
"no exception".
"""

import importlib.util
import os
import unittest

_REPO_OR_PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ADAPTER_CANDIDATES = (
    # Vendored-into-a-plugin layout: tests/ sits beside native_adapter.py.
    os.path.join(_REPO_OR_PLUGIN_ROOT, "native_adapter.py"),
    # Upstream repo layout: src/hermes_ollama_native/adapter.py.
    os.path.join(_REPO_OR_PLUGIN_ROOT, "src", "hermes_ollama_native", "adapter.py"),
)
_ADAPTER_PATH = next(p for p in _ADAPTER_CANDIDATES if os.path.isfile(p))

_spec = importlib.util.spec_from_file_location(
    "hermes_native_adapter_test_target", _ADAPTER_PATH
)
na = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(na)


class TestReasoningReplay(unittest.TestCase):
    """(A) _to_ollama_messages: assistant reasoning → native `thinking` key."""

    def test_reasoning_content_maps_to_thinking_exact(self):
        # Breaks if the `om["thinking"] = thinking` line is deleted or the
        # carrier lookup (`msg.get("reasoning_content")`) is removed: the
        # exact-dict assertion would then see no `thinking` key.
        out = na._to_ollama_messages(
            [{"role": "assistant", "content": "answer", "reasoning_content": "step 1; step 2"}]
        )
        self.assertEqual(
            out,
            [{"role": "assistant", "content": "answer", "thinking": "step 1; step 2"}],
        )

    def test_reasoning_fallback_carrier_maps_to_thinking_exact(self):
        # Breaks if the `or msg.get("reasoning")` fallback half of the lookup
        # is deleted: no `thinking` key would appear for a `reasoning`-only
        # assistant message.
        out = na._to_ollama_messages(
            [{"role": "assistant", "content": "answer", "reasoning": "trace via fallback"}]
        )
        self.assertEqual(
            out,
            [{"role": "assistant", "content": "answer", "thinking": "trace via fallback"}],
        )

    def test_both_carriers_reasoning_content_wins(self):
        # Breaks if the precedence is flipped (`reasoning or reasoning_content`)
        # or the `or` chain is replaced by a bare `msg.get("reasoning")`.
        out = na._to_ollama_messages(
            [
                {
                    "role": "assistant",
                    "content": "answer",
                    "reasoning_content": "primary trace",
                    "reasoning": "secondary trace",
                }
            ]
        )
        self.assertEqual(
            out,
            [{"role": "assistant", "content": "answer", "thinking": "primary trace"}],
        )

    def test_empty_reasoning_content_falls_back_to_real_reasoning(self):
        # Hermes sends pad strings: an EMPTY reasoning_content must not shadow
        # a real `reasoning` trace. Breaks if the `or` chain is replaced by a
        # bare `msg.get("reasoning_content")` (pad would zero the carrier).
        out = na._to_ollama_messages(
            [
                {
                    "role": "assistant",
                    "content": "answer",
                    "reasoning_content": "",
                    "reasoning": "real trace",
                }
            ]
        )
        self.assertEqual(
            out,
            [{"role": "assistant", "content": "answer", "thinking": "real trace"}],
        )

    def test_empty_reasoning_content_only_omits_thinking(self):
        # Breaks if the `thinking.strip()` guard is dropped (a '' carrier
        # would emit thinking="") or if the mapping over-emits on falsy input.
        out = na._to_ollama_messages(
            [{"role": "assistant", "content": "answer", "reasoning_content": ""}]
        )
        self.assertEqual(out, [{"role": "assistant", "content": "answer"}])

    def test_whitespace_reasoning_content_omits_thinking(self):
        # Breaks if the guard is `if isinstance(thinking, str)` without
        # `.strip()`: a Hermes pad like "  " would be replayed as thinking.
        out = na._to_ollama_messages(
            [{"role": "assistant", "content": "answer", "reasoning_content": "   "}]
        )
        self.assertEqual(out, [{"role": "assistant", "content": "answer"}])

    def test_whitespace_reasoning_carrier_omits_thinking(self):
        # Same guard exercised through the `reasoning` fallback carrier.
        out = na._to_ollama_messages(
            [{"role": "assistant", "content": "answer", "reasoning": "\t \n"}]
        )
        self.assertEqual(out, [{"role": "assistant", "content": "answer"}])

    def test_none_reasoning_carrier_omits_thinking(self):
        # Breaks if the isinstance(str) check is deleted: a None carrier would
        # either crash or emit thinking=None (falsy-guard would also catch
        # thinking=None here, but the exact dict still pins no `thinking` key).
        out = na._to_ollama_messages(
            [{"role": "assistant", "content": "answer", "reasoning_content": None}]
        )
        self.assertEqual(out, [{"role": "assistant", "content": "answer"}])

    def test_user_reasoning_content_leaks_no_thinking(self):
        # Breaks if the `if role == "assistant":` gate is deleted/loosened:
        # a user message carrying reasoning_content would gain a thinking key.
        out = na._to_ollama_messages(
            [{"role": "user", "content": "q?", "reasoning_content": "leak"}]
        )
        self.assertEqual(out, [{"role": "user", "content": "q?"}])

    def test_system_reasoning_content_leaks_no_thinking(self):
        out = na._to_ollama_messages(
            [{"role": "system", "content": "be brief", "reasoning_content": "leak"}]
        )
        self.assertEqual(out, [{"role": "system", "content": "be brief"}])

    def test_tool_role_reasoning_content_leaks_no_thinking(self):
        out = na._to_ollama_messages(
            [
                {
                    "role": "tool",
                    "content": "42",
                    "name": "get_time",
                    "tool_call_id": "c1",
                    "reasoning_content": "leak",
                }
            ]
        )
        self.assertEqual(
            out,
            [{"role": "tool", "content": "42", "tool_name": "get_time"}],
        )

    def test_plain_assistant_base_shape_no_thinking(self):
        # The mapping block must leave the untouched path untouched: an
        # assistant message with no carriers yields EXACTLY {role, content}.
        out = na._to_ollama_messages([{"role": "assistant", "content": "answer"}])
        self.assertEqual(out, [{"role": "assistant", "content": "answer"}])
        self.assertEqual(set(out[0].keys()), {"role", "content"})

    def test_plain_user_base_shape_role_content_only(self):
        # Base shape neighbour: every returned message is at minimum
        # {'role', 'content'} with role/content pass-through intact.
        out = na._to_ollama_messages([{"role": "user", "content": "hi"}])
        self.assertEqual(out, [{"role": "user", "content": "hi"}])

    def test_assistant_tool_calls_plus_reasoning_coexist(self):
        # The reasoning mapping was INSERTED inside the assistant tool_calls
        # block — both must survive on the same message without clobbering.
        out = na._to_ollama_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "planning trace",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": '{"tz": 1}',
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(
            out,
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "get_time", "arguments": {"tz": 1}}}
                    ],
                    "thinking": "planning trace",
                }
            ],
        )


class TestCachedTokenUsage(unittest.TestCase):
    """(B) _usage_from: prompt_eval_cached_count → cached_tokens."""

    def test_usage_full_mapping_with_cached_tokens(self):
        # Breaks if the cached-token line is deleted/zeroed: cached_tokens
        # would be 0 instead of 7. Exact attribute assertions on all fields.
        u = na._usage_from(
            {
                "prompt_eval_count": 100,
                "eval_count": 23,
                "prompt_eval_cached_count": 7,
            }
        )
        self.assertEqual(u.prompt_tokens, 100)
        self.assertEqual(u.completion_tokens, 23)
        self.assertEqual(u.total_tokens, 123)
        self.assertEqual(u.prompt_tokens_details.cached_tokens, 7)

    def test_usage_missing_cached_count_defaults_to_zero(self):
        # Breaks if `payload.get("prompt_eval_cached_count") or 0` raises or
        # defaults to something else on a missing key.
        u = na._usage_from({"prompt_eval_count": 50, "eval_count": 5})
        self.assertEqual(u.prompt_tokens, 50)
        self.assertEqual(u.completion_tokens, 5)
        self.assertEqual(u.total_tokens, 55)
        self.assertEqual(u.prompt_tokens_details.cached_tokens, 0)

    def test_usage_empty_payload_all_zero(self):
        # Breaks if any of the `or 0` fallbacks is removed ({} lookup would
        # crash) or if totals aren't computed from the zeroed parts.
        u = na._usage_from({})
        self.assertEqual(u.prompt_tokens, 0)
        self.assertEqual(u.completion_tokens, 0)
        self.assertEqual(u.total_tokens, 0)
        self.assertEqual(u.prompt_tokens_details.cached_tokens, 0)

    def test_usage_total_is_sum_not_echo(self):
        # total_tokens must be COMPUTED (P+C), not copied from a field or
        # hardcoded — trips if the sum is replaced by either operand.
        u = na._usage_from(
            {"prompt_eval_count": 11, "eval_count": 4, "prompt_eval_cached_count": 2}
        )
        self.assertEqual(u.total_tokens, 15)


class TestBuildRequestIntegration(unittest.TestCase):
    """(C) build_ollama_request end-to-end: thinking replay survives assembly."""

    def test_build_request_replays_thinking_tools_and_passthrough(self):
        # Breaks if build_ollama_request stops delegating messages to
        # _to_ollama_messages (thinking would vanish), or if model/stream/tools
        # stops passing through into the native payload.
        payload = na.build_ollama_request(
            model="qwen3",
            messages=[
                {"role": "user", "content": "what time is it?"},
                {
                    "role": "assistant",
                    "content": "checking",
                    "reasoning_content": "I should call the clock tool",
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "x", "parameters": {}},
                }
            ],
            stream=True,
        )
        self.assertEqual(payload["model"], "qwen3")
        self.assertIs(payload["stream"], True)
        self.assertEqual(
            payload["messages"][1],
            {
                "role": "assistant",
                "content": "checking",
                "thinking": "I should call the clock tool",
            },
        )
        self.assertEqual(payload["tools"][0]["type"], "function")
        self.assertEqual(payload["tools"][0]["function"]["name"], "x")

    def test_build_request_without_tools_omits_tools_key(self):
        # Neighbour: the tools filter must not inject an empty tools list.
        payload = na.build_ollama_request(
            model="m", messages=[{"role": "user", "content": "hi"}], tools=None
        )
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hi"}])


class TestNeighbourRegressions(unittest.TestCase):
    """(D) The assistant tool_calls block the thinking mapping was inserted into."""

    def test_tool_calls_arguments_string_parsed_to_object_exact(self):
        # Breaks if the json.loads reshape is deleted (arguments stays a
        # JSON string) or if the id/type/tool_call_id are kept: exact-list
        # assertion pins the whole shape.
        out = na._to_ollama_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": '{"tz": 1}',
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(
            out,
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "get_time", "arguments": {"tz": 1}}}
                    ],
                }
            ],
        )

    def test_tool_calls_multiple_calls_reshape_all(self):
        out = na._to_ollama_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "a", "arguments": '{"x": "y"}'},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "b", "arguments": "{}"},
                        },
                    ],
                }
            ]
        )
        self.assertEqual(
            out[0]["tool_calls"],
            [
                {"function": {"name": "a", "arguments": {"x": "y"}}},
                {"function": {"name": "b", "arguments": {}}},
            ],
        )

    def test_tool_role_name_becomes_tool_name_and_id_dropped(self):
        # Breaks if the `name → tool_name` mapping is deleted or if
        # tool_call_id starts leaking into the native message.
        out = na._to_ollama_messages(
            [
                {
                    "role": "tool",
                    "content": "12:30",
                    "name": "get_time",
                    "tool_call_id": "c1",
                }
            ]
        )
        self.assertEqual(
            out, [{"role": "tool", "content": "12:30", "tool_name": "get_time"}]
        )

    def test_tool_role_tool_name_carrier_used_when_name_absent(self):
        out = na._to_ollama_messages(
            [{"role": "tool", "content": "ok", "tool_name": "fallback_name"}]
        )
        self.assertEqual(
            out, [{"role": "tool", "content": "ok", "tool_name": "fallback_name"}]
        )

    def test_tool_calls_on_non_assistant_role_ignored(self):
        # tool_calls handling is assistant-gated; a user message carrying
        # tool_calls must not grow a tool_calls key (and per A, no thinking).
        out = na._to_ollama_messages(
            [
                {
                    "role": "user",
                    "content": "hi",
                    "tool_calls": [
                        {"function": {"name": "n", "arguments": "{}"}}
                    ],
                }
            ]
        )
        self.assertEqual(out, [{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()
