# -*- coding: utf-8 -*-
"""OpenCode 上游强制要求 ``x-opencode-session``。

缺这个头，opencode.ai 会直接回 ``400 MissingSessionID``，整轮对话从头错到尾。
DSH 的 openai-completions 通道既不传 session 头也不传 prompt_cache_key，
所以路由器必须自己派生一个「整段会话稳定」的键。
"""
import unittest

import router


class FakeRequest:
    def __init__(self, headers=None):
        self.headers = headers or {}


OPENCODE = {"name": "opencode", "base_url": "https://opencode.ai/zen/go/v1", "wire_api": "responses"}

# 贴近 DSH 真实载荷：用户提问 + 每轮都会重新注入的运行上下文
DSH_BODY = {
    "model": "opencode/deepseek-v4.1-flash",
    "stream": True,
    "messages": [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful AI assistant."}]},
        {"role": "user", "content": "做一个双人对战的 2D 小游戏，保存为 20261207.html"},
        {"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nCurrent working directory: \"D:\\\\work\\\\demo\".\n</system-reminder>"}]},
        {"role": "user", "content": "Time sampled while preparing turn 1, step 1: 2026-12-07T22:24:22+08:00[Asia/Shanghai]"},
    ],
}


class OpenCodeSessionHeaderTests(unittest.TestCase):
    def setUp(self):
        self.headers = {}

    def test_derives_a_session_header_when_the_client_sends_nothing(self):
        router._apply_opencode_session_header(self.headers, OPENCODE, FakeRequest(), DSH_BODY)

        self.assertTrue(self.headers["x-opencode-session"].startswith("lr-session-"))

    def test_derived_id_is_stable_across_follow_up_turns(self):
        """第二轮多了助手回复、工具结果和新的时间上下文，会话键必须保持不变。"""
        first = router._opencode_session_id(FakeRequest(), DSH_BODY)
        second = router._opencode_session_id(FakeRequest(), {
            **DSH_BODY,
            "messages": DSH_BODY["messages"] + [
                {"role": "assistant", "content": "好的"},
                {"role": "tool", "content": "done"},
                {"role": "user", "content": "Time sampled while preparing turn 2, step 1: 2026-12-07T22:31:00+08:00[Asia/Shanghai]"},
                {"role": "user", "content": "继续"},
            ],
        })

        self.assertEqual(first, second)

    def test_different_conversations_get_different_ids(self):
        other = {
            **DSH_BODY,
            "messages": [
                DSH_BODY["messages"][0],
                {"role": "user", "content": "完全不同的另一个任务"},
            ],
        }

        self.assertNotEqual(
            router._opencode_session_id(FakeRequest(), DSH_BODY),
            router._opencode_session_id(FakeRequest(), other),
        )

    def test_explicit_client_ids_win(self):
        self.assertEqual(
            router._opencode_session_id(FakeRequest({"session-id": "sess-1"}), DSH_BODY),
            "sess-1",
        )
        self.assertEqual(
            router._opencode_session_id(FakeRequest({"x-session-affinity": "aff-1"}), DSH_BODY),
            "aff-1",
        )
        # prompt_cache_key 本身就是会话级缓存键，优先于派生值
        self.assertEqual(
            router._opencode_session_id(FakeRequest(), {**DSH_BODY, "prompt_cache_key": "cache-9"}),
            "cache-9",
        )

    def test_client_header_is_forwarded_to_opencode(self):
        router._apply_opencode_session_header(
            self.headers, OPENCODE, FakeRequest({"x-opencode-session": "given"}), DSH_BODY
        )

        self.assertEqual(self.headers["x-opencode-session"], "given")

    def test_other_suppliers_do_not_get_the_header(self):
        router._apply_opencode_session_header(
            self.headers, {"name": "pixel", "base_url": "https://api.ai-pixel.online"}, FakeRequest(), DSH_BODY
        )

        self.assertNotIn("x-opencode-session", self.headers)

    def test_injected_context_only_conversation_still_gets_an_id(self):
        """只剩运行上下文（例如标题生成）也不能空手去上游。"""
        body = {
            "model": "opencode/deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "<system-reminder>only context</system-reminder>"}],
        }

        value = router._opencode_session_id(FakeRequest(), body)

        self.assertTrue(value and value.startswith("lr-session-"))


if __name__ == "__main__":
    unittest.main()
