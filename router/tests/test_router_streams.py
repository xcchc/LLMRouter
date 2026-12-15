import gzip
import json
import asyncio
import time
import unittest
from unittest.mock import patch

import httpx

import router


class GzipStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        payload = b'data: {"type":"response.completed"}\n\ndata: [DONE]\n\n'
        yield gzip.compress(payload)


class StaticStream(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class FakeRequest:
    headers = {}

    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


class HeaderRequest:
    def __init__(self, headers):
        self.headers = httpx.Headers(headers)


class RetryThenSuccessClient:
    send_count = 0

    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        type(self).send_count += 1
        if type(self).send_count < 3:
            return httpx.Response(
                500,
                request=request,
                json={"type": "Router.Unavailable"},
            )
        payload = (
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},'
            b'"finish_reason":"stop"}],"usage":{"prompt_tokens":1,'
            b'"completion_tokens":1,"total_tokens":2}}\n\n'
            b'data: [DONE]\n\n'
        )
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=StaticStream(payload),
        )

    async def aclose(self):
        pass


class RetryThenSuccess429Client:
    send_count = 0

    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        type(self).send_count += 1
        if type(self).send_count < 3:
            return httpx.Response(
                429,
                request=request,
                json={"error": {"message": "rate limited"}},
            )
        payload = (
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},'
            b'"finish_reason":"stop"}],"usage":{"prompt_tokens":1,'
            b'"completion_tokens":1,"total_tokens":2}}\n\n'
            b'data: [DONE]\n\n'
        )
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=StaticStream(payload),
        )

    async def aclose(self):
        pass


class IncompleteResponseClient:
    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        payload = (
            b'data: {"type":"response.incomplete","response":{'
            b'"status":"incomplete","usage":{"input_tokens":2,'
            b'"output_tokens":1,"total_tokens":3}}}\n\n'
            b'data: [DONE]\n\n'
        )
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=StaticStream(payload),
        )

    async def aclose(self):
        pass


class CaptureChatUsageClient:
    requests = []

    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        request = httpx.Request(method, url, **kwargs)
        type(self).requests.append(request)
        return request

    async def send(self, request, stream=False):
        payload = (
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},'
            b'"finish_reason":"stop"}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":100,'
            b'"completion_tokens":8,"total_tokens":108,'
            b'"cache_read_input_tokens":64}}\n\n'
            b'data: [DONE]\n\n'
        )
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=StaticStream(payload),
        )

    async def aclose(self):
        pass


class FailingResponsesStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"type":"response.created","response":{"status":"in_progress"}}\n\n'
        raise httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body "
            "(incomplete chunked read)"
        )


class FailingResponsesClient:
    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=FailingResponsesStream(),
        )

    async def aclose(self):
        pass


class MissingTerminalResponsesStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"type":"response.created","response":{"status":"in_progress"}}\n\n'
        yield b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'


class MissingTerminalResponsesClient:
    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=MissingTerminalResponsesStream(),
        )

    async def aclose(self):
        pass


class DeadToolCallResponsesStream(httpx.AsyncByteStream):
    """上游只开出工具调用就断流：没有参数，也没有 response.completed。"""

    async def __aiter__(self):
        yield (
            b'data: {"type":"response.output_item.added","item":{"id":"fc_1",'
            b'"type":"function_call","call_id":"call_1","name":"pwsh"}}\n\n'
        )


class DeadToolCallResponsesClient:
    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=DeadToolCallResponsesStream(),
        )

    async def aclose(self):
        pass


class DelayedChatStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
        await asyncio.sleep(0.12)
        yield (
            b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}'
            b'\n\n'
        )
        yield b"data: [DONE]\n\n"


class DelayedChatClient:
    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=DelayedChatStream(),
        )

    async def aclose(self):
        pass


class RouterStreamTests(unittest.IsolatedAsyncioTestCase):
    async def _relay_and_get_sent_chat_body(
        self,
        supplier,
        request_body,
        incoming_wire="chat",
        load_config_result=None,
    ):
        CaptureChatUsageClient.requests = []

        async def find_supplier(_cfg, _model):
            return supplier

        with (
            patch.object(router, "load_config", return_value=load_config_result or {}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", CaptureChatUsageClient),
            patch.object(router.stats, "record"),
        ):
            response = await router.relay(FakeRequest(request_body), incoming_wire)
            _ = b"".join([chunk async for chunk in response.body_iterator])

        return json.loads(CaptureChatUsageClient.requests[0].content)

    async def test_responses_to_chat_requests_usage_frame_and_records_alias(self):
        CaptureChatUsageClient.requests = []
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            }

        request = FakeRequest({
            "model": "z-ai/glm-5.3-flash",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", CaptureChatUsageClient),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        sent = json.loads(CaptureChatUsageClient.requests[0].content)
        self.assertEqual(sent["stream_options"], {"include_usage": True})
        self.assertIn(b'"type": "response.completed"', body)
        self.assertEqual(records[0]["input_tokens"], 100)
        self.assertEqual(records[0]["cached_tokens"], 64)
        self.assertEqual(records[0]["output_tokens"], 8)
        self.assertEqual(records[0]["total_tokens"], 108)

    async def test_qualified_model_name_is_forwarded_without_the_supplier_prefix(self):
        CaptureChatUsageClient.requests = []
        records = []
        supplier = {
            "name": "xkiro",
            "base_url": "https://api.xkiro.com/v1",
            "api_key": "test-key",
            "wire_api": "chat",
        }
        cfg = {"suppliers": [supplier], "model_map": {}, "model_blacklist": {}}

        request = FakeRequest({
            "model": "xkiro/z-ai/glm-5.3-flash",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value=cfg),
            patch.object(router.httpx, "AsyncClient", CaptureChatUsageClient),
            patch.object(router.stats, "record", side_effect=records.append),
            patch.dict(router._model_cache, {}, clear=True),
        ):
            response = await router.relay(request, "responses")
            _ = b"".join([chunk async for chunk in response.body_iterator])

        sent = json.loads(CaptureChatUsageClient.requests[0].content)
        # 上游只认模型名本身，供应商前缀不能发出去。
        self.assertEqual(sent["model"], "z-ai/glm-5.3-flash")
        # 统计按公开模型名 <供应商>/<模型名> 记账，价格表按同一个键匹配。
        self.assertEqual(records[0]["model"], "xkiro/z-ai/glm-5.3-flash")
        self.assertEqual(records[0]["supplier"], "xkiro")
        # 流式请求记录首字耗时，且不超过总耗时。
        self.assertIsNotNone(records[0]["first_token_ms"])
        self.assertLessEqual(records[0]["first_token_ms"], records[0]["duration_ms"])

    async def test_direct_responses_transport_error_becomes_response_failed(self):
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "pixel",
                "base_url": "https://ai-pixel.online",
                "api_key": "test-key",
                "wire_api": "responses",
            }

        request = FakeRequest({
            "model": "gpt-5.6-luna",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", FailingResponsesClient),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        self.assertIn(b'"type": "response.failed"', body)
        self.assertIn(b"upstream_stream_error", body)
        self.assertEqual(records[0]["status"], "error")
        self.assertIn("incomplete chunked read", records[0]["error"])

    async def test_direct_responses_without_completed_becomes_response_failed(self):
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "pixel",
                "base_url": "https://ai-pixel.online",
                "api_key": "test-key",
                "wire_api": "responses",
            }

        request = FakeRequest({
            "model": "gpt-5.6-luna",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", MissingTerminalResponsesClient),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        self.assertIn(b'"type": "response.failed"', body)
        self.assertEqual(records[0]["status"], "failed")
        self.assertIn("response.completed", records[0]["error"])

    async def test_chat_client_gets_an_error_instead_of_an_empty_tool_call(self):
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "mirageai",
                "base_url": "https://vip.hsnb.fun",
                "api_key": "test-key",
                "wire_api": "responses",
            }

        request = FakeRequest({
            "model": "gpt-6.3-astra",
            "messages": [{"role": "user", "content": "写个页面"}],
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", DeadToolCallResponsesClient),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "chat")
            body = b"".join([chunk async for chunk in response.body_iterator])

        # 空参数的 tool_calls 只能变成一次注定失败的工具执行，改成明确的错误帧。
        self.assertIn(b'"upstream_stream_error"', body)
        self.assertNotIn(b'"finish_reason": "tool_calls"', body)
        self.assertEqual(records[0]["status"], "error")

    async def test_missing_prompt_cache_key_is_derived_for_the_upstream(self):
        sent = await self._relay_and_get_sent_chat_body(
            {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            },
            {
                "model": "z-ai/glm-5.3-flash",
                "messages": [{"role": "user", "content": "写个页面"}],
                "stream": True,
            },
        )

        self.assertTrue(sent["prompt_cache_key"].startswith("lr-session-"))

    async def test_stream_emits_sse_heartbeats_during_upstream_silence(self):
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            }

        request = FakeRequest({
            "model": "z-ai/glm-5.3-flash",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", DelayedChatClient),
            patch.object(
                router,
                "SSE_HEARTBEAT_INTERVAL_SECONDS",
                0.05,
            ),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        self.assertIn(b": keep-alive", body)
        self.assertIn(b'"type": "response.completed"', body)
        self.assertEqual(records[0]["status"], "ok")

    async def test_chat_to_responses_relay_does_not_inject_model_effort(self):
        sent = await self._relay_and_get_sent_chat_body(
            {
                "name": "pixel",
                "base_url": "https://ai-pixel.online",
                "api_key": "test-key",
                "wire_api": "responses",
            },
            {
                "model": "gpt-6-astra",
                "messages": [{"role": "user", "content": "Say ok."}],
                "stream": True,
            },
            load_config_result={"model_reasoning_efforts": {"gpt-6-astra": "xhigh"}},
        )

        self.assertNotIn("reasoning", sent)

    async def test_xkiro_chat_normalizes_responses_reasoning_object(self):
        sent = await self._relay_and_get_sent_chat_body(
            {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            },
            {
                "model": "z-ai/glm-5.3-flash",
                "messages": [{"role": "user", "content": "Say ok."}],
                "reasoning": {"effort": "max"},
                "stream": True,
            },
        )

        self.assertEqual(sent["reasoning_effort"], "max")

    async def test_title_generation_uses_recent_session_model(self):
        models = []

        async def find_supplier(_cfg, model):
            models.append(model)
            return {
                "name": "pixel",
                "base_url": "https://ai-pixel.online",
                "api_key": "test-key",
                "wire_api": "responses",
            }

        request = FakeRequest({
            "model": "gpt-5.6-luna",
            "instructions": (
                "You are a helpful assistant. You will be presented with a user prompt"
            ),
            "input": "Fix login bug.",
            "stream": True,
        })
        previous = router._last_session_model
        router._last_session_model = "z-ai/glm-5.3-flash"
        try:
            with (
                patch.object(router, "load_config", return_value={}),
                patch.object(router, "find_supplier", new=find_supplier),
                patch.object(router.stats, "record"),
            ):
                await router.relay(request, "responses")
        finally:
            router._last_session_model = previous

        self.assertEqual(models, ["z-ai/glm-5.3-flash"])

    async def test_title_generation_in_input_uses_recent_session_model(self):
        models = []

        async def find_supplier(_cfg, model):
            models.append(model)
            return {
                "name": "pixel",
                "base_url": "https://ai-pixel.online",
                "api_key": "test-key",
                "wire_api": "responses",
            }

        request = FakeRequest({
            "model": "gpt-5.6-luna",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Session context."},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "You are a helpful assistant. You will be presented "
                                "with a user prompt, and your job is to provide a "
                                "short title for a task."
                            ),
                        },
                    ],
                },
            ],
            "stream": True,
        })
        previous = router._last_session_model
        router._last_session_model = "z-ai/glm-5.3-flash"
        try:
            with (
                patch.object(router, "load_config", return_value={}),
                patch.object(router, "find_supplier", new=find_supplier),
                patch.object(router.stats, "record"),
            ):
                await router.relay(request, "responses")
        finally:
            router._last_session_model = previous

        self.assertEqual(models, ["z-ai/glm-5.3-flash"])

    async def test_title_generation_forwards_session_model_to_upstream(self):
        CaptureChatUsageClient.requests = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            }

        request = FakeRequest({
            "model": "gpt-5.6-luna",
            "instructions": (
                "You are a helpful assistant. You will be presented with a user prompt"
            ),
            "input": "Fix login bug.",
            "stream": True,
        })
        previous = router._last_session_model
        router._last_session_model = "z-ai/glm-5.3-flash"
        try:
            with (
                patch.object(router, "load_config", return_value={}),
                patch.object(router, "find_supplier", new=find_supplier),
                patch.object(router.httpx, "AsyncClient", CaptureChatUsageClient),
                patch.object(router.stats, "record"),
            ):
                response = await router.relay(request, "responses")
                _ = b"".join([chunk async for chunk in response.body_iterator])
        finally:
            router._last_session_model = previous

        sent = json.loads(CaptureChatUsageClient.requests[0].content)
        self.assertEqual(sent["model"], "z-ai/glm-5.3-flash")

    async def test_transport_error_without_message_records_exception_name(self):
        class WriteError(Exception):
            """Simulates httpx.WriteError, whose str() can be empty."""

        class EmptyMessageErrorClient:
            def __init__(self, *args, **kwargs):
                pass

            def build_request(self, method, url, **kwargs):
                return httpx.Request(method, url, **kwargs)

            async def send(self, request, stream=False):
                raise WriteError()

            async def aclose(self):
                pass

        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            }

        request = FakeRequest({
            "model": "z-ai/glm-5.3-flash",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", EmptyMessageErrorClient),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            await router.relay(request, "responses")

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["status"], "error")
        self.assertEqual(records[0]["http_status"], 0)
        self.assertEqual(records[0]["error"], "WriteError")

    async def test_xkiro_chat_keeps_top_level_effort_from_responses_request(self):
        sent = await self._relay_and_get_sent_chat_body(
            {
                "name": "xkiro",
                "base_url": "https://api.xkiro.com/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            },
            {
                "model": "z-ai/glm-5.3-flash",
                "input": "Say ok.",
                "reasoning_effort": "max",
                "stream": True,
            },
            incoming_wire="responses",
        )

        self.assertEqual(sent["reasoning_effort"], "max")
        self.assertNotIn("reasoning", sent)

    async def test_non_xkiro_chat_reasoning_shape_is_left_unchanged(self):
        sent = await self._relay_and_get_sent_chat_body(
            {
                "name": "chat-provider",
                "base_url": "https://provider.example/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            },
            {
                "model": "chat-model",
                "messages": [{"role": "user", "content": "Say ok."}],
                "reasoning": {"effort": "max"},
                "stream": True,
            },
        )

        self.assertEqual(sent["reasoning"], {"effort": "max"})
        self.assertNotIn("reasoning_effort", sent)

    async def test_relay_retries_two_upstream_500s_before_streaming_success(self):
        RetryThenSuccessClient.send_count = 0
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "chat-provider",
                "base_url": "https://provider.example/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            }

        async def no_sleep(_seconds):
            pass

        request = FakeRequest({
            "model": "deepseek-v4-flash",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", RetryThenSuccessClient),
            patch.object(router.asyncio, "sleep", new=no_sleep),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        self.assertEqual(RetryThenSuccessClient.send_count, 3)
        self.assertIn(b'"type": "response.completed"', body)
        self.assertNotIn(b'"type": "response.failed"', body)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["retry_count"], 2)
        self.assertEqual(records[0]["http_status"], 200)

    async def test_relay_retries_two_upstream_429s_before_streaming_success(self):
        RetryThenSuccess429Client.send_count = 0
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "chat-provider",
                "base_url": "https://provider.example/v1",
                "api_key": "test-key",
                "wire_api": "chat",
            }

        async def no_sleep(_seconds):
            pass

        request = FakeRequest({
            "model": "responses-model",
            "input": "Say ok.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", RetryThenSuccess429Client),
            patch.object(router.asyncio, "sleep", new=no_sleep),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        self.assertEqual(RetryThenSuccess429Client.send_count, 3)
        self.assertIn(b'"type": "response.completed"', body)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["retry_count"], 2)
        self.assertEqual(records[0]["http_status"], 200)

    async def test_relay_records_incomplete_for_same_wire_sse(self):
        records = []

        async def find_supplier(_cfg, _model):
            return {
                "name": "responses-provider",
                "base_url": "https://provider.example/v1",
                "api_key": "test-key",
                "wire_api": "responses",
            }

        request = FakeRequest({
            "model": "responses-model",
            "input": "Say partial.",
            "stream": True,
        })
        with (
            patch.object(router, "load_config", return_value={}),
            patch.object(router, "find_supplier", new=find_supplier),
            patch.object(router.httpx, "AsyncClient", IncompleteResponseClient),
            patch.object(router.stats, "record", side_effect=records.append),
        ):
            response = await router.relay(request, "responses")
            body = b"".join([chunk async for chunk in response.body_iterator])

        self.assertIn(b'"type":"response.incomplete"', body)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["status"], "incomplete")

    async def test_gzip_sse_is_decoded_before_parsing(self):
        response = httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "content-encoding": "gzip",
            },
            stream=GzipStream(),
        )

        events = []
        async for event in router.iter_upstream_events(response):
            events.append(event)

        self.assertEqual(events[0]["type"], "response.completed")
        self.assertIs(events[1], router.DONE)

    async def test_chat_done_or_eof_without_finish_reason_becomes_failed(self):
        partial = (
            b'data: {"choices":[{"index":0,"delta":{"content":"partial"},'
            b'"finish_reason":null}]}\n\n'
        )
        for ending in (b"data: [DONE]\n\n", b""):
            converter = router.ChatToResponses("deepseek-v4-flash")
            response = httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=StaticStream(partial, ending),
            )

            events = [event async for event in converter.convert(response)]

            self.assertEqual(events[-1]["type"], "response.failed")
            self.assertEqual(
                events[-1]["response"]["error"]["code"],
                "upstream_stream_terminated",
            )
            self.assertNotIn("response.completed", [event["type"] for event in events])


class RouterRequestConversionTests(unittest.TestCase):
    def test_prompt_cache_key_is_stable_per_conversation_and_never_overrides_the_client(self):
        supplier = {"name": "mirageai"}
        body = {"messages": [{"role": "user", "content": "写个页面"}]}
        router._apply_prompt_cache_key(body, FakeRequest({}), supplier)
        key = body["prompt_cache_key"]

        # 同一段会话往后长几轮，键必须不变，否则缓存每轮全灭。
        follow_up = {"messages": body["messages"] + [{"role": "user", "content": "继续"}]}
        router._apply_prompt_cache_key(follow_up, FakeRequest({}), supplier)
        self.assertEqual(follow_up["prompt_cache_key"], key)

        other = {"messages": [{"role": "user", "content": "另一件事"}]}
        router._apply_prompt_cache_key(other, FakeRequest({}), supplier)
        self.assertNotEqual(other["prompt_cache_key"], key)

        client_value = {
            "messages": [{"role": "user", "content": "写个页面"}],
            "prompt_cache_key": "client-key",
        }
        router._apply_prompt_cache_key(client_value, FakeRequest({}), supplier)
        self.assertEqual(client_value["prompt_cache_key"], "client-key")

        # 明确拒收过这个字段的供应商，别再补，省掉每轮一次的 400 重发。
        with patch.object(router, "_CACHE_FIELD_REJECTED", {
            router._cache_target_key(supplier, ""): ({"prompt_cache_key"}, time.time() + 600),
        }):
            skipped = {"messages": [{"role": "user", "content": "写个页面"}]}
            router._apply_prompt_cache_key(skipped, FakeRequest({}), supplier)
        self.assertNotIn("prompt_cache_key", skipped)

    def test_prompt_cache_fields_and_breakpoints_survive_chat_to_responses(self):
        out = router.chat_to_responses({
            "model": "pixel/gpt-6.3-astra",
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": "hello",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    }],
                },
            ],
            "prompt_cache_key": "cache-1",
            "prompt_cache_retention": "24h",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
        })

        self.assertEqual(out["prompt_cache_key"], "cache-1")
        self.assertEqual(out["prompt_cache_retention"], "24h")
        self.assertEqual(out["prompt_cache_options"], {"mode": "explicit", "ttl": "30m"})
        self.assertEqual(
            out["input"][0]["content"][0]["prompt_cache_breakpoint"],
            {"mode": "explicit"},
        )

    def test_prompt_cache_fields_and_breakpoints_survive_responses_to_chat(self):
        out = router.responses_to_chat({
            "model": "pixel/gpt-6.3-astra",
            "instructions": "sys",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": "hello",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }],
            }],
            "prompt_cache_key": "cache-1",
            "prompt_cache_retention": "24h",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
        })

        self.assertEqual(out["prompt_cache_key"], "cache-1")
        self.assertEqual(out["prompt_cache_retention"], "24h")
        self.assertEqual(out["prompt_cache_options"], {"mode": "explicit", "ttl": "30m"})
        self.assertEqual(
            out["messages"][1]["content"][0]["prompt_cache_breakpoint"],
            {"mode": "explicit"},
        )

    def test_gpt_only_cache_fields_are_not_forwarded_to_other_model_families(self):
        out = router.chat_to_responses({
            "model": "xkiro/z-ai/glm-5.3",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hello",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }],
            }],
            "prompt_cache_key": "cache-1",
            "prompt_cache_retention": "24h",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
        })

        self.assertEqual(out["prompt_cache_key"], "cache-1")
        self.assertNotIn("prompt_cache_retention", out)
        self.assertNotIn("prompt_cache_options", out)
        self.assertNotIn("prompt_cache_breakpoint", out["input"][0]["content"][0])

    def test_cache_breakpoints_require_gpt_5_6_or_newer(self):
        out = router.chat_to_responses({
            "model": "gpt-5.4",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hello",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }],
            }],
            "prompt_cache_retention": "24h",
            "prompt_cache_options": {"mode": "explicit"},
        })

        self.assertEqual(out["prompt_cache_retention"], "24h")
        self.assertNotIn("prompt_cache_options", out)
        self.assertNotIn("prompt_cache_breakpoint", out["input"][0]["content"][0])

    def test_cache_field_rejection_is_scoped_to_the_model_target(self):
        supplier = {
            "name": "grouped-provider",
            "base_url": "https://provider.example/v1",
            "wire_api": "responses",
        }
        with patch.object(router, "_CACHE_FIELD_REJECTED", {}):
            router._mark_cache_field_rejected(supplier, "prompt_cache_retention", "gpt-5.6-sol")

            rejected = {
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "x"}],
                "prompt_cache_key": "cache-a",
                "prompt_cache_retention": "24h",
            }
            router._apply_prompt_cache_key(rejected, FakeRequest({}), supplier)
            self.assertNotIn("prompt_cache_retention", rejected)

            other_model = {
                "model": "gpt-6.3-astra",
                "messages": [{"role": "user", "content": "x"}],
                "prompt_cache_key": "cache-b",
                "prompt_cache_retention": "24h",
            }
            router._apply_prompt_cache_key(other_model, FakeRequest({}), supplier)
            self.assertEqual(other_model["prompt_cache_retention"], "24h")

            router._mark_cache_field_rejected(supplier, "prompt_cache_key", "gpt-5.6-sol")
            rejected_key = {
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "x"}],
            }
            router._apply_prompt_cache_key(rejected_key, FakeRequest({}), supplier)
            self.assertNotIn("prompt_cache_key", rejected_key)

            allowed_key = {
                "model": "gpt-6.3-astra",
                "messages": [{"role": "user", "content": "x"}],
            }
            router._apply_prompt_cache_key(allowed_key, FakeRequest({}), supplier)
            self.assertTrue(allowed_key["prompt_cache_key"].startswith("lr-session-"))

    def test_unsupported_prompt_cache_retention_is_dropped_once(self):
        body = {
            "model": "same-model",
            "stream": True,
            "prompt_cache_retention": "24h",
        }
        error = '{"error":{"message":"Unsupported parameter: prompt_cache_retention"}}'

        next_body, fallback = router._next_chat_compat_fallback(body, 400, error, ())

        self.assertEqual(fallback, "prompt_cache_retention")
        self.assertNotIn("prompt_cache_retention", next_body)
        self.assertEqual(
            router._next_chat_compat_fallback(next_body, 400, error, ("prompt_cache_retention",)),
            (None, None),
        )

    def test_stable_session_signals_from_headers_and_user_id(self):
        supplier = {"name": "mirageai"}
        from_header = {"messages": [{"role": "user", "content": "x"}]}
        router._apply_prompt_cache_key(
            from_header, HeaderRequest({"x-session-id": "sess-header"}), supplier
        )
        self.assertEqual(from_header["prompt_cache_key"], "sess-header")

        from_user_id = {
            "messages": [{"role": "user", "content": "x"}],
            "metadata": {"user_id": "user_abc_account_def_session_sess-user"},
        }
        router._apply_prompt_cache_key(from_user_id, FakeRequest({}), supplier)
        self.assertEqual(from_user_id["prompt_cache_key"], "sess-user")

        from_json_user_id = {
            "messages": [{"role": "user", "content": "x"}],
            "metadata": {"user_id": '{"session_id": "sess-json"}'},
        }
        router._apply_prompt_cache_key(from_json_user_id, FakeRequest({}), supplier)
        self.assertEqual(from_json_user_id["prompt_cache_key"], "sess-json")

    def test_xkiro_identification_is_limited_to_name_or_exact_host(self):
        self.assertTrue(router._is_xkiro_supplier({"name": "xkiro"}))
        self.assertTrue(router._is_xkiro_supplier({"base_url": "https://api.xkiro.com/v1"}))
        self.assertFalse(router._is_xkiro_supplier({"name": "xkiro-compatible", "base_url": "https://provider.example/v1"}))
        self.assertFalse(router._is_xkiro_supplier({"base_url": "https://api.xkiro.com.evil.example/v1"}))

    def test_xkiro_chat_reasoning_uses_top_level_reasoning_effort(self):
        body = {
            "model": "z-ai/glm-5.3-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning": {"effort": "max"},
        }

        out = router._normalize_xkiro_chat_reasoning(body)

        self.assertEqual(out["reasoning_effort"], "max")
        self.assertNotIn("reasoning", out)
        self.assertIn("reasoning", body)

    def test_xkiro_chat_reasoning_preserves_top_level_effort(self):
        body = {
            "model": "z-ai/glm-5.3-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "max",
        }

        out = router._normalize_xkiro_chat_reasoning(body)

        self.assertEqual(out["reasoning_effort"], "max")
        self.assertNotIn("reasoning", out)

    def test_responses_to_chat_enables_usage_frame_for_streaming(self):
        chat = router.responses_to_chat({
            "model": "xkiro-model",
            "stream": True,
            "input": "hello",
        })

        self.assertEqual(chat["stream_options"], {"include_usage": True})

    def test_responses_to_chat_preserves_stream_options_and_enables_usage(self):
        chat = router.responses_to_chat({
            "model": "chat-model",
            "stream": True,
            "stream_options": {"custom": "keep"},
            "input": "hello",
        })

        self.assertEqual(
            chat["stream_options"],
            {"custom": "keep", "include_usage": True},
        )

    def test_chat_stream_usage_merges_existing_stream_options(self):
        body = {
            "model": "chat-model",
            "stream": True,
            "stream_options": {"custom": "keep"},
        }

        out = router._ensure_chat_stream_usage(body)

        self.assertEqual(
            out["stream_options"],
            {"custom": "keep", "include_usage": True},
        )
        self.assertEqual(body["stream_options"], {"custom": "keep"})

    def test_responses_to_chat_preserves_explicit_usage_disable(self):
        chat = router.responses_to_chat({
            "model": "chat-model",
            "stream": True,
            "stream_options": {"include_usage": False},
            "input": "hello",
        })

        self.assertEqual(chat["stream_options"], {"include_usage": False})

    def test_responses_to_chat_carries_reasoning_effort_for_xkiro_normalization(self):
        chat = router.responses_to_chat({
            "model": "z-ai/glm-5.3-flash",
            "reasoning": {"effort": "max"},
            "input": "hello",
        })

        self.assertEqual(chat["reasoning_effort"], "max")

    def test_profile_effort_fills_responses_upstream(self):
        body = {
            "model": "gpt-6-astra",
            "messages": [{"role": "user", "content": "Say ok."}],
        }

        out = router._apply_configured_reasoning_effort(
            router.chat_to_responses(body),
            "responses",
            source_body=body,
            profile_effort="xhigh",
        )

        self.assertEqual(out["reasoning"], {"effort": "xhigh"})

    def test_profile_effort_fills_chat_upstream(self):
        body = {
            "model": "gpt-6-astra",
            "messages": [{"role": "user", "content": "Say ok."}],
        }

        out = router._apply_configured_reasoning_effort(
            dict(body),
            "chat",
            source_body=body,
            profile_effort="high",
        )

        self.assertEqual(out["reasoning_effort"], "high")

    def test_profile_effort_does_not_override_explicit_value(self):
        body = {
            "model": "gpt-6-astra",
            "messages": [{"role": "user", "content": "Say ok."}],
            "reasoning_effort": "low",
        }

        out = router._apply_configured_reasoning_effort(
            router.chat_to_responses(body),
            "responses",
            source_body=body,
            profile_effort="xhigh",
        )

        self.assertEqual(out["reasoning"], {"effort": "low"})

    def test_profile_effort_preserves_explicit_empty_value(self):
        body = {
            "model": "gpt-6-astra",
            "messages": [{"role": "user", "content": "Say ok."}],
            "reasoning_effort": "",
        }

        out = router._apply_configured_reasoning_effort(
            router.chat_to_responses(body),
            "responses",
            source_body=body,
            profile_effort="xhigh",
        )

        self.assertNotIn("reasoning", out)

    def test_standalone_reasoning_is_attached_to_tool_call_message(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Create a file."}],
                },
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "I should use a tool."}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "apply_patch",
                    "arguments": {"patch": "demo"},
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "done",
                },
            ],
        })

        self.assertEqual(chat["messages"][1]["role"], "assistant")
        self.assertEqual(chat["messages"][1]["reasoning_content"], "I should use a tool.")
        self.assertEqual(chat["messages"][1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(chat["messages"][2]["role"], "tool")

    def test_parallel_tool_calls_share_one_assistant_message(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Run both checks."}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking now."}],
                },
                {"type": "function_call", "call_id": "call_1", "name": "first", "arguments": {}},
                {"type": "function_call", "call_id": "call_2", "name": "second", "arguments": {}},
                {"type": "function_call_output", "call_id": "call_1", "output": "one"},
                {"type": "function_call_output", "call_id": "call_2", "output": "two"},
            ],
        })

        self.assertEqual(len(chat["messages"]), 3)
        assistant = chat["messages"][0]
        self.assertEqual(assistant["content"], "Checking now.")
        self.assertEqual(assistant["reasoning_content"], "Run both checks.")
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], ["call_1", "call_2"])
        self.assertEqual([message["tool_call_id"] for message in chat["messages"][1:]], ["call_1", "call_2"])

    def test_orphan_reasoning_before_user_message_is_not_sent_as_empty_assistant(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Previous turn."}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "New turn."}],
                },
            ],
        })

        self.assertEqual(chat["messages"], [{"role": "user", "content": "New turn."}])
        self.assertTrue(all(
            message.get("role") != "assistant"
            or message.get("content")
            or message.get("tool_calls")
            for message in chat["messages"]
        ))

    def test_encrypted_reasoning_is_not_replayed_as_plaintext(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": "opaque-ciphertext",
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "inspect",
                    "arguments": {},
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "done",
                },
            ],
        })

        assistant = chat["messages"][0]
        self.assertNotIn("reasoning_content", assistant)
        self.assertNotIn("opaque-ciphertext", json.dumps(chat, ensure_ascii=False))

    def test_chat_tool_response_round_trips_into_a_valid_follow_up(self):
        converter = router.ChatToResponses("deepseek-v4-flash")
        converter.on_chunk({
            "choices": [{
                "delta": {
                    "reasoning_content": "Inspect both targets.",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "first", "arguments": "{}"},
                        },
                        {
                            "index": 1,
                            "id": "call_2",
                            "function": {"name": "second", "arguments": "{}"},
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }],
        })
        converter.final_events()

        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Inspect them."}],
                },
                *converter.output,
                {"type": "function_call_output", "call_id": "call_1", "output": "one"},
                {"type": "function_call_output", "call_id": "call_2", "output": "two"},
            ],
        })

        assistant = chat["messages"][1]
        self.assertEqual(assistant["reasoning_content"], "Inspect both targets.")
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], ["call_1", "call_2"])
        self.assertEqual([message["role"] for message in chat["messages"]], ["user", "assistant", "tool", "tool"])

    def test_custom_tool_definition_and_history_are_bridged_to_chat(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "custom_tool_call",
                    "call_id": "call_patch",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** End Patch",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_patch",
                    "output": [{"type": "input_text", "text": "Success"}],
                },
            ],
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch.",
                    "format": {"type": "text"},
                },
            ],
        })

        tool = chat["tools"][0]["function"]
        self.assertEqual(tool["name"], "apply_patch")
        self.assertEqual(tool["parameters"]["required"], ["input"])
        arguments = json.loads(chat["messages"][0]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(arguments["input"], "*** Begin Patch\n*** End Patch")
        self.assertEqual(chat["messages"][1]["content"], "Success")

    def test_function_tool_strict_is_forwarded_to_chat_definition(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "tools": [{
                "type": "function",
                "name": "read_file",
                "description": "Read a file.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            }],
        })

        self.assertIs(chat["tools"][0]["function"]["strict"], True)

    def test_union_function_schema_gets_explicit_object_root(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "tools": [{
                "type": "function",
                "name": "codex_app__automation_update",
                "description": "Manage an automation.",
                "parameters": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"mode": {"const": "view"}},
                            "required": ["mode"],
                        },
                        {
                            "type": "object",
                            "properties": {
                                "mode": {"const": "delete"},
                                "id": {"type": "string"},
                            },
                            "required": ["mode", "id"],
                        },
                    ],
                },
            }],
        })

        parameters = chat["tools"][0]["function"]["parameters"]
        self.assertEqual(parameters["type"], "object")
        self.assertEqual(len(parameters["anyOf"]), 2)
        self.assertEqual(parameters["anyOf"][1]["required"], ["mode", "id"])

    def test_custom_tool_format_is_preserved_in_chat_description(self):
        definition = 'start: "BEGIN" /.+/ "END"'
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "tools": [{
                "type": "custom",
                "name": "apply_patch",
                "description": "Apply a patch.",
                "format": {
                    "type": "grammar",
                    "syntax": "lark",
                    "definition": definition,
                },
            }],
        })

        description = chat["tools"][0]["function"]["description"]
        self.assertIn("Chat Completions has no native custom grammar field", description)
        self.assertIn("format.syntax: lark", description)
        self.assertIn(f"format.definition:\n{definition}", description)

    def test_image_input_and_tool_image_output_are_preserved(self):
        image_url = "data:image/png;base64,AAAA"
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Describe this image."},
                        {"type": "input_image", "image_url": image_url, "detail": "original"},
                    ],
                },
                {
                    "type": "function_call",
                    "call_id": "call_view",
                    "name": "view_image",
                    "arguments": {"path": "demo.png"},
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_view",
                    "output": [
                        {"type": "input_text", "text": "Loaded image."},
                        {"type": "input_image", "image_url": image_url, "detail": "high"},
                    ],
                },
            ],
            "tools": [{
                "type": "function",
                "name": "view_image",
                "parameters": {"type": "object", "properties": {}},
            }],
        })

        user_content = chat["messages"][0]["content"]
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertEqual(user_content[1]["image_url"]["detail"], "high")
        self.assertEqual(chat["messages"][2]["role"], "tool")
        self.assertEqual(chat["messages"][3]["role"], "user")
        self.assertEqual(chat["messages"][3]["content"][1]["image_url"]["url"], image_url)

    def test_parallel_tool_images_are_appended_after_all_tool_outputs(self):
        image_url = "data:image/png;base64,AAAA"
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": [
                {"type": "function_call", "call_id": "call_1", "name": "first", "arguments": {}},
                {"type": "function_call", "call_id": "call_2", "name": "second", "arguments": {}},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "input_image", "image_url": image_url}],
                },
                {"type": "function_call_output", "call_id": "call_2", "output": "two"},
            ],
        })

        self.assertEqual(
            [message["role"] for message in chat["messages"]],
            ["assistant", "tool", "tool", "user"],
        )
        self.assertEqual(
            [message["tool_call_id"] for message in chat["messages"][1:3]],
            ["call_1", "call_2"],
        )
        self.assertEqual(chat["messages"][3]["content"][1]["image_url"]["url"], image_url)

    def test_namespace_tool_is_flattened_and_history_uses_flat_name(self):
        body = {
            "model": "deepseek-v4-flash",
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_thread",
                    "namespace": "codex_app",
                    "name": "read_thread",
                    "arguments": {"threadId": "thread_1"},
                },
                {"type": "function_call_output", "call_id": "call_thread", "output": "ok"},
            ],
            "tools": [{
                "type": "namespace",
                "name": "codex_app",
                "description": "Codex app tools.",
                "tools": [{
                    "type": "function",
                    "name": "read_thread",
                    "description": "Read a thread.",
                    "parameters": {
                        "type": "object",
                        "properties": {"threadId": {"type": "string", "encrypted": True}},
                        "required": ["threadId"],
                    },
                }],
            }],
        }
        bridge = router._build_tool_bridge(body)
        chat = router.responses_to_chat(body, tool_bridge=bridge)

        self.assertEqual(chat["tools"][0]["function"]["name"], "codex_app__read_thread")
        self.assertNotIn("encrypted", chat["tools"][0]["function"]["parameters"]["properties"]["threadId"])
        self.assertEqual(
            chat["messages"][0]["tool_calls"][0]["function"]["name"],
            "codex_app__read_thread",
        )

    def test_additional_tools_are_loaded_into_the_chat_tool_bridge(self):
        body = {
            "model": "deepseek-v4-flash",
            "input": [{
                "type": "additional_tools",
                "role": "assistant",
                "tools": [{
                    "type": "namespace",
                    "name": "collaboration",
                    "description": "Sub-agent tools.",
                    "tools": [{
                        "type": "function",
                        "name": "spawn_agent",
                        "description": "Spawn a sub-agent.",
                        "parameters": {
                            "type": "object",
                            "properties": {"task_name": {"type": "string"}},
                            "required": ["task_name"],
                        },
                    }],
                }],
            }],
        }

        bridge = router._build_tool_bridge(body)
        chat = router.responses_to_chat(body, tool_bridge=bridge)

        self.assertIn("collaboration__spawn_agent", bridge["by_chat"])
        self.assertEqual(chat["tools"][0]["function"]["name"], "collaboration__spawn_agent")
        self.assertEqual(chat["messages"], [])

    def test_repeated_tool_search_outputs_do_not_duplicate_chat_tool_names(self):
        namespace = {
            "type": "namespace",
            "name": "multi_agent_v1",
            "tools": [
                {
                    "type": "function",
                    "name": "spawn_agent",
                    "parameters": {"type": "object", "properties": {}},
                },
                {
                    "type": "function",
                    "name": "close_agent",
                    "parameters": {"type": "object", "properties": {}},
                },
            ],
        }
        body = {
            "model": "deepseek-v4-flash",
            "input": [
                {"type": "tool_search_output", "call_id": "call_1", "tools": [namespace]},
                {"type": "tool_search_output", "call_id": "call_2", "tools": [namespace]},
                {"type": "tool_search_output", "call_id": "call_3", "tools": [namespace]},
            ],
        }

        bridge = router._build_tool_bridge(body)
        chat = router.responses_to_chat(body, tool_bridge=bridge)
        names = [tool["function"]["name"] for tool in chat["tools"]]

        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(chat["tools"]), len(bridge["by_chat"]))
        self.assertIn("multi_agent_v1__spawn_agent", names)
        self.assertIn("multi_agent_v1__close_agent", names)

    def test_tool_search_gets_codex_query_schema(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": "Find a collaboration tool.",
            "tools": [{
                "type": "tool_search",
                "execution": "client",
                "description": "Discover deferred client tools.",
            }],
        })

        function = chat["tools"][0]["function"]
        self.assertEqual(function["name"], "tool_search")
        self.assertEqual(function["parameters"]["required"], ["query"])
        self.assertIn("limit", function["parameters"]["properties"])

    def test_json_schema_text_format_maps_to_chat_response_format(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": "Return a title.",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "title_schema",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    },
                },
            },
        })

        self.assertEqual(chat["response_format"]["type"], "json_schema")
        self.assertEqual(chat["response_format"]["json_schema"]["name"], "title_schema")
        self.assertIn("Return only JSON matching this schema", chat["messages"][0]["content"])

    def test_text_verbosity_becomes_a_chat_system_instruction(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": "Explain the result.",
            "text": {"verbosity": "low"},
        })

        self.assertIn("concise", chat["messages"][0]["content"])
        self.assertEqual(chat["messages"][1]["role"], "user")

    def test_server_hosted_tools_are_reported_instead_of_silently_dropped(self):
        chat = router.responses_to_chat({
            "model": "deepseek-v4-flash",
            "input": "Search the web.",
            "tools": [{"type": "web_search", "external_web_access": True}],
        })

        self.assertNotIn("tools", chat)
        self.assertIn("web_search", chat["messages"][0]["content"])

    def test_chat_history_function_arguments_remain_a_json_string(self):
        responses = router.chat_to_responses({
            "model": "gpt-5.6",
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_read",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path":"README.md"}',
                    },
                }],
            }],
        })

        arguments = responses["input"][0]["arguments"]
        self.assertIsInstance(arguments, str)
        self.assertEqual(arguments, '{"path":"README.md"}')

    def test_assistant_text_precedes_tool_calls_so_results_stay_adjacent(self):
        """带正文的 assistant 必须输出 reasoning -> message -> function_call。

        严格校验的上游（pixel /v1/responses）把正文夹在 function_call 与
        function_call_output 之间会判定为错配，返回 code 11148。
        """
        responses = router.chat_to_responses({
            "model": "deepseek-v4.1-flash",
            "messages": [
                {"role": "user", "content": "Read the note."},
                {
                    "role": "assistant",
                    "reasoning_content": "Read it first.",
                    "content": "我先读取约束文档。",
                    "tool_calls": [{
                        "id": "call_read",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"file_path":"a.md"}'},
                    }],
                },
                {"role": "tool", "tool_call_id": "call_read", "content": "Error: not a regular file"},
            ],
        })

        kinds = [item["type"] for item in responses["input"]]
        self.assertEqual(
            kinds,
            ["message", "reasoning", "message", "function_call", "function_call_output"],
        )
        # function_call 与它的结果必须相邻，中间不能夹任何 assistant 正文项。
        call_index = kinds.index("function_call")
        self.assertEqual(kinds[call_index + 1], "function_call_output")
        self.assertEqual(responses["input"][call_index]["call_id"], "call_read")
        self.assertEqual(responses["input"][call_index + 1]["call_id"], "call_read")

    def test_chat_reasoning_content_becomes_a_standalone_reasoning_item(self):
        responses = router.chat_to_responses({
            "model": "gpt-5.6",
            "messages": [{
                "role": "assistant",
                "reasoning_content": "Inspect the repository first.",
                "content": "I will inspect it.",
            }],
        })

        self.assertEqual([item["type"] for item in responses["input"]], ["reasoning", "message"])
        reasoning, message = responses["input"]
        self.assertEqual(
            reasoning["summary"],
            [{"type": "summary_text", "text": "Inspect the repository first."}],
        )
        self.assertNotIn("reasoning", message)

    def test_sanitizer_converts_agent_message_and_unwraps_encrypted_content(self):
        original = {
            "model": "responses-model",
            "input": [
                {
                    "type": "agent_message",
                    "author": "subagent",
                    "content": [
                        {"type": "input_text", "text": "Message Type: NEW_TASK ... Payload:\n"},
                        {"type": "encrypted_content", "encrypted_content": "REPRO-TOKEN-1234"},
                    ],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Original user."}],
                },
            ],
        }

        sanitized = router._sanitize_responses_for_non_openai(original)

        self.assertEqual(original["input"][0]["type"], "agent_message")
        self.assertIn("REPRO-TOKEN-1234", json.dumps(sanitized, ensure_ascii=False))
        self.assertNotIn("encrypted_content", json.dumps(sanitized, ensure_ascii=False))
        first = sanitized["input"][0]
        self.assertEqual(first["type"], "message")
        self.assertEqual(first["role"], "user")
        self.assertIn("NEW_TASK", first["content"][0]["text"])
        self.assertEqual(first["content"][1]["text"], "REPRO-TOKEN-1234")
        self.assertEqual(sanitized["input"][1], original["input"][1])

    def test_sanitizer_strips_author_and_recipient_from_standard_messages(self):
        original = {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "author": "/root/pdf_visual_analysis",
                    "recipient": "/root",
                    "content": [{"type": "input_text", "text": "Agent FINAL_ANSWER"}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "继续"}],
                },
            ],
        }

        sanitized = router._sanitize_responses_for_non_openai(original)

        for item in sanitized["input"]:
            self.assertNotIn("author", item)
            self.assertNotIn("recipient", item)
        self.assertEqual(sanitized["input"][0]["content"][0]["text"], "Agent FINAL_ANSWER")
        self.assertEqual(sanitized["input"][1], original["input"][1])

    def test_strip_prompt_cache_key_keeps_original_body_untouched(self):
        original = {
            "model": "responses-model",
            "input": "hello",
            "prompt_cache_key": "019ff4a7-4a62-7653-87ea-696b0e6f1047",
        }

        sanitized = router._strip_prompt_cache_key(original)

        self.assertNotIn("prompt_cache_key", sanitized)
        self.assertEqual(sanitized["input"], "hello")
        self.assertEqual(original["prompt_cache_key"], "019ff4a7-4a62-7653-87ea-696b0e6f1047")

    def test_sanitizer_replaces_encrypted_content_parts_in_standard_messages(self):
        original = {
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Hello"},
                    {"type": "encrypted_content", "encrypted_content": "REPRO-TOKEN-5678"},
                ],
            }],
        }

        sanitized = router._sanitize_responses_for_non_openai(original)
        content = sanitized["input"][0]["content"]

        self.assertEqual(
            content,
            [
                {"type": "input_text", "text": "Hello"},
                {"type": "input_text", "text": "REPRO-TOKEN-5678"},
            ],
        )

    def test_sanitizer_uses_placeholder_for_non_string_encrypted_content(self):
        original = {
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "encrypted_content", "encrypted_content": None},
                ],
            }],
        }

        sanitized = router._sanitize_responses_for_non_openai(original)
        content = sanitized["input"][0]["content"]

        self.assertEqual(
            content,
            [{"type": "input_text", "text": router._OPENAI_ENCRYPTED_PLACEHOLDER}],
        )

    def test_openai_sanitize_follows_the_upstream_host_only(self):
        """清洗只看上游身份：原生 OpenAI 透传，其余一律清洗，配置开关已取消。"""
        self.assertTrue(router._should_sanitize_openai_fields({
            "wire_api": "responses",
            "base_url": "https://provider.example/v1",
        }))
        self.assertFalse(router._should_sanitize_openai_fields({
            "wire_api": "responses",
            "base_url": "https://api.openai.com/v1",
        }))
        # 老配置里残留的开关不再影响行为
        self.assertTrue(router._should_sanitize_openai_fields({
            "wire_api": "responses",
            "base_url": "https://provider.example/v1",
            "openai_sanitize": False,
        }))
        self.assertFalse(router._should_sanitize_openai_fields({
            "wire_api": "responses",
            "base_url": "https://chatgpt.com/backend-api",
            "openai_sanitize": True,
        }))


class ChatCompatibilityFallbackTests(unittest.TestCase):
    def test_thinking_tool_choice_falls_back_to_auto_with_system_requirement(self):
        body = {
            "model": "deepseek-v4-flash",
            "messages": [{"role": "system", "content": "Keep existing instructions."}],
            "tool_choice": {
                "type": "function",
                "function": {"name": "apply_patch"},
            },
        }

        fallback, name = router._next_chat_compat_fallback(
            body,
            400,
            '{"error":{"message":"Thinking mode does not support this tool_choice"}}',
        )

        self.assertEqual(name, "tool_choice")
        self.assertEqual(fallback["tool_choice"], "auto")
        self.assertIn("apply_patch", fallback["messages"][0]["content"])
        self.assertEqual(fallback["messages"][1], body["messages"][0])
        self.assertIsInstance(body["tool_choice"], dict)
        self.assertEqual(len(body["messages"]), 1)

        repeated = router._next_chat_compat_fallback(
            body,
            400,
            "Thinking mode does not support this tool_choice",
            {"tool_choice"},
        )
        self.assertEqual(repeated, (None, None))

    def test_text_only_chat_upstream_retries_images_as_text_placeholders(self):
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is shown here?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"},
                        },
                    ],
                },
            ],
        }

        fallback, name = router._next_chat_compat_fallback(
            body,
            400,
            "messages[115]: unknown variant `image_url`, expected `text`",
        )

        self.assertEqual(name, "image_url")
        self.assertEqual(
            fallback["messages"][0]["content"],
            [
                {"type": "text", "text": "What is shown here?"},
                {
                    "type": "text",
                    "text": "[Image unavailable: this upstream accepts text-only messages.]",
                },
            ],
        )
        self.assertEqual(body["messages"][0]["content"][1]["type"], "image_url")
        self.assertNotIn("data:image/png", json.dumps(fallback))

    def test_unrelated_bad_request_does_not_remove_images(self):
        body = {
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
        }

        fallback, name = router._next_chat_compat_fallback(
            body,
            400,
            "Invalid request body",
        )

        self.assertIsNone(fallback)
        self.assertIsNone(name)

    def test_unsupported_response_format_is_removed_without_losing_schema_prompt(self):
        body = {
            "messages": [{"role": "system", "content": "Return only JSON matching this schema: {}"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "result"}},
        }

        fallback, name = router._next_chat_compat_fallback(
            body,
            400,
            "Unsupported parameter: response_format",
        )

        self.assertEqual(name, "response_format")
        self.assertNotIn("response_format", fallback)
        self.assertEqual(fallback["messages"], body["messages"])
        self.assertIn("response_format", body)

        unavailable, unavailable_name = router._next_chat_compat_fallback(
            body,
            400,
            "This response_format type is unavailable now",
        )
        self.assertEqual(unavailable_name, "response_format")
        self.assertNotIn("response_format", unavailable)

    def test_unsupported_max_completion_tokens_becomes_max_tokens(self):
        body = {"messages": [], "max_completion_tokens": 2048}

        fallback, name = router._next_chat_compat_fallback(
            body,
            400,
            "max_completion_tokens is not supported by this model",
        )

        self.assertEqual(name, "max_completion_tokens")
        self.assertNotIn("max_completion_tokens", fallback)
        self.assertEqual(fallback["max_tokens"], 2048)
        self.assertNotIn("max_tokens", body)

    def test_optional_chat_parameters_are_removed_individually(self):
        body = {
            "messages": [],
            "parallel_tool_calls": True,
            "reasoning_effort": "high",
        }
        cases = (
            ("parallel_tool_calls", "Unknown parameter: parallel_tool_calls"),
            ("reasoning_effort", "reasoning_effort is not supported"),
        )
        for parameter, error in cases:
            with self.subTest(parameter=parameter):
                fallback, name = router._next_chat_compat_fallback(body, 400, error)
                self.assertEqual(name, parameter)
                self.assertNotIn(parameter, fallback)
                other = "reasoning_effort" if parameter == "parallel_tool_calls" else "parallel_tool_calls"
                self.assertIn(other, fallback)

    def test_auth_balance_and_general_bad_requests_do_not_retry(self):
        body = {
            "messages": [],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 100,
        }
        cases = (
            (401, "Unsupported parameter: response_format"),
            (400, "Insufficient balance"),
            (400, "Invalid API key"),
            (400, "Invalid response_format schema"),
            (400, "Malformed request"),
        )
        for status, error in cases:
            with self.subTest(status=status, error=error):
                self.assertEqual(
                    router._next_chat_compat_fallback(body, status, error),
                    (None, None),
                )


class RuntimeControlTests(unittest.TestCase):
    def test_reload_never_restarts_and_reports_manual_port_restart(self):
        with (
            patch.object(router, "load_config", return_value={"port": 9876}),
            patch.object(router, "get_current_port", return_value=8765),
            patch.object(router.stats, "load") as load_stats,
        ):
            result = router._reload_runtime_state()

        self.assertTrue(result["restart_required"])
        self.assertFalse(result["restarting"])
        load_stats.assert_called_once_with()
        self.assertFalse(hasattr(router, "set_restart_callback"))


class ChatToResponsesTests(unittest.TestCase):
    def test_upstream_error_becomes_response_failed(self):
        converter = router.ChatToResponses("deepseek-v4-flash")

        streamed = converter.on_chunk({
            "type": "error",
            "code": "invalid_request_error",
            "message": "Bad request.",
            "param": "messages",
        })
        final = converter.final_events()

        self.assertEqual(streamed, [])
        self.assertEqual(final[-1]["type"], "response.failed")
        self.assertEqual(final[-1]["response"]["status"], "failed")
        self.assertEqual(final[-1]["response"]["error"]["code"], "invalid_request_error")
        self.assertEqual(final[-1]["response"]["error"]["message"], "Bad request.")
        self.assertEqual(final[-1]["response"]["error"]["param"], "messages")
        self.assertNotIn("response.completed", [event["type"] for event in final])

    def test_length_and_content_filter_become_response_incomplete(self):
        for finish_reason, expected_reason in (
            ("length", "max_output_tokens"),
            ("content_filter", "content_filter"),
        ):
            converter = router.ChatToResponses("deepseek-v4-flash")
            converter.on_chunk({
                "choices": [{"delta": {"content": "partial"}, "finish_reason": finish_reason}],
            })

            final = converter.final_events()

            self.assertEqual(final[-1]["type"], "response.incomplete")
            self.assertEqual(final[-1]["response"]["status"], "incomplete")
            self.assertEqual(
                final[-1]["response"]["incomplete_details"]["reason"],
                expected_reason,
            )
            self.assertNotIn("response.completed", [event["type"] for event in final])

    def test_reasoning_summary_events_use_codex_response_fields(self):
        converter = router.ChatToResponses("deepseek-v4-flash")

        streamed = converter.on_chunk({
            "choices": [{"delta": {"reasoning_content": "Inspect first."}, "finish_reason": None}],
        })
        delta = next(event for event in streamed if event["type"] == "response.reasoning_summary_text.delta")
        self.assertEqual(delta["summary_index"], 0)
        self.assertEqual(delta["delta"], "Inspect first.")

        final = converter.final_events()
        done = next(event for event in final if event["type"] == "response.reasoning_summary_text.done")
        self.assertEqual(done["summary_index"], 0)
        self.assertEqual(done["text"], "Inspect first.")
        self.assertNotIn("summary", done)

    def test_plain_text_is_buffered_and_marked_as_final_answer(self):
        converter = router.ChatToResponses("deepseek-v4-flash")

        first = converter.on_chunk({
            "choices": [{"delta": {"content": "Finished."}, "finish_reason": None}],
        })
        self.assertEqual(first, [])

        closing = converter.on_chunk({
            "choices": [{"delta": {}, "finish_reason": "stop"}],
        })
        added = next(event for event in closing if event["type"] == "response.output_item.added")
        self.assertEqual(added["item"]["phase"], "final_answer")

        final = converter.final_events()
        done = next(
            event for event in final
            if event["type"] == "response.output_item.done" and event["item"]["type"] == "message"
        )
        completed = final[-1]["response"]
        self.assertEqual(done["item"]["phase"], "final_answer")
        self.assertEqual(completed["output"][0]["phase"], "final_answer")

    def test_text_before_a_tool_call_is_marked_as_commentary(self):
        converter = router.ChatToResponses("deepseek-v4-flash")
        converter.on_chunk({
            "choices": [{"delta": {"content": "I will inspect it."}, "finish_reason": None}],
        })

        events = converter.on_chunk({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "shell_command", "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })

        added = [event for event in events if event["type"] == "response.output_item.added"]
        self.assertEqual(added[0]["item"]["type"], "message")
        self.assertEqual(added[0]["item"]["phase"], "commentary")
        self.assertEqual(added[1]["item"]["type"], "function_call")
        final = converter.final_events()
        done = next(
            event for event in final
            if event["type"] == "response.output_item.done" and event["item"]["type"] == "message"
        )
        self.assertEqual(done["item"]["phase"], "commentary")

    def test_custom_chat_tool_call_is_restored_to_responses_custom_call(self):
        converter = router.ChatToResponses("deepseek-v4-flash", custom_tool_names={"apply_patch"})
        events = converter.on_chunk({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_patch",
                        "function": {
                            "name": "apply_patch",
                            "arguments": json.dumps({"input": "*** Begin Patch\n*** End Patch"}),
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })

        added = next(event for event in events if event["type"] == "response.output_item.added")
        self.assertEqual(added["item"]["type"], "custom_tool_call")
        self.assertNotIn("response.function_call_arguments.delta", [event["type"] for event in events])

        final = converter.final_events()
        input_done = next(event for event in final if event["type"] == "response.custom_tool_call_input.done")
        item_done = next(
            event for event in final
            if event["type"] == "response.output_item.done" and event["item"]["type"] == "custom_tool_call"
        )
        self.assertEqual(input_done["input"], "*** Begin Patch\n*** End Patch")
        self.assertEqual(item_done["item"]["call_id"], "call_patch")
        self.assertEqual(item_done["item"]["input"], "*** Begin Patch\n*** End Patch")

    def test_namespace_chat_call_is_restored_with_namespace(self):
        body = {
            "tools": [{
                "type": "namespace",
                "name": "codex_app",
                "tools": [{
                    "type": "function",
                    "name": "read_thread",
                    "parameters": {"type": "object", "properties": {}},
                }],
            }],
        }
        bridge = router._build_tool_bridge(body)
        converter = router.ChatToResponses("deepseek-v4-flash", tool_bridge=bridge)
        converter.on_chunk({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_thread",
                        "function": {
                            "name": "codex_app__read_thread",
                            "arguments": '{"threadId":"thread_1"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })

        final = converter.final_events()
        item_done = next(
            event for event in final
            if event["type"] == "response.output_item.done" and event["item"]["type"] == "function_call"
        )
        self.assertEqual(item_done["item"]["name"], "read_thread")
        self.assertEqual(item_done["item"]["namespace"], "codex_app")
        self.assertTrue(any(event["type"] == "response.function_call_arguments.done" for event in final))

    def test_tool_search_chat_call_is_restored_for_codex_execution(self):
        body = {
            "tools": [{
                "type": "tool_search",
                "execution": "client",
                "description": "Discover deferred client tools.",
            }],
        }
        bridge = router._build_tool_bridge(body)
        converter = router.ChatToResponses("deepseek-v4-flash", tool_bridge=bridge)
        converter.on_chunk({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_search",
                        "function": {
                            "name": "tool_search",
                            "arguments": '{"query":"spawn a sub-agent","limit":8}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })

        final = converter.final_events()
        item_done = next(
            event for event in final
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "tool_search_call"
        )
        self.assertEqual(item_done["item"]["call_id"], "call_search")
        self.assertEqual(item_done["item"]["execution"], "client")
        self.assertEqual(item_done["item"]["arguments"]["limit"], 8)
        self.assertNotIn("name", item_done["item"])


class UsageSnifferTests(unittest.TestCase):
    def test_sniffs_chat_usage_frame_with_empty_choices(self):
        sniffer = router.UsageSniffer()
        sniffer.feed(
            b'data: {"choices":[],"usage":{"prompt_tokens":100,'
            b'"completion_tokens":8,"total_tokens":108,'
            b'"cache_read_input_tokens":64}}\n\n'
        )

        self.assertEqual(sniffer.usage["cache_read_input_tokens"], 64)

    def test_sniffs_failed_incomplete_and_completed_statuses(self):
        failed = router.UsageSniffer()
        failed.feed(b'data: {"type":"response.failed"}\n\n')
        self.assertEqual(failed.status, "failed")

        incomplete = router.UsageSniffer()
        incomplete.feed(b'data: {"type":"response.incomplete"}\n\n')
        self.assertEqual(incomplete.status, "incomplete")

        completed = router.UsageSniffer()
        completed.feed(
            b'data: {"type":"response.completed","response":{'
            b'"status":"completed","usage":{"total_tokens":5}}}\n\n'
        )
        self.assertEqual(completed.status, "completed")
        self.assertEqual(completed.usage["total_tokens"], 5)


class UsageRecordTests(unittest.TestCase):
    def test_cache_read_aliases_are_recorded(self):
        record = {}
        router._update_record_usage(record, {
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "total_tokens": 108,
            "cache_read_input_tokens": 64,
        })

        self.assertEqual(record["input_tokens"], 100)
        self.assertEqual(record["cached_tokens"], 64)
        self.assertEqual(record["output_tokens"], 8)
        self.assertEqual(record["total_tokens"], 108)

    def test_zero_usage_values_are_not_replaced_by_fallback_values(self):
        record = {}
        router._update_record_usage(record, {
            "input_tokens": 0,
            "prompt_tokens": 99,
            "input_tokens_details": {"cached_tokens": 0},
            "cached_tokens": 64,
            "output_tokens": 0,
            "completion_tokens": 8,
            "total_tokens": 0,
        })

        self.assertEqual(record["input_tokens"], 0)
        # An explicit non-zero top-level alias is still useful when a gateway
        # emits a zero-valued details object alongside it.
        self.assertEqual(record["cached_tokens"], 64)
        self.assertEqual(record["output_tokens"], 0)
        self.assertEqual(record["total_tokens"], 0)


class ResponsesToChatTests(unittest.TestCase):
    def test_reasoning_terminal_summary_does_not_duplicate_streamed_delta(self):
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "delta": "Think first.",
        })

        duplicate = converter.on_event({
            "type": "response.output_item.done",
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Think first."}],
            },
        })

        self.assertEqual(duplicate, [])

    def test_reasoning_terminal_summary_only_emits_unseen_suffix(self):
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "delta": "Think first.",
        })

        suffix = converter.on_event({
            "type": "response.output_item.done",
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Think first. Then act."}],
            },
        })

        self.assertEqual(suffix[0]["choices"][0]["delta"]["reasoning_content"], " Then act.")

    def test_reasoning_terminal_summary_under_a_new_item_id_is_not_repeated(self):
        """A gateway may re-issue finished reasoning under a fresh item id.

        The per-item bookkeeping cannot see the repeat, so the whole summary
        would be streamed a second time and the thinking block would show the
        same text twice.
        """
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "item_streamed",
            "delta": "Think first.",
        })

        repeated = converter.on_event({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{
                    "id": "item_terminal",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Think first."}],
                }],
            },
        })

        self.assertEqual(repeated, [])

    def test_pixel_style_reasoning_is_streamed_exactly_once(self):
        """Reproduce the upstream shape that made the thinking block double."""
        converter = router.ResponsesToChat("responses-model")
        summary = "We need answer. 17*23 = 391."

        converter.on_event({
            "type": "response.output_item.added",
            "item": {"id": "item_a", "type": "reasoning", "summary": []},
        })
        for piece in ("We need answer. ", "17*23 = 391."):
            converter.on_event({
                "type": "response.reasoning_summary_text.delta",
                "item_id": "item_a",
                "delta": piece,
            })
        converter.on_event({
            "type": "response.output_item.done",
            "item": {
                "id": "item_a",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": summary}],
            },
        })
        terminal = converter.on_event({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{
                    "id": "item_b",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": summary}],
                }],
            },
        })

        self.assertEqual(terminal, [])
        emitted = "".join(
            event["choices"][0]["delta"].get("reasoning_content", "")
            for event in converter.on_event({"type": "response.created"})
        )
        self.assertEqual(emitted, "")
        self.assertEqual(converter._reasoning_all, summary)

    def test_distinct_reasoning_items_are_both_streamed(self):
        """Two different reasoning items must not be mistaken for a repeat."""
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "item_a",
            "delta": "First thought.",
        })
        converter.on_event({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "item_b",
            "delta": "Second thought.",
        })

        repeated = converter.on_event({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{
                    "id": "item_c",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Second thought."}],
                }],
            },
        })

        self.assertEqual(repeated, [])


    def test_truncated_function_call_arguments_become_an_error_frame(self):
        """上游在参数写完前断流时，半截 JSON 不能当成工具调用交给客户端。"""
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.output_item.added",
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "edit",
                "arguments": "",
            },
        })
        emitted = []
        for piece in ('{"file_path": "F:\\\\a', '\\\\b.md", "new_string": "21. **帖'):
            emitted.extend(converter.on_event({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "delta": piece,
            }))

        # 增量先攒着：客户端此时只会看到工具名，看不到半截参数。
        deltas = [c["choices"][0]["delta"] for c in emitted]
        self.assertFalse(any("content" in d for d in deltas))
        streamed_args = "".join(
            call["function"].get("arguments", "")
            for d in deltas for call in (d.get("tool_calls") or [])
        )
        self.assertEqual(streamed_args, "")

        final = converter.finish_events()
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["error"]["code"], "upstream_stream_error")
        self.assertIn("中断", final[0]["error"]["message"])
        self.assertEqual(converter.status, "failed")

    def test_complete_function_call_arguments_are_emitted_exactly_once(self):
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.output_item.added",
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "edit",
                "arguments": "",
            },
        })
        collected = []
        for piece in ('{"file_path"', ': "/a.md"}'):
            collected.extend(converter.on_event({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "delta": piece,
            }))
        self.assertEqual(collected, [])

        collected.extend(converter.on_event({
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "arguments": '{"file_path": "/a.md"}',
        }))
        arguments = [
            call["function"]["arguments"]
            for chunk in collected
            for call in (chunk["choices"][0]["delta"].get("tool_calls") or [])
        ]
        self.assertEqual(arguments, ['{"file_path": "/a.md"}'])

        final = converter.finish_events()
        self.assertEqual(final[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(
            [
                call["function"]["arguments"]
                for chunk in final
                for call in (chunk["choices"][0]["delta"].get("tool_calls") or [])
            ],
            [],
        )

    def test_reasoning_echo_is_not_forwarded_as_content(self):
        """像素在正文为空时会把 reasoning 灌进 content，不能当成回答转给客户端。"""
        converter = router.ResponsesToChat("responses-model")
        reasoning = "Plan the cleanup. Keep docs, drop dumps."
        for piece in ("Plan the cleanup. ", "Keep docs, drop dumps."):
            converter.on_event({
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "delta": piece,
            })

        echo = converter.on_event({
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "delta": reasoning,
        })
        self.assertEqual(echo, [])

        final = converter.finish_events()
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["error"]["code"], "upstream_stream_error")
        self.assertIn("思考内容", final[0]["error"]["message"])


class UpstreamHeaderTests(unittest.TestCase):
    def test_forwards_codex_identity_but_filters_switch_marker(self):
        request = HeaderRequest({
            "user-agent": "codex_cli_rs",
            "x-codex-turn-id": "turn_1",
            "x-openai-actor-authorization": "CODEX_SWITCH_LOCAL_PROXY",
            "openai-beta": "responses=v1",
            "authorization": "Bearer local-placeholder",
        })

        headers = router.upstream_headers(
            {"api_key": "upstream-key", "forward_client_identity": True},
            request,
        )

        self.assertEqual(headers["User-Agent"], "codex_cli_rs")
        self.assertEqual(headers["x-codex-turn-id"], "turn_1")
        self.assertEqual(headers["OpenAI-Beta"], "responses=v1")
        self.assertEqual(headers["Authorization"], "Bearer upstream-key")
        self.assertNotIn("x-openai-actor-authorization", {
            key.lower() for key in headers
        })

    def test_does_not_forward_client_identity_when_disabled(self):
        request = HeaderRequest({"user-agent": "codex_cli_rs"})

        headers = router.upstream_headers(
            {"api_key": "upstream-key", "forward_client_identity": False},
            request,
        )

        self.assertNotIn("User-Agent", headers)

    def test_opencode_maps_native_session_header(self):
        request = HeaderRequest({"session-id": "codex-session-1"})
        supplier = {
            "name": "opencode",
            "api_key": "upstream-key",
            "base_url": "https://opencode.ai/zen/go/v1",
            "forward_client_identity": False,
        }

        headers = router.upstream_headers(supplier, request)

        self.assertEqual(headers["x-opencode-session"], "codex-session-1")
        self.assertNotIn("User-Agent", headers)

    def test_opencode_prefers_session_header_and_body_fallback(self):
        thread_request = HeaderRequest({
            "session-id": "codex-session-1",
            "thread-id": "codex-thread-1",
        })
        supplier = {
            "name": "opencode",
            "api_key": "upstream-key",
            "base_url": "https://opencode.ai/zen/go/v1",
        }

        headers = router.upstream_headers(supplier, thread_request)
        self.assertEqual(headers["x-opencode-session"], "codex-session-1")

        body_request = HeaderRequest({})
        body = {"client_metadata": {"session_id": "body-session-1"}}
        headers = router.upstream_headers(supplier, body_request, body)
        self.assertEqual(headers["x-opencode-session"], "body-session-1")

    def test_non_opencode_does_not_add_opencode_session_header(self):
        request = HeaderRequest({"session-id": "codex-session-1"})
        supplier = {
            "name": "other",
            "api_key": "upstream-key",
            "base_url": "https://example.com/v1",
        }

        headers = router.upstream_headers(supplier, request)

        self.assertNotIn("x-opencode-session", headers)

    def test_incomplete_terminal_event_marks_length_finish_reason(self):
        converter = router.ResponsesToChat("responses-model")
        converter.on_event({
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
            },
        })

        final = converter.final_chunk()

        self.assertEqual(final["choices"][0]["finish_reason"], "length")
        self.assertEqual(final["usage"]["total_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
