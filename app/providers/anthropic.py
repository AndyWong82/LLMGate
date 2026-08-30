"""Anthropic Provider：对接 Claude Messages API，演示如何扩展新的模型服务商。

与 OpenAI 兼容协议差异较大：
- 端点 /v1/messages，且必须携带 anthropic-version 请求头
- system 提示通过顶层 system 字段传递，不在 messages 列表中
- 流式事件类型为 content_block_delta / message_delta（而非 choices/delta）
本文件负责将这些差异归一化为网关内部统一的 ProviderRequest / ProviderResult。
"""
import json
import time
from typing import AsyncIterator

import httpx

from ..errors import ProviderError, ErrorCode, ErrorStage
from ..schemas import UsageInfo
from ..adapters import ModelAdapter
from .base import ProviderRequest, ProviderResult, StreamEvent


class AnthropicProvider(ModelAdapter):
    """Anthropic Messages API 适配器"""

    name = "anthropic"
    API_VERSION = "2023-06-01"

    # 能力声明：Claude 支持流式与工具调用；本适配器暂未实现结构化输出透传
    declared_capabilities = {
        "streaming": "full",
        "structured_output": "none",
        "json_schema": "none",
        "json_object": "none",
        "tool_calling": "full",
        "function_calling": "none",
        "vision": "full",
        "long_context": {"support": "full", "constraints": {"max_context": 200000}},
    }

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0):
        super().__init__(base_url, api_key, timeout)
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.API_VERSION,
            "content-type": "application/json",
        }

    @staticmethod
    def _to_anthropic(req: ProviderRequest) -> tuple[str | None, list[dict]]:
        """统一消息格式 -> Anthropic 格式：system 消息提取为顶层字段"""
        system_parts: list[str] = []
        messages: list[dict] = []
        for m in req.messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role == "tool":  # Anthropic 无 tool 角色，简化映射为 user
                messages.append({"role": "user", "content": m.content})
            else:
                messages.append({"role": m.role, "content": m.content})
        return ("\n".join(system_parts) or None), messages

    def _build_payload(self, req: ProviderRequest, stream: bool) -> dict:
        system, messages = self._to_anthropic(req)
        payload = {
            "model": req.model_name,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        # 说明：Anthropic 结构化输出需通过 tool_use 实现，本适配器暂未实现，
        # 上层传入的 structured_output 规格会被忽略，不影响普通对话调用。
        return payload

    @staticmethod
    def _parse_content(data: dict) -> str:
        blocks = data.get("content") or []
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    async def chat(self, req: ProviderRequest) -> ProviderResult:
        payload = self._build_payload(req, stream=False)
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=req.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/messages",
                    json=payload,
                    headers=self._headers(),
                )
        except httpx.TimeoutException as e:
            raise ProviderError(f"上游请求超时: {e}", status_code=408) from e
        except httpx.HTTPError as e:
            raise ProviderError(f"上游网络错误: {e}", status_code=502) from e

        latency_ms = (time.perf_counter() - start) * 1000
        if resp.status_code >= 400:
            raise ProviderError(f"上游返回错误: {resp.status_code} {resp.text[:300]}",
                                status_code=resp.status_code)

        data = resp.json()

        # ---- 第 ③ 层：协议完整性校验 ----
        content_blocks = data.get("content")
        if not isinstance(content_blocks, list):
            raise ProviderError(
                f"Anthropic 上游返回协议异常：缺少 content 字段或非数组 (model={data.get('model', 'unknown')})",
                status_code=502,
                code=ErrorCode.UPSTREAM_PROTOCOL_ERROR,
                stage=ErrorStage.OUTPUT_VALIDATION,
                retryable=True,
                fallback_allowed=True,
                detail={"raw_keys": list(data.keys())[:20]},
            )
        # ---- 协议校验通过 ----

        usage = data.get("usage") or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        stop_reason = data.get("stop_reason") or ""

        # 提取内容与工具调用
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for block in content_blocks:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(block)
        content = "".join(text_parts)

        # ---- 第 ④ 层：内容非空检查 ----
        # 空 content 且无 tool_use 视为内容层失败（end_turn 正常结束但没内容也算异常）
        if not content and not tool_calls:
            raise ProviderError(
                f"Anthropic 上游返回内容为空：既无文本也无工具调用 (model={data.get('model', 'unknown')}, stop_reason={stop_reason})",
                status_code=502,
                code=ErrorCode.EMPTY_RESPONSE_CONTENT,
                stage=ErrorStage.OUTPUT_VALIDATION,
                retryable=True,
                fallback_allowed=True,
                detail={"stop_reason": stop_reason, "block_count": len(content_blocks)},
            )
        # ---- 空内容检查通过 ----

        return ProviderResult(
            content=content,
            model_used=data.get("model", req.model_name),
            usage=UsageInfo(input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            total_tokens=input_tokens + output_tokens),
            finish_reason=stop_reason,
            latency_ms=latency_ms,
            raw=data,
            tool_calls=tool_calls,
            provider_request_id=resp.headers.get("x-request-id"),
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]:
        """流式调用：将 Anthropic 事件翻译为统一领域事件 StreamEvent"""
        payload = self._build_payload(req, stream=True)
        state = {"input_tokens": 0}
        try:
            async with httpx.AsyncClient(timeout=req.timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/v1/messages",
                    json=payload, headers=self._headers(),
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "ignore")
                        raise ProviderError(f"上游返回错误: {resp.status_code} {body[:300]}",
                                            status_code=resp.status_code)
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        chunk = line[len("data:"):].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            evt = json.loads(chunk)
                        except json.JSONDecodeError:
                            continue
                        etype = evt.get("type")
                        if etype == "content_block_delta":
                            text = (evt.get("delta") or {}).get("text", "")
                            if text:
                                yield StreamEvent(delta=text)
                        elif etype == "message_start":
                            state["input_tokens"] = (
                                (evt.get("message") or {}).get("usage") or {}
                            ).get("input_tokens", 0)
                        elif etype == "message_delta":
                            out = (evt.get("usage") or {}).get("output_tokens", 0)
                            inp = state["input_tokens"]
                            yield StreamEvent(usage=UsageInfo(
                                input_tokens=inp, output_tokens=out,
                                total_tokens=inp + out))
        except httpx.TimeoutException as e:
            raise ProviderError(f"上游流式请求超时: {e}", status_code=408) from e
        except httpx.HTTPError as e:
            raise ProviderError(f"上游流式网络错误: {e}", status_code=502) from e
