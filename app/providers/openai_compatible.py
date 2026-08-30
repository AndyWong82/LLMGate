"""OpenAI 兼容 Provider：对接所有遵循 /chat/completions 协议的服务商。

说明：直接使用 httpx 手动发起请求，刻意不引入 SDK，从而
**显式关闭 SDK 的隐式重试**——重试逻辑统一由上层 CallController 控制。
"""
import json
import time
from typing import AsyncIterator

import httpx

from ..enums import StructuredFormat
from ..errors import ProviderError, ErrorCode, ErrorStage
from ..schemas import UsageInfo
from ..adapters import ModelAdapter
from .base import ProviderRequest, ProviderResult, StreamEvent, ToolCallEvent


class OpenAICompatibleProvider(ModelAdapter):
    """OpenAI 兼容协议（DeepSeek / OpenAI / Moonshot / Ark 等）"""

    name = "openai_compatible"

    # 能力声明：该协议族完整支持流式 / 结构化 / 工具调用
    declared_capabilities = {
        "streaming": "full",
        "structured_output": "full",
        "json_schema": "full",
        "json_object": "full",
        "tool_calling": "full",
        "function_calling": "full",
        "long_context": {"support": "partial", "constraints": {"max_context": 128000}},
    }

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0):
        super().__init__(base_url, api_key, timeout)
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(self, req: ProviderRequest, stream: bool) -> dict:
        payload = {
            "model": req.model_name,
            "messages": [m.model_dump(exclude_none=True) for m in req.messages],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "stream": stream,
        }
        if req.top_p is not None:
            payload["top_p"] = req.top_p
        if req.frequency_penalty is not None:
            payload["frequency_penalty"] = req.frequency_penalty
        if req.presence_penalty is not None:
            payload["presence_penalty"] = req.presence_penalty
        if req.logit_bias:
            payload["logit_bias"] = req.logit_bias
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.stop:
            payload["stop"] = req.stop
        if req.user:
            payload["user"] = req.user
        # 内部规格 -> OpenAI 自家 response_format 参数（转换收敛在本 Provider 内）
        if req.structured_output:
            so = req.structured_output
            if so.format == StructuredFormat.JSON_SCHEMA and so.json_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "strict": True,
                        "schema": so.json_schema,
                    },
                }
            elif so.format == StructuredFormat.JSON_OBJECT:
                payload["response_format"] = {"type": "json_object"}
        if stream:
            # OpenAI 专属参数：始终请求流式 usage，便于上层统计与计费
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def chat(self, req: ProviderRequest) -> ProviderResult:
        payload = self._build_payload(req, stream=False)
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=req.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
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
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) == 0:
            raise ProviderError(
                f"上游返回协议异常：缺少 choices 字段或为空 (model={data.get('model', 'unknown')})",
                status_code=502,
                code=ErrorCode.UPSTREAM_PROTOCOL_ERROR,
                stage=ErrorStage.OUTPUT_VALIDATION,
                retryable=True,
                fallback_allowed=True,
                detail={"raw_keys": list(data.keys())[:20]},
            )
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ProviderError(
                f"上游返回协议异常：choices[0].message 结构非法 (model={data.get('model', 'unknown')})",
                status_code=502,
                code=ErrorCode.UPSTREAM_PROTOCOL_ERROR,
                stage=ErrorStage.OUTPUT_VALIDATION,
                retryable=True,
                fallback_allowed=True,
                detail={"choice_keys": list(choices[0].keys())},
            )
        # ---- 协议校验通过 ----

        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)

        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []
        finish_reason = choices[0].get("finish_reason") or ""

        # ---- 第 ④ 层：内容非空检查 ----
        # 空 content 且无 tool_calls 视为内容层失败（纯工具调用场景除外）
        if not content and not tool_calls and finish_reason not in ("tool_calls", "function_call"):
            raise ProviderError(
                f"上游返回内容为空：既无文本内容也无工具调用 (model={data.get('model', 'unknown')}, finish_reason={finish_reason})",
                status_code=502,
                code=ErrorCode.EMPTY_RESPONSE_CONTENT,
                stage=ErrorStage.OUTPUT_VALIDATION,
                retryable=True,
                fallback_allowed=True,
                detail={"finish_reason": finish_reason},
            )
        # ---- 空内容检查通过 ----

        return ProviderResult(
            content=content,
            model_used=data.get("model", req.model_name),
            usage=UsageInfo(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=prompt_details.get("cached_tokens", 0) or 0,
                reasoning_tokens=completion_details.get("reasoning_tokens", 0) or 0,
                # total_tokens 上游可能缺失/为 0，回退为 input+output，保证用量统计精确
                total_tokens=usage.get("total_tokens") or (input_tokens + output_tokens),
            ),
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            raw=data,
            tool_calls=tool_calls,
            provider_request_id=resp.headers.get("x-request-id") or data.get("id"),
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]:
        """流式调用：将 OpenAI SSE 事件翻译为统一领域事件 StreamEvent"""
        payload = self._build_payload(req, stream=True)
        try:
            async with httpx.AsyncClient(timeout=req.timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/chat/completions",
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
                            data = json.loads(chunk)
                        except json.JSONDecodeError:
                            continue
                        choices = data.get("choices") or []
                        if choices:
                            delta = (choices[0].get("delta") or {})
                            content = delta.get("content")
                            if content:
                                yield StreamEvent(delta=content)
                            # 工具调用增量：翻译为统一 tool_call 事件
                            tc = delta.get("tool_calls")
                            if tc:
                                yield StreamEvent(tool_calls=[
                                    ToolCallEvent(index=t.get("index", 0),
                                                  id=t.get("id", ""),
                                                  type=t.get("type", "function"),
                                                  function=t.get("function") or {})
                                    for t in tc])
                        if data.get("usage"):
                            usage = data["usage"]
                            prompt_details = usage.get("prompt_tokens_details") or {}
                            completion_details = usage.get("completion_tokens_details") or {}
                            inp = usage.get("prompt_tokens", 0)
                            out = usage.get("completion_tokens", 0)
                            yield StreamEvent(usage=UsageInfo(
                                input_tokens=inp,
                                output_tokens=out,
                                cached_tokens=prompt_details.get("cached_tokens", 0) or 0,
                                reasoning_tokens=completion_details.get("reasoning_tokens", 0) or 0,
                                total_tokens=usage.get("total_tokens") or (inp + out),
                            ))
        except httpx.TimeoutException as e:
            raise ProviderError(f"上游流式请求超时: {e}", status_code=408) from e
        except httpx.HTTPError as e:
            raise ProviderError(f"上游流式网络错误: {e}", status_code=502) from e
