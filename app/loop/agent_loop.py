"""Loop 层抽象：业务运行（run）维度下的多步骤（step）调用管理。

设计目标：
  1. 让上层 Agent / Loop 用户无需手工管理 run_id / step_id，由 AgentLoop 自动生成。
  2. 每次 step 调用都把 run_id / step_id 注入到 ChatRequest，确保 Gateway 层
     TraceRecord 能正确双向关联。
  3. 提供 run 级别的统计与上下文，便于上层进行多步推理 / 工具链编排。

典型用法：

    loop = AgentLoop(http_client, run_id="task-42")
    step1 = await loop.step(messages=[{"role": "user", "content": "..."}],
                            model="deepseek-chat")
    step2 = await loop.step(messages=[...], route={...})
    summary = await loop.summary()    # 聚合本次 run 全部 step
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

import httpx

# 业务运行维度的事件类型
STEP_LABELS = ("plan", "tool", "reflect", "act", "summarize", "user", "final")


class _Transport(Protocol):
    """最小化的 HTTP 传输协议，便于 mock 与替换"""
    async def post(self, url: str, *, json: dict, headers: dict | None = None): ...


@dataclass
class StepResult:
    """单步调用结果：原始响应 + 关联标识"""
    step_id: str
    trace_id: str
    content: str
    model: str
    finish_reason: str | None
    usage: dict
    cost: float
    latency_ms: float
    decision_id: str | None
    raw: dict = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.raw.get("run_id", "")

    @property
    def step_index(self) -> int:
        return self.raw.get("_step_index", -1)


@dataclass
class RunSummary:
    """Run 级别聚合摘要：与 /v1/runs/{run_id} 响应字段一致"""
    run_id: str
    total_steps: int
    total_tokens: int
    total_cost: float
    total_latency_ms: float
    steps: list[StepResult] = field(default_factory=list)
    terminal_states: dict = field(default_factory=dict)
    start_ts: str = ""
    end_ts: str = ""
    models: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "total_steps": self.total_steps,
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 6),
            "total_latency_ms": round(self.total_latency_ms, 3),
            "terminal_states": self.terminal_states,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "models": self.models,
            "step_ids": [s.step_id for s in self.steps],
        }


def _new_id(prefix: str) -> str:
    """生成短 ID：prefix + 16 字符 uuid（与 Gateway trace_id 风格保持一致）"""
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


class AgentLoop:
    """业务运行层：自动管理 run_id / step_id，调用 Gateway 同步 API。

    Parameters:
        transport: httpx.AsyncClient 实例（或其他实现了 post() 的对象）
        base_url: 网关基础地址，例如 http://localhost:8000
        run_id: 业务运行 ID；不传则自动生成
        api_key: 网关鉴权 key（可空）
        auto_step_id: 是否在 step() 内自动生成 step_id（默认 True）
        default_model: 默认模型别名（不传则每次必须显式指定）
    """

    def __init__(self, transport: httpx.AsyncClient, base_url: str,
                 run_id: str | None = None, *,
                 api_key: str | None = None,
                 auto_step_id: bool = True,
                 default_model: str | None = None,
                 timeout: float = 60.0):
        self._client = transport
        self.base_url = base_url.rstrip("/")
        self.run_id = run_id or _new_id("run")
        self.api_key = api_key
        self.auto_step_id = auto_step_id
        self.default_model = default_model
        self.timeout = timeout
        self._step_seq = 0
        self._steps: list[StepResult] = []
        # step_id -> 同步/流式调用解析后的中间结果（trace_id / usage / cost ...）
        self._last_results: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 步骤管理
    # ------------------------------------------------------------------

    def _next_step_id(self) -> str:
        """生成下一步 step_id：自动递增序号 + 16 字符随机"""
        self._step_seq += 1
        suffix = uuid.uuid4().hex[:8]
        return f"step-{self._step_seq}-{suffix}"

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    async def step(self, *, messages: list[dict] | None = None,
                   model: str | None = None,
                   prompt_bundle: dict | None = None,
                   prompt_template: str | None = None,
                   template_variables: dict | None = None,
                   route: dict | None = None,
                   temperature: float | None = None,
                   max_tokens: int | None = None,
                   stream: bool = False,
                   step_id: str | None = None,
                   step_label: str | None = None,
                   extra: dict | None = None,
                   ) -> StepResult:
        """执行一步调用：自动注入 run_id / step_id 到请求体

        Args:
            messages: OpenAI 风格消息列表
            model: 模型别名（与 route 二选一）
            prompt_bundle / prompt_template / template_variables: Prompt 注入
            route: 路由请求体（与 model 二选一）
            temperature / max_tokens: 采样参数
            stream: 是否流式（流式时返回拼接后的内容）
            step_id: 显式指定 step_id（默认自动生成）
            step_label: 业务标签（plan/tool/reflect...），便于聚合筛选
            extra: 透传额外字段
        """
        if not messages and not prompt_bundle and not prompt_template:
            raise ValueError("messages / prompt_bundle / prompt_template 至少提供其一")
        if not model and not route:
            model = self.default_model
        if not model and not route:
            raise ValueError("model / route 至少提供其一")

        # ---- 1) 注入 run_id / step_id ----
        sid = step_id or self._next_step_id()
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "step_id": sid,
        }
        if model:
            payload["model"] = model
        if messages:
            payload["messages"] = messages
        if prompt_bundle:
            payload["prompt_bundle"] = prompt_bundle
        if prompt_template:
            payload["prompt_template"] = prompt_template
            if template_variables:
                payload["template_variables"] = template_variables
        if route:
            payload["route"] = route
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream"] = stream
        if extra:
            payload.update(extra)
        if step_label:
            payload["metadata"] = {"step_label": step_label}

        # ---- 2) 调用 Gateway ----
        url = f"{self.base_url}/v1/chat/completions"
        started = time.perf_counter()
        if stream:
            content = await self._stream_collect(url, payload, sid)
        else:
            content = await self._sync_call(url, payload)
        elapsed_ms = (time.perf_counter() - started) * 1000

        # ---- 3) 解析响应 ----
        result = self._last_results.get(sid, {})
        sr = StepResult(
            step_id=sid,
            trace_id=result.get("trace_id", ""),
            content=result.get("_content", content),
            model=result.get("model", model or ""),
            finish_reason=result.get("finish_reason"),
            usage=result.get("usage", {}),
            cost=result.get("cost", 0.0),
            latency_ms=result.get("_latency_ms", elapsed_ms),
            decision_id=result.get("decision_id"),
            raw={**result, "run_id": self.run_id, "_step_index": self._step_seq},
        )
        self._steps.append(sr)
        return sr

    async def _sync_call(self, url: str, payload: dict) -> str:
        """同步调用：POST + 解析 OpenAI 风格响应"""
        resp = await self._client.post(
            url, json=payload, headers=self._headers(),
            timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        sid = payload.get("step_id", "")
        self._last_results[sid] = {
            "trace_id": body.get("trace_id", ""),
            "model": body.get("model", ""),
            "finish_reason": (body.get("choices", [{}])[0].get("finish_reason")
                              if body.get("choices") else None),
            "usage": body.get("usage", {}),
            "cost": body.get("cost", 0.0),
            "decision_id": body.get("decision_id"),
            "_content": (body.get("choices", [{}])[0].get("message", {}).get("content", "")
                         if body.get("choices") else ""),
            "_latency_ms": body.get("latency_ms", 0.0),
        }
        return self._last_results[sid]["_content"]

    async def _stream_collect(self, url: str, payload: dict, sid: str) -> str:
        """流式调用：SSE 增量解析 + 收集完整内容（最后一块携带 usage）"""
        chunks: list[str] = []
        usage = {}
        model = ""
        trace_id = ""
        decision_id = None
        finish_reason = None
        cost = 0.0
        latency_ms = 0.0
        async with self._client.stream(
            "POST", url, json=payload, headers=self._headers(),
            timeout=self.timeout) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[len("data:"):].strip()
                if not chunk or chunk == "[DONE]":
                    continue
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                    trace_id = obj.get("trace_id", trace_id)
                    decision_id = obj.get("decision_id", decision_id)
                    cost = obj.get("cost", cost)
                    latency_ms = obj.get("latency_ms", latency_ms)
                if not model and obj.get("model"):
                    model = obj["model"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if "content" in delta and delta["content"]:
                        chunks.append(delta["content"])
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
        content = "".join(chunks)
        self._last_results[sid] = {
            "trace_id": trace_id,
            "model": model,
            "finish_reason": finish_reason,
            "usage": usage,
            "cost": cost,
            "decision_id": decision_id,
            "_content": content,
            "_latency_ms": latency_ms,
        }
        return content

    # ------------------------------------------------------------------
    # 上下文：避免重复传 messages（典型 ReAct/工具链场景）
    # ------------------------------------------------------------------

    def messages(self) -> list[dict]:
        """返回按时间顺序的 assistant 消息列表（用于多轮对话上下文）"""
        return [
            {"role": "assistant", "content": s.content}
            for s in self._steps if s.content
        ]

    def history(self) -> list[StepResult]:
        """返回所有 step 结果（按执行顺序）"""
        return list(self._steps)

    # ------------------------------------------------------------------
    # 聚合
    # ------------------------------------------------------------------

    def summary(self) -> RunSummary:
        """本地聚合：基于已执行 step 结果计算（不依赖 Gateway 聚合 API）"""
        if not self._steps:
            return RunSummary(run_id=self.run_id, total_steps=0,
                              total_tokens=0, total_cost=0.0,
                              total_latency_ms=0.0)
        total_tokens = sum(s.usage.get("total_tokens", 0) for s in self._steps)
        total_cost = sum(s.cost for s in self._steps)
        total_latency = sum(s.latency_ms for s in self._steps)
        models = sorted({s.model for s in self._steps if s.model})
        return RunSummary(
            run_id=self.run_id,
            total_steps=len(self._steps),
            total_tokens=total_tokens,
            total_cost=total_cost,
            total_latency_ms=total_latency,
            steps=list(self._steps),
            models=models,
        )

    async def fetch_summary(self) -> dict:
        """从 Gateway /v1/runs/{run_id} 拉取权威聚合（用于分布式多进程聚合）"""
        url = f"{self.base_url}/v1/runs/{self.run_id}"
        resp = await self._client.get(url, headers=self._headers(),
                                       timeout=self.timeout)
        if resp.status_code == 404:
            return {"run_id": self.run_id, "not_found": True}
        resp.raise_for_status()
        return resp.json()

    async def list_steps(self) -> list[dict]:
        """从 Gateway /v1/runs/{run_id}/steps 拉取该 run 下所有 step 详情"""
        url = f"{self.base_url}/v1/runs/{self.run_id}/steps"
        resp = await self._client.get(url, headers=self._headers(),
                                       timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()
