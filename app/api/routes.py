"""核心 API 路由：同步调用、流式调用、Trace 追踪、模型/模板管理、能力注册表与智能路由"""
import asyncio
import json
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from ..call_control import CallControlResult
from ..capabilities import Capability, CapabilitySupport
from ..enums import CallStatus, StructuredFormat
from ..errors import (AllCandidatesFailed, ErrorStage, GatewayError,
                      to_openai_error)
from ..prompt_manager import PromptTemplate
from ..prompts.models import BundleStatus, PromptBundle
from ..providers.base import ProviderRequest, StreamEvent, StreamEventType
from ..router.caller import NoSuitableModel, StreamTerminatedError
from ..router.eval import evaluate_decision_log
from ..router.models import RoutingDecision, RoutingRequest
from ..schemas import (ChatMessage, ChatRequest, ChatResponse,
                       OpenAIChatCompletionMessage, OpenAIChoice, OpenAIUsage,
                       ResponsesRequest, ResponsesResponse,
                       ResponsesOutputItem, ResponsesUsage, UsageInfo)
from ..security import (raise_model_rate_limit, rate_limit, require_api_key)
from ..streaming import SSE_DONE, StreamSession, StreamTerminalState
from ..structured_output import StreamingJsonParser
from ..trace_logger import TraceRecord

# 所有业务路由统一经过鉴权与限流
router = APIRouter(dependencies=[Depends(require_api_key), Depends(rate_limit)])


def _ctx(request: Request):
    return request.app.state.gateway


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _normalize_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """外部兼容消息 -> 内部纯文本消息（多模态内容数组仅保留 text 片段）"""
    out = []
    for m in messages:
        if isinstance(m.content, list):
            text = "".join(p.text or "" for p in m.content if p.type == "text")
            out.append(ChatMessage(role=m.role, content=text, name=m.name))
        else:
            out.append(m)
    return out


def _parse_openai_response_format(rf: dict) -> tuple[StructuredFormat, dict | None]:
    """OpenAI response_format -> 内部 StructuredFormat 与 schema"""
    rtype = rf.get("type")
    if rtype == "json_schema":
        js = rf.get("json_schema") or {}
        schema = js.get("schema") if isinstance(js, dict) else None
        return StructuredFormat.JSON_SCHEMA, schema
    if rtype == "json_object":
        return StructuredFormat.JSON_OBJECT, None
    return StructuredFormat.NONE, None


def _resolve_messages(ctx, req: ChatRequest) -> tuple[list[ChatMessage], object, dict | None]:
    """规范化外部消息。

    优先使用 Prompt Bundle（严格渲染：输入变量校验 + 受限模板引擎 + 调用元数据），
    其次兼容旧版 prompt_template；均渲染为 system 消息。
    """
    messages = _normalize_messages(req.messages)
    tpl = None
    call_meta = None
    if req.prompt_bundle:
        bundle, rendered, call_meta = ctx.prompt_bundles.render(
            req.prompt_bundle.name, req.prompt_bundle.version,
            req.prompt_bundle.variables)
        tpl = bundle
        messages = [ChatMessage(role="system", content=rendered)]
    elif req.prompt_template or req.template_variables:
        name = req.prompt_template or "default"
        rendered, tpl = ctx.prompts.render(name, req.prompt_template_version,
                                           req.template_variables)
        messages = [ChatMessage(role="system", content=rendered)]
    return messages, tpl, call_meta


def _bundle_gen_params(tpl) -> dict | None:
    """从 Bundle 提取默认生成参数（temperature / max_tokens 等）"""
    return getattr(tpl, "generation_params", None) or None


def _resolve_structured(ctx, req: ChatRequest, cfg, bundle=None) -> tuple[StructuredFormat | None, dict | None]:
    """解析结构化输出格式与 schema（auto_select 依赖具体模型能力）。

    第一层验证：json_schema 模式必须在请求阶段携带完整 JSON Schema
    （由 pydantic_model 推导或直接提供），否则直接拒绝。
    Bundle 声明了 output_json_schema 且请求未显式要求结构化时，自动启用。
    """
    so_req = req.structured_output
    schema = so_req.json_schema if so_req else None
    fmt = None
    if so_req and so_req.format:
        fmt = so_req.format
    elif req.response_format:
        fmt, schema = _parse_openai_response_format(req.response_format)
        if schema is None and so_req:
            schema = so_req.json_schema
    else:
        if bundle is not None and bundle.output_json_schema:
            fmt = StructuredFormat.JSON_SCHEMA
            schema = bundle.output_json_schema
        else:
            fmt = ctx.structured.auto_select(cfg, bool(schema))
    if fmt == StructuredFormat.JSON_SCHEMA:
        schema = ctx.structured.validate_request_schema(
            schema, so_req.pydantic_model if so_req else None)
    return fmt, schema


def _build_provider_request(ctx, req: ChatRequest, cfg, messages, fmt, schema,
                            gen_params: dict | None = None) -> ProviderRequest:
    """内部领域模型 -> 供应商无关的 ProviderRequest（Bundle 生成参数作为兜底）"""
    spec = ctx.structured.build_spec(fmt, schema)
    gen = gen_params or {}
    temperature = (req.temperature if req.temperature is not None
                   else gen.get("temperature", cfg.temperature))
    max_tokens = (req.max_tokens if req.max_tokens is not None
                  else (req.max_completion_tokens
                        if req.max_completion_tokens is not None
                        else gen.get("max_tokens", cfg.max_tokens)))
    return ProviderRequest(
        model_name=cfg.model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=req.top_p,
        frequency_penalty=req.frequency_penalty,
        presence_penalty=req.presence_penalty,
        logit_bias=req.logit_bias,
        seed=req.seed,
        stop=req.stop,
        user=req.user,
        structured_output=spec,
        timeout=cfg.timeout,
    )


def _prepare(ctx, req: ChatRequest):
    """非路由路径：按 req.model（或 Bundle 默认模型）解析配置并构建 ProviderRequest。

    返回 (cfg, tpl, schema, provider_req, call_meta, rendered_system)
    """
    bundle = None
    model_name = req.model
    if req.prompt_bundle:
        bundle = ctx.prompt_bundles.get(req.prompt_bundle.name,
                                        req.prompt_bundle.version)
        if not model_name and bundle.default_model:
            model_name = bundle.default_model
    try:
        cfg = ctx.models.get(model_name)
    except KeyError:
        raise HTTPException(status_code=404,
                            detail={"message": f"模型不存在: {model_name}",
                                    "code": "model_not_found"})
    # 按模型独立限流：解析到实际模型后检查（含 Bundle 默认模型），超限抛 429
    raise_model_rate_limit(ctx, cfg.name)

    messages, tpl, call_meta = _resolve_messages(ctx, req)
    fmt, schema = _resolve_structured(ctx, req, cfg, bundle)
    gen_params = _bundle_gen_params(tpl)
    provider_req = _build_provider_request(ctx, req, cfg, messages, fmt, schema, gen_params)
    rendered = messages[0].content if (call_meta and messages) else None
    return cfg, tpl, schema, provider_req, call_meta, rendered


# ---- 智能路由辅助 ----

def _build_routing_request(req: ChatRequest) -> RoutingRequest:
    """构造路由请求：显式要求 + 由请求自动推导的能力要求（streaming/structured）"""
    route = req.route
    caps = set(route.required_capabilities or [])
    if req.stream:
        caps.add(Capability.STREAMING)
    so_req = req.structured_output
    if so_req:
        if so_req.format == StructuredFormat.JSON_SCHEMA or so_req.json_schema:
            caps.add(Capability.JSON_SCHEMA)
        elif so_req.format == StructuredFormat.JSON_OBJECT:
            caps.add(Capability.JSON_OBJECT)
    elif req.response_format:
        rtype = req.response_format.get("type")
        if rtype == "json_schema":
            caps.add(Capability.JSON_SCHEMA)
        elif rtype == "json_object":
            caps.add(Capability.JSON_OBJECT)
    return route.model_copy(update={"required_capabilities": sorted(caps, key=lambda c: c.value)})


def _routing_builder(ctx, req: ChatRequest, messages: list[ChatMessage],
                     gen_params: dict | None = None, bundle=None):
    """按候选模型构建 ProviderRequest（结构化格式按各模型能力解析）"""
    def build(cfg):
        fmt, schema = _resolve_structured(ctx, req, cfg, bundle)
        return _build_provider_request(ctx, req, cfg, messages, fmt, schema, gen_params)
    return build


def _routing_summary(decision: RoutingDecision) -> dict:
    """响应中携带的路由决策摘要（完整详情见 /v1/routes/{id}）"""
    return {"decision_id": decision.decision_id,
            "chosen": decision.chosen,
            "weights": decision.weights,
            "summary": decision.summary}


def _raise_no_suitable(decision: RoutingDecision):
    raise HTTPException(status_code=400,
                        detail={"message": decision.summary, "code": "no_suitable_model"})


def _link_decision(decision: RoutingDecision, trace_id: str, req: ChatRequest) -> None:
    """关联路由决策与调用追踪：trace_id / run_id / step_id 互引"""
    decision.trace_id = trace_id
    decision.run_id = req.run_id
    decision.step_id = req.step_id


def _build_trace(
    *,
    trace_id: str,
    logical_model: str = "",
    actual_model: str = "",
    provider: str | None = None,
    candidates: list[str] | None = None,
    rejected_candidates: list[dict] | None = None,
    route_reason: str | None = None,
    prompt_name: str | None = None,
    prompt_version: str | None = None,
    prompt_hash: str | None = None,
    prompt_type: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    total_tokens: int = 0,
    queue_latency_ms: float = 0.0,
    route_latency_ms: float = 0.0,
    ttft_ms: float = 0.0,
    generation_latency_ms: float = 0.0,
    total_latency_ms: float = 0.0,
    attempt: int = 1,
    retries: int = 0,
    fallbacks: int = 0,
    timeout_budget_ms: float = 0.0,
    finish_reason: str | None = None,
    terminal_state: str = "",
    validation_result: str | None = None,
    messages_count: int = 0,
    content_preview: str = "",
    error_code: str | None = None,
    error_message: str | None = None,
    http_status: int | None = None,
    provider_request_id: str | None = None,
    error_category: str | None = None,
    input_cost: float = 0.0,
    output_cost: float = 0.0,
    cached_cost: float = 0.0,
    total_cost: float = 0.0,
    run_id: str | None = None,
    step_id: str | None = None,
    call_id: str | None = None,
    decision_id: str | None = None,
) -> TraceRecord:
    return TraceRecord(
        # 1. 关联标识
        trace_id=trace_id,
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
        run_id=run_id,
        step_id=step_id,
        call_id=call_id,
        decision_id=decision_id,
        # 2. 路由信息
        logical_model=logical_model,
        actual_model=actual_model,
        provider=provider,
        candidates=candidates or [],
        rejected_candidates=rejected_candidates or [],
        route_reason=route_reason,
        # 3. Prompt 信息
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
        prompt_type=prompt_type,
        # 4. Token 用量
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        # 5. 延迟分解
        queue_latency_ms=queue_latency_ms,
        route_latency_ms=route_latency_ms,
        ttft_ms=ttft_ms,
        generation_latency_ms=generation_latency_ms,
        total_latency_ms=total_latency_ms,
        # 6. 弹性信息
        attempt=attempt,
        retries=retries,
        fallbacks=fallbacks,
        timeout_budget_ms=timeout_budget_ms,
        # 7. 结果信息
        finish_reason=finish_reason,
        terminal_state=terminal_state,
        validation_result=validation_result,
        messages_count=messages_count,
        content_preview=content_preview[:500],
        # 8. 错误信息
        error_code=error_code,
        error_message=error_message,
        http_status=http_status,
        provider_request_id=provider_request_id,
        error_category=error_category,
        # 9. 成本估算
        input_cost=input_cost,
        output_cost=output_cost,
        cached_cost=cached_cost,
        total_cost=total_cost,
    )


async def _save_failure_trace(
    ctx, req: ChatRequest, trace_id: str, exc: BaseException, *,
    terminal_state: str = "error",
    logical_model: str = "",
    actual_model: str = "",
    provider: str | None = None,
    candidates: list[str] | None = None,
    decision_id: str | None = None,
    route_reason: str | None = None,
    messages_count: int = 0,
    **prompt_fields,
) -> None:
    """失败调用也写入 trace，并填充 error_code / error_category / http_status 等错误字段。

    与成功路径共用同一 trace_id，保证一次调用在失败时调用链仍完整可追溯。
    """
    http_status, code, category = 500, "internal_error", "unknown"
    message = str(exc)
    if isinstance(exc, GatewayError):
        http_status = exc.status_code
        code = exc.code
        category = (exc.stage.value if isinstance(exc.stage, ErrorStage)
                    else str(exc.stage))
        message = exc.message
    await ctx.traces.save(_build_trace(
        trace_id=trace_id,
        run_id=req.run_id,
        step_id=req.step_id,
        decision_id=decision_id,
        logical_model=logical_model,
        actual_model=actual_model,
        provider=provider,
        candidates=candidates or [],
        route_reason=route_reason,
        prompt_name=prompt_fields.get("prompt_name"),
        prompt_version=prompt_fields.get("prompt_version"),
        prompt_hash=prompt_fields.get("prompt_hash"),
        prompt_type=prompt_fields.get("prompt_type"),
        messages_count=messages_count,
        terminal_state=terminal_state,
        error_code=code,
        error_message=message,
        http_status=http_status,
        error_category=category,
    ))


def _split_cost(cfg, input_tokens: int, output_tokens: int,
                total_cost: float) -> tuple[float, float]:
    """按细粒度价格拆分输入/输出成本；不可用时按 4:6 近似"""
    if cfg.input_price_per_million or cfg.output_price_per_million:
        input_cost = (input_tokens / 1_000_000) * cfg.input_price_per_million
        output_cost = (output_tokens / 1_000_000) * cfg.output_price_per_million
    else:
        input_cost = total_cost * 0.4
        output_cost = total_cost * 0.6
    return input_cost, output_cost


def _extract_prompt_fields(tpl, call_meta: dict | None) -> dict:
    """从 call_meta（Bundle）或 tpl（旧模板）提取 prompt 字段，优先 bundle"""
    if call_meta:
        return {
            "prompt_name": call_meta.get("name"),
            "prompt_version": call_meta.get("version"),
            "prompt_hash": call_meta.get("content_hash"),
            "prompt_type": "bundle",
        }
    if tpl:
        return {
            "prompt_name": tpl.name,
            "prompt_version": getattr(tpl, "version", None),
            "prompt_hash": None,
            "prompt_type": "template",
        }
    return {}


def _validation_result_str(executed) -> str | None:
    """根据执行结果推导 validation_result"""
    if executed is None or executed.schema is None:
        return None
    if executed.validated is not None:
        return "passed"
    if executed.structured is not None:
        return "repaired"
    return "failed"


def _chunk(trace_id: str, created: int, model: str, *, choices: list,
           usage: dict | None = None, extra: dict | None = None) -> dict:
    """构造 OpenAI chat.completion.chunk 流事件"""
    chunk = {
        "id": f"chatcmpl-{trace_id}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None:
        chunk["usage"] = usage
    if extra:
        chunk.update(extra)
    return chunk


@router.post("/v1/chat/completions", summary="OpenAI Chat Completions 兼容调用（同步或流式）")
async def chat_completions(req: ChatRequest, request: Request):
    """请求/响应与 OpenAI Chat Completions 对齐；stream=true 时返回 SSE 流式响应"""
    ctx = _ctx(request)
    # trace_id 在最外层生成，确保同步/流式/路由/非路由各分支贯通同一 trace_id
    trace_id = uuid.uuid4().hex[:16]
    if req.stream:
        return await _chat_stream(ctx, req, trace_id)
    return await _chat_sync(ctx, req, trace_id)


# ============================================================
# Responses API（OpenAI Responses v1 兼容）
#
# 设计原则：API Layer 做协议翻译，内部全部复用 Chat Completions 执行链路
#   请求：ResponsesRequest -> ChatRequest  (输入/字段名映射)
#   执行：复用 _chat_sync / _chat_stream  （含重试、fallback、结构化输出、trace）
#   响应：ChatResponse -> ResponsesResponse (输出格式重排)
# ============================================================

def _responses_to_chat_request(rreq: ResponsesRequest) -> ChatRequest:
    """Responses API 请求 -> Chat Completions 请求（协议翻译）"""
    # 1. input -> messages
    messages: list[ChatMessage] = []
    if rreq.instructions:
        messages.append(ChatMessage(role="system", content=rreq.instructions))
    if isinstance(rreq.input, str):
        messages.append(ChatMessage(role="user", content=rreq.input))
    elif isinstance(rreq.input, list):
        for m in rreq.input:
            messages.append(ChatMessage(role=m.role, content=m.content))

    # 2. text.format -> response_format（结构化输出透传）
    response_format: dict | None = None
    if rreq.text and rreq.text.format:
        response_format = rreq.text.format

    return ChatRequest(
        model=rreq.model,
        messages=messages,
        temperature=rreq.temperature,
        top_p=rreq.top_p,
        max_completion_tokens=rreq.max_output_tokens,
        stream=rreq.stream,
        stop=rreq.stop,
        user=rreq.user,
        frequency_penalty=rreq.frequency_penalty,
        presence_penalty=rreq.presence_penalty,
        seed=rreq.seed,
        response_format=response_format,
        structured_output=rreq.structured_output,
        retry_config=rreq.retry_config,
        route=rreq.route,
        run_id=rreq.run_id,
        step_id=rreq.step_id,
    )


def _chat_response_to_responses(chat_resp: ChatResponse) -> ResponsesResponse:
    """Chat Completions 响应 -> Responses API 响应（协议翻译）"""
    # 从 choices 中提取内容
    output_text = ""
    output_items: list[ResponsesOutputItem] = []
    if chat_resp.choices:
        msg = chat_resp.choices[0].message
        output_text = msg.content
        output_items.append(ResponsesOutputItem(
            type="message",
            role="assistant",
            content=[{"type": "text", "text": msg.content}],
        ))

    return ResponsesResponse(
        id=chat_resp.id,
        object="response",
        created=chat_resp.created,
        model=chat_resp.model,
        requested_model=chat_resp.requested_model,
        status="completed",
        output=output_items,
        output_text=output_text,
        usage=ResponsesUsage(
            input_tokens=chat_resp.usage.prompt_tokens,
            output_tokens=chat_resp.usage.completion_tokens,
            total_tokens=chat_resp.usage.total_tokens,
        ),
        cost=chat_resp.cost,
        latency_ms=chat_resp.latency_ms,
        retries=chat_resp.retries,
        trace_id=chat_resp.trace_id,
        run_id=chat_resp.run_id,
        step_id=chat_resp.step_id,
        structured_output=chat_resp.structured_output,
        routing=chat_resp.routing,
    )


@router.post("/v1/responses", summary="OpenAI Responses API 兼容调用（同步或流式）")
async def create_response(req: ResponsesRequest, request: Request):
    """Responses API 兼容入口：在 API Layer 翻译为 ChatRequest 复用内部执行链路"""
    # 协议翻译：Responses -> Chat Completions
    chat_req = _responses_to_chat_request(req)

    if req.stream:
        # 流式：复用 chat stream 生成器，再逐事件翻译为 Responses 事件格式
        return await _responses_stream(req, chat_req, request)

    # 同步：复用 chat sync 执行链路，再翻译响应格式
    ctx = _ctx(request)
    trace_id = uuid.uuid4().hex[:16]
    chat_resp = await _chat_sync(ctx, chat_req, trace_id)
    return _chat_response_to_responses(chat_resp)


async def _responses_stream(req: ResponsesRequest, chat_req: ChatRequest, request: Request):
    """Responses 流式调用：内部复用 chat stream，出口翻译事件格式

    Responses 流式事件类型（简化兼容）：
      - response.created
      - response.output_text.delta
      - response.completed（含 usage）
    """
    ctx = _ctx(request)
    trace_id = uuid.uuid4().hex[:16]
    created = int(time.time())

    # 获取 chat stream 的生成器
    chat_stream_resp = await _chat_stream(ctx, chat_req, trace_id)
    # StreamingResponse 的 body_iterator 就是底层生成器
    chat_gen = chat_stream_resp.body_iterator

    async def gen():
        full_text = ""
        usage_info: dict | None = None
        try:
            # response.created 事件
            yield _sse({
                "type": "response.created",
                "response": {
                    "id": f"resp_{trace_id}",
                    "object": "response",
                    "created": created,
                    "model": "",
                    "status": "in_progress",
                },
            })
            async for chunk in chat_gen:
                # chunk 是 bytes，解析 SSE 行
                text = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
                for line in text.strip().split("\n\n"):
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if payload == "[DONE]":
                        continue
                    try:
                        evt = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    # 跳过错误和终端事件（Chat Completions 格式）
                    if "error" in evt:
                        yield _sse({
                            "type": "response.failed",
                            "error": evt["error"],
                        })
                        continue
                    if evt.get("object") == "chat.completion.chunk":
                        choices = evt.get("choices") or []
                        if choices:
                            delta = (choices[0].get("delta") or {}).get("content", "")
                            if delta:
                                full_text += delta
                                yield _sse({
                                    "type": "response.output_text.delta",
                                    "delta": delta,
                                })
                        if evt.get("usage"):
                            usage_info = evt["usage"]
            # response.completed 事件
            resp = {
                "id": f"resp_{trace_id}",
                "object": "response",
                "created": created,
                "model": "",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": full_text}],
                    }
                ],
                "output_text": full_text,
                "usage": {
                    "input_tokens": (usage_info or {}).get("prompt_tokens", 0),
                    "output_tokens": (usage_info or {}).get("completion_tokens", 0),
                    "total_tokens": (usage_info or {}).get("total_tokens", 0),
                },
                "trace_id": trace_id,
            }
            yield _sse({"type": "response.completed", "response": resp})
            yield SSE_DONE
        except Exception as e:
            yield _sse({
                "type": "response.failed",
                "error": {"message": str(e), "code": "internal_error"},
            })
            yield SSE_DONE

    return StreamingResponse(gen(), media_type="text/event-stream")


async def _chat_sync(ctx, req: ChatRequest, trace_id: str) -> ChatResponse:
    created = int(time.time())

    if req.route:
        return await _chat_sync_routed(ctx, req, trace_id, created)

    try:
        cfg, tpl, schema, provider_req, call_meta, rendered = _prepare(ctx, req)
    except GatewayError as e:
        raise HTTPException(status_code=e.status_code,
                            detail={"message": e.message, "code": e.code})
    if call_meta:
        await ctx.prompt_bundles.persist_call(call_meta, rendered)

    so_req = req.structured_output
    model_ref = so_req.pydantic_model if so_req else None
    max_repair = so_req.max_repair_attempts if so_req else 3

    # 基准执行器：重试/fallback 由 CallController 统一负责，输出做双层校验
    timeout_budget_ms = ((req.retry_config.timeout if req.retry_config
                          else cfg.timeout) * 1000.0)
    try:
        executed = await ctx.normal_executor.execute(
            cfg, provider_req, schema=schema, model_ref=model_ref,
            max_repair_attempts=max_repair, retry_cfg=req.retry_config)
    except GatewayError as e:
        # 失败调用同样落 trace，填充 error_code/error_category/http_status
        await _save_failure_trace(
            ctx, req, trace_id, e,
            logical_model=cfg.name, actual_model=cfg.model_name,
            provider=cfg.provider,
            candidates=[cfg.name] + cfg.fallback_models,
            messages_count=len(provider_req.messages),
            **_extract_prompt_fields(tpl, call_meta))
        raise HTTPException(status_code=e.status_code,
                            detail={"message": e.message, "code": e.code})
    result = executed.result
    latency_ms = result.latency_ms or 0.0
    parsed = executed.validated if executed.validated is not None else executed.structured

    total_cost = cfg.calculate_cost(result.usage.input_tokens, result.usage.output_tokens)
    input_cost, output_cost = _split_cost(cfg, result.usage.input_tokens,
                                          result.usage.output_tokens, total_cost)
    prompt_fields = _extract_prompt_fields(tpl, call_meta)
    call_id = uuid.uuid4().hex[:16]
    await ctx.traces.save(_build_trace(
        trace_id=trace_id,
        run_id=req.run_id,
        step_id=req.step_id,
        call_id=call_id,
        logical_model=cfg.name,
        actual_model=result.model_used,
        provider=cfg.provider,
        candidates=[cfg.name] + cfg.fallback_models,
        prompt_name=prompt_fields.get("prompt_name"),
        prompt_version=prompt_fields.get("prompt_version"),
        prompt_hash=prompt_fields.get("prompt_hash"),
        prompt_type=prompt_fields.get("prompt_type"),
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cached_tokens=result.usage.cached_tokens,
        reasoning_tokens=result.usage.reasoning_tokens,
        total_tokens=result.usage.total_tokens,
        total_latency_ms=latency_ms,
        generation_latency_ms=latency_ms,
        attempt=result.retries + 1,
        retries=result.retries,
        fallbacks=1 if result.status == CallStatus.FALLBACK else 0,
        timeout_budget_ms=timeout_budget_ms,
        finish_reason=result.finish_reason or None,
        terminal_state="normal" if result.status == CallStatus.SUCCESS
        or result.status == CallStatus.FALLBACK else "error",
        validation_result=_validation_result_str(executed),
        messages_count=len(provider_req.messages),
        content_preview=result.content,
        error_code=result.error_code,
        error_message="; ".join(result.errors) if result.errors else None,
        error_category=result.error_stage,
        provider_request_id=result.provider_request_id,
        input_cost=input_cost,
        output_cost=output_cost,
        total_cost=total_cost,
    ))

    # 内部领域模型 -> OpenAI Chat Completions 响应格式
    return ChatResponse(
        id=f"chatcmpl-{trace_id}",
        created=created,
        model=result.model_used,                      # resolved：实际使用的上游模型
        requested_model=cfg.name,                     # 调用方请求的模型别名
        choices=[OpenAIChoice(
            message=OpenAIChatCompletionMessage(content=result.content),
            finish_reason=result.finish_reason or None,
        )],
        usage=OpenAIUsage(
            prompt_tokens=result.usage.input_tokens,
            completion_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
        ),
        cost=total_cost,
        latency_ms=result.latency_ms or latency_ms,
        retries=result.retries,
        status=result.status,
        trace_id=trace_id,
        run_id=req.run_id,
        step_id=req.step_id,
        prompt_template=tpl.name if tpl else None,
        prompt_template_version=tpl.version if tpl else None,
        structured_output=parsed,
    )


async def _chat_sync_routed(ctx, req: ChatRequest, trace_id: str, created: int) -> ChatResponse:
    """路由模式同步调用：能力路由决策 -> 执行 -> 出口校验 -> OpenAI 响应"""
    rreq = _build_routing_request(req)
    decision = ctx.routing_caller.plan(rreq)
    _link_decision(decision, trace_id, req)
    # 按模型独立限流：路由模式在选中模型后检查，超限抛 429
    if decision.chosen:
        raise_model_rate_limit(ctx, decision.chosen)
    if not [c for c in decision.candidates if not c.excluded]:
        await ctx.routing_store.save(decision)
        await _save_failure_trace(
            ctx, req, trace_id,
            GatewayError(decision.summary, status_code=400,
                         code="no_suitable_model", stage=ErrorStage.ROUTING),
            logical_model=decision.chosen or "",
            candidates=[c.model for c in decision.candidates],
            decision_id=decision.decision_id,
            route_reason=decision.summary)
        _raise_no_suitable(decision)
    await ctx.routing_store.save(decision)

    messages, tpl, call_meta = _resolve_messages(ctx, req)
    if call_meta:
        await ctx.prompt_bundles.persist_call(call_meta, messages[0].content)
    builder = _routing_builder(ctx, req, messages,
                               gen_params=_bundle_gen_params(tpl),
                               bundle=tpl if call_meta else None)

    started = time.perf_counter()
    try:
        result, decision = await ctx.routing_caller.execute_sync(decision, builder,
                                                                 req.retry_config)
        # execute_sync 可能返回新 decision 对象，需要重新关联
        _link_decision(decision, trace_id, req)
    except NoSuitableModel as e:
        _link_decision(e.decision, trace_id, req)
        await ctx.routing_store.save(e.decision)
        await _save_failure_trace(
            ctx, req, trace_id, e,
            logical_model=e.decision.chosen or "",
            candidates=[c.model for c in e.decision.candidates],
            decision_id=e.decision.decision_id,
            route_reason=e.decision.summary)
        _raise_no_suitable(e.decision)
    except AllCandidatesFailed as e:
        _link_decision(e.decision, trace_id, req)
        await ctx.routing_store.save(e.decision)
        await _save_failure_trace(
            ctx, req, trace_id, e,
            logical_model=e.decision.chosen or "",
            candidates=[c.model for c in e.decision.candidates],
            decision_id=e.decision.decision_id,
            route_reason=e.decision.summary)
        raise HTTPException(status_code=502,
                            detail={"message": e.message, "code": "all_candidates_failed"})
    latency_ms = (time.perf_counter() - started) * 1000

    chosen_cfg = ctx.models.get(decision.chosen)
    _, schema = _resolve_structured(ctx, req, chosen_cfg, bundle=tpl if call_meta else None)
    so_req = req.structured_output
    model_ref = so_req.pydantic_model if so_req else None
    max_repair = so_req.max_repair_attempts if so_req else 3
    parsed = None
    if schema or model_ref:
        try:
            raw, validated = ctx.structured.validate_dual(
                result.content, schema, model_ref, max_repair)
        except GatewayError as e:
            raise HTTPException(status_code=e.status_code,
                                detail={"message": e.message, "code": e.code})
        parsed = validated if validated is not None else raw

    total_cost = chosen_cfg.calculate_cost(result.usage.input_tokens, result.usage.output_tokens)
    input_cost, output_cost = _split_cost(chosen_cfg, result.usage.input_tokens,
                                          result.usage.output_tokens, total_cost)
    prompt_fields = _extract_prompt_fields(tpl, call_meta)
    all_candidates = [c.model for c in decision.candidates]
    rejected = [
        {"model": c.model, "reasons": c.reasons, "score": c.score}
        for c in decision.candidates if c.excluded
    ]
    validation_result = None
    if schema or model_ref:
        if parsed is not None and validated is not None:
            validation_result = "passed"
        elif parsed is not None:
            validation_result = "repaired"
        else:
            validation_result = "failed"
    call_id = uuid.uuid4().hex[:16]
    await ctx.traces.save(_build_trace(
        trace_id=trace_id,
        run_id=req.run_id,
        step_id=req.step_id,
        call_id=call_id,
        decision_id=decision.decision_id,
        logical_model=decision.chosen or "",
        actual_model=result.model_used,
        provider=chosen_cfg.provider,
        candidates=all_candidates,
        rejected_candidates=rejected,
        route_reason=decision.summary,
        prompt_name=prompt_fields.get("prompt_name"),
        prompt_version=prompt_fields.get("prompt_version"),
        prompt_hash=prompt_fields.get("prompt_hash"),
        prompt_type=prompt_fields.get("prompt_type"),
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cached_tokens=result.usage.cached_tokens,
        reasoning_tokens=result.usage.reasoning_tokens,
        total_tokens=result.usage.total_tokens,
        route_latency_ms=decision.latency_ms or 0.0,
        total_latency_ms=latency_ms,
        generation_latency_ms=result.latency_ms or 0.0,
        attempt=result.retries + 1,
        retries=result.retries,
        fallbacks=1 if result.status == CallStatus.FALLBACK else 0,
        timeout_budget_ms=((req.retry_config.timeout if req.retry_config
                            else chosen_cfg.timeout) * 1000.0),
        finish_reason=result.finish_reason or None,
        terminal_state="normal" if result.status == CallStatus.SUCCESS
        or result.status == CallStatus.FALLBACK else "error",
        validation_result=validation_result,
        messages_count=len(messages),
        content_preview=result.content,
        error_code=result.error_code,
        error_message="; ".join(result.errors) if result.errors else None,
        error_category=result.error_stage,
        provider_request_id=result.provider_request_id,
        input_cost=input_cost,
        output_cost=output_cost,
        total_cost=total_cost,
    ))
    decision.latency_ms = decision.latency_ms or latency_ms
    await ctx.routing_store.save(decision)

    return ChatResponse(
        id=f"chatcmpl-{trace_id}",
        created=created,
        model=result.model_used,                      # resolved：实际使用的上游模型
        requested_model=decision.chosen,              # 调用方路由选中的模型别名
        choices=[OpenAIChoice(
            message=OpenAIChatCompletionMessage(content=result.content),
            finish_reason=result.finish_reason or None,
        )],
        usage=OpenAIUsage(
            prompt_tokens=result.usage.input_tokens,
            completion_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
        ),
        cost=total_cost,
        latency_ms=result.latency_ms or latency_ms,
        retries=result.retries,
        status=result.status,
        trace_id=trace_id,
        run_id=req.run_id,
        step_id=req.step_id,
        decision_id=decision.decision_id,
        prompt_template=tpl.name if tpl else None,
        prompt_template_version=tpl.version if tpl else None,
        structured_output=parsed,
        routing=_routing_summary(decision),
    )


async def _chat_stream(ctx, req: ChatRequest, trace_id: str):
    """流式调用：以 OpenAI chat.completion.chunk 格式返回 SSE，最后以 data: [DONE] 结束。

    统一终态原则：流仅以 正常完成 / 错误终止 / 用户取消 三种方式结束，
    且通过 stream_terminal 事件显式标记唯一终态。
    """
    if req.route:
        return await _chat_stream_routed(ctx, req, trace_id)

    try:
        cfg, tpl, schema, provider_req, call_meta, rendered = _prepare(ctx, req)
        provider = ctx.registry.create(cfg)
    except (GatewayError, ValueError) as e:
        if isinstance(e, GatewayError):
            status_code, code, message = e.status_code, e.code, e.message
        else:
            status_code, code, message = 500, "internal_error", str(e)
        raise HTTPException(status_code=status_code,
                            detail={"message": message, "code": code})
    if call_meta:
        await ctx.prompt_bundles.persist_call(call_meta, rendered)
    so_req = req.structured_output
    model_ref = so_req.pydantic_model if so_req else None
    max_repair = so_req.max_repair_attempts if so_req else 3
    created = int(time.time())
    call_id = uuid.uuid4().hex[:16]
    # chunk extra 携带 run_id / step_id 便于客户端按 Loop 关联
    chunk_extra_link = {"run_id": req.run_id, "step_id": req.step_id}

    async def gen():
        session = StreamSession()
        accumulated = ""
        usage = UsageInfo()
        json_parser = StreamingJsonParser()   # 流式 JSON 增量解析（不完整片段不校验）
        started = time.perf_counter()
        ttft_ms = 0.0
        prompt_fields = _extract_prompt_fields(tpl, call_meta)
        try:
            async for evt in provider.stream(provider_req):
                session.add_event(evt)
                if evt.delta:
                    if not ttft_ms:
                        ttft_ms = (time.perf_counter() - started) * 1000
                    accumulated += evt.delta
                    json_parser.feed(evt.delta)
                    yield _sse(_chunk(trace_id, created, cfg.model_name,
                                      choices=[{"index": 0,
                                                "delta": {"content": evt.delta},
                                                "finish_reason": None}]))
                if evt.tool_calls:
                    yield _sse(_chunk(trace_id, created, cfg.model_name,
                                      choices=[{"index": 0,
                                                "delta": {"tool_calls": [
                                                    t.model_dump() for t in evt.tool_calls]},
                                                "finish_reason": None}]))
                if evt.usage:
                    usage = evt.usage
            session.add_event(StreamEvent(type=StreamEventType.DONE))

            # 出口：仅流结束后执行最终完整 Schema 校验（含有限修复 + 双层验证）
            parsed = None
            if schema or model_ref:
                try:
                    raw, validated = ctx.structured.validate_dual(
                        accumulated, schema, model_ref, max_repair)
                    parsed = validated if validated is not None else raw
                except GatewayError as e:
                    await _save_failure_trace(
                        ctx, req, trace_id, e,
                        logical_model=cfg.name, actual_model=cfg.model_name,
                        provider=cfg.provider,
                        candidates=[cfg.name] + cfg.fallback_models,
                        messages_count=len(provider_req.messages),
                        **prompt_fields)
                    session.mark_terminal(StreamTerminalState.ERROR, reason=e.message)
                    yield _sse(to_openai_error(e.status_code, e.message, e.code))
                    yield _sse(session.terminal.model_dump())
                    yield SSE_DONE
                    return
            session.mark_terminal(StreamTerminalState.NORMAL)

            latency_ms = (time.perf_counter() - started) * 1000
            total_cost = cfg.calculate_cost(usage.input_tokens, usage.output_tokens)
            input_cost, output_cost = _split_cost(cfg, usage.input_tokens,
                                                  usage.output_tokens, total_cost)
            validation_result = None
            if schema or model_ref:
                if parsed is not None and validated is not None:
                    validation_result = "passed"
                elif parsed is not None:
                    validation_result = "repaired"
                else:
                    validation_result = "failed"
            await ctx.traces.save(_build_trace(
                trace_id=trace_id,
                run_id=req.run_id,
                step_id=req.step_id,
                call_id=call_id,
                logical_model=cfg.name,
                actual_model=cfg.model_name,
                provider=cfg.provider,
                candidates=[cfg.name] + cfg.fallback_models,
                prompt_name=prompt_fields.get("prompt_name"),
                prompt_version=prompt_fields.get("prompt_version"),
                prompt_hash=prompt_fields.get("prompt_hash"),
                prompt_type=prompt_fields.get("prompt_type"),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_tokens=usage.cached_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                total_tokens=usage.total_tokens,
                ttft_ms=ttft_ms,
                total_latency_ms=latency_ms,
                generation_latency_ms=latency_ms - ttft_ms,
                timeout_budget_ms=((req.retry_config.timeout if req.retry_config
                                    else cfg.timeout) * 1000.0),
                finish_reason="stop",
                terminal_state="normal",
                validation_result=validation_result,
                messages_count=len(provider_req.messages),
                content_preview=accumulated,
                input_cost=input_cost,
                output_cost=output_cost,
                total_cost=total_cost,
            ))

            # 结束块：finish_reason
            yield _sse(_chunk(trace_id, created, cfg.model_name,
                              choices=[{"index": 0, "delta": {},
                                        "finish_reason": "stop"}]))
            # 用量块（OpenAI 风格 usage + 网关扩展 + 增量解析预览）
            yield _sse(_chunk(trace_id, created, cfg.model_name, choices=[],
                              usage={"prompt_tokens": usage.input_tokens,
                                     "completion_tokens": usage.output_tokens,
                                     "total_tokens": usage.total_tokens},
                              extra={"requested_model": cfg.name, "cost": total_cost,
                                     "latency_ms": latency_ms, "trace_id": trace_id,
                                     "run_id": req.run_id, "step_id": req.step_id,
                                     "structured_output": parsed,
                                     "structured_preview": (json_parser.preview
                                                            if json_parser.complete else None)}))
            # 唯一终态标记 + SSE 结束符
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE
        except asyncio.CancelledError:
            session.mark_terminal(StreamTerminalState.CANCELLED, reason="用户取消")
            await _save_failure_trace(
                ctx, req, trace_id,
                GatewayError("用户取消", status_code=499, code="stream_cancelled",
                             stage=ErrorStage.STREAMING),
                logical_model=cfg.name, actual_model=cfg.model_name,
                provider=cfg.provider,
                candidates=[cfg.name] + cfg.fallback_models,
                messages_count=len(provider_req.messages),
                terminal_state="cancelled",
                **prompt_fields)
            raise
        except GatewayError as e:
            await _save_failure_trace(
                ctx, req, trace_id, e,
                logical_model=cfg.name, actual_model=cfg.model_name,
                provider=cfg.provider,
                candidates=[cfg.name] + cfg.fallback_models,
                messages_count=len(provider_req.messages),
                **prompt_fields)
            session.mark_terminal(StreamTerminalState.ERROR, reason=e.message)
            yield _sse(to_openai_error(e.status_code, e.message, e.code))
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE
        except Exception as e:
            await _save_failure_trace(
                ctx, req, trace_id, e,
                logical_model=cfg.name, actual_model=cfg.model_name,
                provider=cfg.provider,
                candidates=[cfg.name] + cfg.fallback_models,
                messages_count=len(provider_req.messages),
                **prompt_fields)
            session.mark_terminal(StreamTerminalState.ERROR, reason=str(e))
            yield _sse(to_openai_error(500, str(e), "internal_error"))
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE

    return StreamingResponse(gen(), media_type="text/event-stream")


async def _chat_stream_routed(ctx, req: ChatRequest, trace_id: str):
    """路由模式流式调用：决策在首 Token 前持久化；首 Token 后错误即终止，禁止拼接"""
    rreq = _build_routing_request(req)
    decision = ctx.routing_caller.plan(rreq)
    _link_decision(decision, trace_id, req)
    # 按模型独立限流：路由模式在选中模型后检查，超限抛 429
    if decision.chosen:
        raise_model_rate_limit(ctx, decision.chosen)
    if not [c for c in decision.candidates if not c.excluded]:
        await ctx.routing_store.save(decision)
        await _save_failure_trace(
            ctx, req, trace_id,
            GatewayError(decision.summary, status_code=400,
                         code="no_suitable_model", stage=ErrorStage.ROUTING),
            logical_model=decision.chosen or "",
            candidates=[c.model for c in decision.candidates],
            decision_id=decision.decision_id,
            route_reason=decision.summary)
        _raise_no_suitable(decision)
    await ctx.routing_store.save(decision)          # 首 Token 前持久化决策

    messages, tpl, call_meta = _resolve_messages(ctx, req)
    if call_meta:
        await ctx.prompt_bundles.persist_call(call_meta, messages[0].content)
    builder = _routing_builder(ctx, req, messages,
                               gen_params=_bundle_gen_params(tpl),
                               bundle=tpl if call_meta else None)
    so_req = req.structured_output
    model_ref = so_req.pydantic_model if so_req else None
    max_repair = so_req.max_repair_attempts if so_req else 3
    created = int(time.time())
    call_id = uuid.uuid4().hex[:16]

    async def gen():
        session = StreamSession()
        accumulated = ""
        usage = UsageInfo()
        json_parser = StreamingJsonParser()
        started = time.perf_counter()
        ttft_ms = 0.0
        prompt_fields = _extract_prompt_fields(tpl, call_meta)
        try:
            async for evt in ctx.routing_caller.stream(decision, builder,
                                                       req.retry_config):
                session.add_event(evt)
                if evt.delta:
                    if not ttft_ms:
                        ttft_ms = (time.perf_counter() - started) * 1000
                    accumulated += evt.delta
                    json_parser.feed(evt.delta)
                    yield _sse(_chunk(trace_id, created, decision.model_used or "",
                                      choices=[{"index": 0,
                                                "delta": {"content": evt.delta},
                                                "finish_reason": None}]))
                if evt.tool_calls:
                    yield _sse(_chunk(trace_id, created, decision.model_used or "",
                                      choices=[{"index": 0,
                                                "delta": {"tool_calls": [
                                                    t.model_dump() for t in evt.tool_calls]},
                                                "finish_reason": None}]))
                if evt.usage:
                    usage = evt.usage
            session.add_event(StreamEvent(type=StreamEventType.DONE))

            # 仅流结束后执行最终完整 Schema 校验（有限修复 + 双层验证）
            chosen_cfg = ctx.models.get(decision.chosen)
            _, schema = _resolve_structured(ctx, req, chosen_cfg,
                                            bundle=tpl if call_meta else None)
            parsed = None
            if schema or model_ref:
                try:
                    raw, validated = ctx.structured.validate_dual(
                        accumulated, schema, model_ref, max_repair)
                    parsed = validated if validated is not None else raw
                except GatewayError as e:
                    decision.outcome = "failed"
                    await ctx.routing_store.save(decision)
                    await _save_failure_trace(
                        ctx, req, trace_id, e,
                        logical_model=decision.chosen or "",
                        actual_model=chosen_cfg.model_name,
                        provider=chosen_cfg.provider,
                        candidates=[c.model for c in decision.candidates],
                        decision_id=decision.decision_id,
                        route_reason=decision.summary,
                        messages_count=len(messages),
                        **prompt_fields)
                    session.mark_terminal(StreamTerminalState.ERROR, reason=e.message)
                    yield _sse(to_openai_error(e.status_code, e.message, e.code))
                    yield _sse(session.terminal.model_dump())
                    yield SSE_DONE
                    return
            session.mark_terminal(StreamTerminalState.NORMAL)

            latency_ms = (time.perf_counter() - started) * 1000
            decision.latency_ms = latency_ms
            total_cost = chosen_cfg.calculate_cost(usage.input_tokens, usage.output_tokens)
            input_cost, output_cost = _split_cost(chosen_cfg, usage.input_tokens,
                                                  usage.output_tokens, total_cost)
            all_candidates = [c.model for c in decision.candidates]
            rejected = [
                {"model": c.model, "reasons": c.reasons, "score": c.score}
                for c in decision.candidates if c.excluded
            ]
            validation_result = None
            if schema or model_ref:
                if parsed is not None and validated is not None:
                    validation_result = "passed"
                elif parsed is not None:
                    validation_result = "repaired"
                else:
                    validation_result = "failed"
            await ctx.traces.save(_build_trace(
                trace_id=trace_id,
                run_id=req.run_id,
                step_id=req.step_id,
                call_id=call_id,
                decision_id=decision.decision_id,
                logical_model=decision.chosen or "",
                actual_model=chosen_cfg.model_name,
                provider=chosen_cfg.provider,
                candidates=all_candidates,
                rejected_candidates=rejected,
                route_reason=decision.summary,
                prompt_name=prompt_fields.get("prompt_name"),
                prompt_version=prompt_fields.get("prompt_version"),
                prompt_hash=prompt_fields.get("prompt_hash"),
                prompt_type=prompt_fields.get("prompt_type"),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_tokens=usage.cached_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                total_tokens=usage.total_tokens,
                route_latency_ms=decision.latency_ms or 0.0,
                total_latency_ms=latency_ms,
                generation_latency_ms=latency_ms - ttft_ms,
                ttft_ms=ttft_ms,
                timeout_budget_ms=((req.retry_config.timeout if req.retry_config
                                    else chosen_cfg.timeout) * 1000.0),
                finish_reason="stop",
                terminal_state="normal",
                validation_result=validation_result,
                messages_count=len(messages),
                content_preview=accumulated,
                input_cost=input_cost,
                output_cost=output_cost,
                total_cost=total_cost,
            ))
            await ctx.routing_store.save(decision)

            yield _sse(_chunk(trace_id, created, chosen_cfg.model_name,
                              choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]))
            yield _sse(_chunk(trace_id, created, chosen_cfg.model_name, choices=[],
                              usage={"prompt_tokens": usage.input_tokens,
                                     "completion_tokens": usage.output_tokens,
                                     "total_tokens": usage.total_tokens},
                              extra={"requested_model": decision.chosen,
                                     "routing": _routing_summary(decision),
                                     "cost": total_cost, "latency_ms": latency_ms,
                                     "trace_id": trace_id,
                                     "run_id": req.run_id, "step_id": req.step_id,
                                     "decision_id": decision.decision_id,
                                     "structured_output": parsed,
                                     "structured_preview": (json_parser.preview
                                                            if json_parser.complete else None)}))
            # 唯一终态标记 + SSE 结束符
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE
        except asyncio.CancelledError:
            session.mark_terminal(StreamTerminalState.CANCELLED, reason="用户取消")
            await _save_failure_trace(
                ctx, req, trace_id,
                GatewayError("用户取消", status_code=499, code="stream_cancelled",
                             stage=ErrorStage.STREAMING),
                logical_model=decision.chosen or "",
                actual_model=decision.model_used or "",
                provider=(ctx.models.get(decision.chosen).provider
                          if decision.chosen else None),
                candidates=[c.model for c in decision.candidates],
                decision_id=decision.decision_id,
                route_reason=decision.summary,
                messages_count=len(messages),
                terminal_state="cancelled",
                **prompt_fields)
            raise
        except NoSuitableModel as e:
            _link_decision(e.decision, trace_id, req)
            await ctx.routing_store.save(e.decision)
            await _save_failure_trace(
                ctx, req, trace_id, e,
                logical_model=decision.chosen or "",
                actual_model=decision.model_used or "",
                provider=(ctx.models.get(decision.chosen).provider
                          if decision.chosen else None),
                candidates=[c.model for c in decision.candidates],
                decision_id=decision.decision_id,
                route_reason=decision.summary,
                messages_count=len(messages),
                **prompt_fields)
            session.mark_terminal(StreamTerminalState.ERROR, reason=e.message)
            yield _sse(to_openai_error(400, e.message, "no_suitable_model"))
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE
        except AllCandidatesFailed as e:
            _link_decision(e.decision, trace_id, req)
            await ctx.routing_store.save(e.decision)
            await _save_failure_trace(
                ctx, req, trace_id, e,
                logical_model=decision.chosen or "",
                actual_model=decision.model_used or "",
                provider=(ctx.models.get(decision.chosen).provider
                          if decision.chosen else None),
                candidates=[c.model for c in decision.candidates],
                decision_id=decision.decision_id,
                route_reason=decision.summary,
                messages_count=len(messages),
                **prompt_fields)
            session.mark_terminal(StreamTerminalState.ERROR, reason=e.message)
            yield _sse(to_openai_error(502, e.message, "all_candidates_failed"))
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE
        except StreamTerminatedError as e:
            await ctx.routing_store.save(decision)
            await _save_failure_trace(
                ctx, req, trace_id, e,
                logical_model=decision.chosen or "",
                actual_model=decision.model_used or "",
                provider=(ctx.models.get(decision.chosen).provider
                          if decision.chosen else None),
                candidates=[c.model for c in decision.candidates],
                decision_id=decision.decision_id,
                route_reason=decision.summary,
                messages_count=len(messages),
                **prompt_fields)
            session.mark_terminal(StreamTerminalState.ERROR, reason=e.message)
            yield _sse(to_openai_error(e.status_code, e.message, e.code))
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE
        except Exception as e:
            await _save_failure_trace(
                ctx, req, trace_id, e,
                logical_model=decision.chosen or "",
                actual_model=decision.model_used or "",
                provider=(ctx.models.get(decision.chosen).provider
                          if decision.chosen else None),
                candidates=[c.model for c in decision.candidates],
                decision_id=decision.decision_id,
                route_reason=decision.summary,
                messages_count=len(messages),
                **prompt_fields)
            session.mark_terminal(StreamTerminalState.ERROR, reason=str(e))
            yield _sse(to_openai_error(500, str(e), "internal_error"))
            yield _sse(session.terminal.model_dump())
            yield SSE_DONE

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/v1/traces/{trace_id}", summary="按 trace_id 查询调用记录")
async def get_trace(trace_id: str, request: Request):
    ctx = _ctx(request)
    rec = await ctx.traces.get(trace_id)
    if not rec:
        raise HTTPException(status_code=404,
                            detail={"message": f"Trace 不存在: {trace_id}",
                                    "code": "trace_not_found"})
    return rec


@router.get("/v1/traces", summary="分页查询调用记录")
async def list_traces(request: Request,
                      limit: int = Query(50, ge=1, le=500),
                      status: str | None = Query(None, description="按状态过滤"),
                      model: str | None = Query(None, description="按逻辑或实际模型过滤"),
                      prompt_name: str | None = Query(None, description="按 Prompt 名称过滤"),
                      terminal_state: str | None = Query(None, description="按终态过滤"),
                      run_id: str | None = Query(None, description="按业务运行 ID 过滤"),
                      step_id: str | None = Query(None, description="按步骤 ID 过滤")):
    ctx = _ctx(request)
    return await ctx.traces.list(limit=limit, status=status, model=model,
                                 prompt_name=prompt_name, terminal_state=terminal_state,
                                 run_id=run_id, step_id=step_id)


@router.get("/v1/models", summary="列出可用模型")
async def list_models(request: Request):
    ctx = _ctx(request)
    return [
        {"name": m.name, "model_name": m.model_name, "provider": m.provider,
         "supports_json_schema": m.supports_json_schema,
         "supports_json_object": m.supports_json_object,
         "fallback_models": m.fallback_models}
        for m in ctx.models.all()
    ]


@router.get("/v1/prompts", summary="列出 Prompt 模板及版本")
async def list_prompts(request: Request):
    return _ctx(request).prompts.list_templates()


@router.post("/v1/prompts", summary="新增/更新 Prompt 模板（版本控制）")
async def save_prompt(tpl: PromptTemplate, request: Request):
    _ctx(request).prompts.save(tpl)
    return {"ok": True, "name": tpl.name, "version": tpl.version}


# ---- 多模型适配与智能路由 API ----

@router.get("/v1/capabilities", summary="能力注册表检索（按能力/支持程度/适配器多维查询）")
async def query_capabilities(request: Request,
                             capability: str | None = Query(None, description="能力类型"),
                             support: str | None = Query(None, description="支持程度 full/partial/none"),
                             adapter: str | None = Query(None, description="适配器类型")):
    ctx = _ctx(request)
    cap = sup = None
    if capability:
        try:
            cap = Capability(capability)
        except ValueError:
            raise HTTPException(status_code=400,
                                detail={"message": f"未知能力: {capability}",
                                        "code": "invalid_capability"})
    if support:
        try:
            sup = CapabilitySupport(support)
        except ValueError:
            raise HTTPException(status_code=400,
                                detail={"message": f"未知支持程度: {support}",
                                        "code": "invalid_support"})
    return ctx.capabilities.query(capability=cap, support=sup, adapter=adapter)


@router.post("/v1/router/explain", summary="路由决策解释（仅规划，不执行调用）")
async def explain_route(route: RoutingRequest, request: Request):
    ctx = _ctx(request)
    decision = ctx.routing_caller.plan(route)
    await ctx.routing_store.save(decision)
    return decision.model_dump(mode="json")


@router.get("/v1/routes", summary="路由决策日志（分页查询）")
async def list_routes(request: Request,
                      limit: int = Query(50, ge=1, le=500),
                      outcome: str | None = Query(None, description="按执行结果过滤")):
    return await _ctx(request).routing_store.list(limit=limit, outcome=outcome)


@router.get("/v1/routes/{decision_id}", summary="单条路由决策详情")
async def get_route(decision_id: str, request: Request):
    rec = await _ctx(request).routing_store.get(decision_id)
    if not rec:
        raise HTTPException(status_code=404,
                            detail={"message": f"路由决策不存在: {decision_id}",
                                    "code": "route_not_found"})
    return rec


@router.get("/v1/router/eval", summary="路由策略离线评估指标")
async def eval_routes(request: Request,
                      limit: int = Query(500, ge=1, le=5000)):
    records = await _ctx(request).routing_store.list(limit=limit)
    return evaluate_decision_log(records)


# ---- Prompt Bundle 管理系统 API ----

@router.get("/v1/prompts/bundles", summary="列出全部 Prompt Bundle 及版本")
async def list_bundles(request: Request):
    mgr = _ctx(request).prompt_bundles
    return [{"name": name, "versions": mgr.versions(name)}
            for name in mgr.names()]


@router.get("/v1/prompts/bundles/{name}/diff", summary="Bundle 两个版本差异对比")
async def diff_bundles(name: str, request: Request,
                       v1: str = Query(...), v2: str = Query(...)):
    try:
        return _ctx(request).prompt_bundles.diff(name, v1, v2)
    except GatewayError as e:
        raise HTTPException(status_code=e.status_code,
                            detail={"message": e.message, "code": e.code})


@router.post("/v1/prompts/bundles/{name}/{version}/activate",
             summary="回滚/提升指定版本为生产")
async def activate_bundle(name: str, version: str, request: Request):
    try:
        bundle = _ctx(request).prompt_bundles.activate(name, version)
    except GatewayError as e:
        raise HTTPException(status_code=e.status_code,
                            detail={"message": e.message, "code": e.code})
    return {"ok": True, "name": bundle.name, "version": bundle.version,
            "status": bundle.status.value}


@router.get("/v1/prompts/bundles/{name}/{version}", summary="Bundle 指定版本详情")
async def get_bundle_version(name: str, version: str, request: Request):
    try:
        return _ctx(request).prompt_bundles.get(name, version).model_dump(mode="json")
    except GatewayError as e:
        raise HTTPException(status_code=e.status_code,
                            detail={"message": e.message, "code": e.code})


@router.get("/v1/prompts/bundles/{name}", summary="Bundle 详情（生产/测试中的最新版本）")
async def get_bundle(name: str, request: Request):
    try:
        return _ctx(request).prompt_bundles.get(name).model_dump(mode="json")
    except GatewayError as e:
        raise HTTPException(status_code=e.status_code,
                            detail={"message": e.message, "code": e.code})


@router.post("/v1/prompts/bundles", summary="新增/更新 Prompt Bundle")
async def save_bundle(bundle: PromptBundle, request: Request):
    _ctx(request).prompt_bundles.save(bundle)
    return {"ok": True, "name": bundle.name, "version": bundle.version,
            "status": bundle.status.value}


@router.get("/v1/prompts/calls", summary="模板调用记录（可回放，保留 90 天）")
async def list_prompt_calls(request: Request,
                            name: str | None = Query(None),
                            limit: int = Query(100, ge=1, le=1000)):
    return await _ctx(request).prompt_bundles.calls(name=name, limit=limit)


@router.get("/v1/prompts/calls/{call_id}", summary="单条模板调用记录（回放元数据）")
async def get_prompt_call(call_id: int, request: Request):
    rec = await _ctx(request).prompt_bundles.get_call(call_id)
    if not rec:
        raise HTTPException(status_code=404,
                            detail={"message": f"调用记录不存在: {call_id}",
                                    "code": "prompt_call_not_found"})
    return rec


# ---- Loop / Agent 调用链聚合 API ----

@router.get("/v1/runs/{run_id}", summary="按 run_id 聚合的 trace 摘要")
async def get_run(run_id: str, request: Request):
    ctx = _ctx(request)
    summary = await ctx.traces.get_run_summary(run_id)
    if not summary:
        raise HTTPException(status_code=404,
                            detail={"message": f"Run 不存在: {run_id}",
                                    "code": "run_not_found"})
    return summary


@router.get("/v1/runs/{run_id}/steps", summary="按 run_id 列出所有 step")
async def list_run_steps(run_id: str, request: Request,
                         limit: int = Query(100, ge=1, le=1000)):
    return await _ctx(request).traces.list_by_run(run_id, limit=limit)


@router.get("/v1/runs/{run_id}/steps/{step_id}", summary="单个 step 详情")
async def get_run_step(run_id: str, step_id: str, request: Request):
    records = await _ctx(request).traces.list_by_run(run_id, limit=1000)
    for rec in records:
        if rec.get("step_id") == step_id:
            return rec
    raise HTTPException(status_code=404,
                        detail={"message": f"Step 不存在: {step_id}",
                                "code": "step_not_found"})
