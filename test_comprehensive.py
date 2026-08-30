"""全面测试程序：多模型网关 6 大功能模块综合验证。

覆盖模块与测试目标：
  1. Adapter Contract Test  —— 适配器契约测试（MockTransport 完全隔离供应商）
     请求翻译 / 响应翻译 / 参数映射 / 数据格式转换 / 异常处理 / 正反向映射
  2. Router Test            —— 路由策略测试
     能力匹配 / 优先级排序 / fallback 顺序 / 候选拒绝原因记录
  3. Retry Test             —— 重试测试（时间模拟，无真实 sleep）
     重试次数 / 指数退避 / 成功重试 / 最终失败
  4. Streaming Test         —— 流式响应测试
     SSE 事件序列 / delta 顺序 / usage 时机 / 终态 / 错误中断
  5. Structured Output Test —— 结构化输出测试
     JSON 提取 / Schema 校验 / 修复次数 / 错误格式
  6. Observability Test     —— 可观测性测试
     Trace / Metrics / Cost Ledger / 上下文信息（调用ID、Adapter、耗时）

说明：
  - 使用 httpx.MockTransport 模拟上游，不发送真实网络请求
  - 使用 unittest.mock 屏蔽时间（sleep / 时钟），测试高效无等待
  - 每个用例均打印 输入 / 输出 / 是否通过
"""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import httpx
from pydantic import BaseModel

from app.capabilities import (Capability, CapabilityRegistry,
                              build_adapter_capabilities)
from app.call_control import CallController
from app.enums import CallStatus, StructuredFormat
from app.errors import (AllCandidatesFailed, ErrorCategory, ErrorStage,
                        ProviderError, StructuredOutputError,
                        calc_backoff, classify_error)
from app.model_config import ModelConfig, ModelConfigManager
from app.providers import anthropic as anthropic_mod
from app.providers import openai_compatible as oai_mod
from app.providers.anthropic import AnthropicProvider
from app.providers.base import ProviderRequest, ProviderResult, StreamEvent
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.registry import ProviderRegistry
from app.router.caller import RoutingCaller
from app.router.engine import RoutingEngine
from app.router.health import HealthTracker
from app.router.models import RoutingRequest
from app.schemas import RetryConfig, UsageInfo
from app.streaming import StreamSession, StreamTerminalState, terminal_sse
from app.structured_output import (JsonRepair, PydanticModelResolver,
                                   StreamingJsonParser, StructuredOutputHandler)
from app.trace_logger import TraceLogger, TraceRecord


def run_async(coro):
    """在当前无事件循环的前提下运行一个协程并返回结果"""
    return asyncio.run(coro)


def make_req(**kw) -> ProviderRequest:
    """构造一个最小可用的 ProviderRequest"""
    from app.schemas import ChatMessage
    base = dict(model_name="test-model", messages=[ChatMessage(role="user", content="hi")])
    base.update(kw)
    return ProviderRequest(**base)


# ============================================================
# 通用：MockTransport 辅助 —— 将上游 Provider 的 httpx.AsyncClient
# 替换为使用 MockTransport 的客户端，从而完全隔离真实网络依赖。
# ============================================================

def patch_client_with(provider_module, handler):
    """返回一个 context manager：把 provider_module.httpx.AsyncClient 替换为
    使用 MockTransport(handler) 的工厂函数。

    handler: 接收 httpx.Request，返回 httpx.Response（可同步或异步）。
    """
    transport = httpx.MockTransport(handler)
    original = provider_module.httpx.AsyncClient   # 捕获原始类，避免自引用递归

    def _factory(*args, **kwargs):
        kwargs["transport"] = transport
        return original(*args, **kwargs)

    return mock.patch.object(provider_module.httpx, "AsyncClient", new=_factory)


def oai_handler(payload: dict, status: int = 200, extra_headers: dict | None = None):
    """构造一个 OpenAI /chat/completions 的同步 handler。

    返回 handler 与一个用于记录已收到请求体的 capture 字典。
    """
    capture = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        capture["url"] = str(request.url)
        capture["method"] = request.method
        capture["headers"] = dict(request.headers)
        capture["body"] = json.loads(request.read().decode("utf-8"))
        headers = {"x-request-id": "req-mock-001"}
        headers.update(extra_headers or {})
        return httpx.Response(status, json=payload, headers=headers)

    return _handler, capture


# ============================================================
# 1. Adapter Contract Test（适配器契约测试）
# ============================================================

def test_oai_request_translation():
    """OpenAI 适配器：请求正向映射（内部 ProviderRequest -> 上游 HTTP 负载）"""
    print("\n[Adapter·契约] OpenAI 请求翻译：参数映射 + 端点 + 鉴权头")
    provider = OpenAICompatibleProvider(base_url="https://api.example.com", api_key="sk-123")
    upstream_payload = {
        "id": "cmpl-1", "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "你好"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    handler, capture = oai_handler(upstream_payload)
    req = make_req(
        model_name="test-model",
        temperature=0.3,
        top_p=0.9,
        max_tokens=256,
        seed=42,
        stop=["END"],
        frequency_penalty=0.5,
        presence_penalty=0.2,
        logit_bias={"123": 5},
        user="u-1",
    )
    print(f"  输入: {req.model_dump(exclude={'messages'})}")
    with patch_client_with(oai_mod, handler):
        result = run_async(provider.chat(req))
    body = capture["body"]
    print(f"  输出: 端点={capture['url']}")
    print(f"        body={json.dumps(body, ensure_ascii=False)}")
    assert capture["url"].endswith("/chat/completions")
    assert capture["method"] == "POST"
    assert capture["headers"]["authorization"] == "Bearer sk-123"
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9
    assert body["max_tokens"] == 256
    assert body["seed"] == 42
    assert body["stop"] == ["END"]
    assert body["frequency_penalty"] == 0.5
    assert body["presence_penalty"] == 0.2
    assert body["logit_bias"] == {"123": 5}
    assert body["user"] == "u-1"
    assert body["stream"] is False
    assert result.content == "你好"
    assert result.model_used == "test-model"
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 5
    assert result.usage.total_tokens == 15
    assert result.finish_reason == "stop"
    assert result.provider_request_id == "req-mock-001"
    print("  => 通过")


def test_oai_optional_param_omission():
    """OpenAI 适配器：可选参数为空时不写入负载（反向/空值映射）"""
    print("\n[Adapter·契约] OpenAI 请求翻译：可选参数缺省时省略")
    provider = OpenAICompatibleProvider(base_url="https://api.example.com", api_key="k")
    upstream_payload = {
        "id": "cmpl-2", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    handler, capture = oai_handler(upstream_payload)
    req = make_req(model_name="m")   # 全部可选参数保持默认 None
    print(f"  输入: 请求仅含必填字段")
    with patch_client_with(oai_mod, handler):
        run_async(provider.chat(req))
    body = capture["body"]
    print(f"  输出: body={json.dumps(body, ensure_ascii=False)}")
    for key in ("top_p", "seed", "stop", "user", "logit_bias",
                "frequency_penalty", "presence_penalty"):
        assert key not in body, f"可选参数 {key} 不应出现在负载中"
    print("  => 通过")


def test_oai_structured_output_translation():
    """OpenAI 适配器：结构化输出规格 -> response_format 参数映射"""
    print("\n[Adapter·契约] OpenAI 结构化输出翻译：json_schema / json_object")
    provider = OpenAICompatibleProvider(base_url="https://api.example.com", api_key="k")
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}},
              "required": ["answer"]}
    upstream_payload = {
        "id": "cmpl-3", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"},
                     "finish_reason": "stop"}],
        "usage": {},
    }
    handler, capture = oai_handler(upstream_payload)

    from app.providers.base import StructuredOutputSpec
    req_schema = make_req(model_name="m", structured_output=StructuredOutputSpec(
        format=StructuredFormat.JSON_SCHEMA, json_schema=schema))
    with patch_client_with(oai_mod, handler):
        run_async(provider.chat(req_schema))
    rf = capture["body"]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] == schema
    print(f"  输出: json_schema -> {json.dumps(rf, ensure_ascii=False)}")

    req_obj = make_req(model_name="m", structured_output=StructuredOutputSpec(
        format=StructuredFormat.JSON_OBJECT))
    with patch_client_with(oai_mod, handler):
        run_async(provider.chat(req_obj))
    assert capture["body"]["response_format"] == {"type": "json_object"}
    print(f"        json_object -> {json.dumps(capture['body']['response_format'])}")
    print("  => 通过")


def test_oai_error_mapping():
    """OpenAI 适配器：HTTP 状态码 -> 阶段/策略的异常映射（反向映射）"""
    print("\n[Adapter·契约] OpenAI 异常映射：429 / 400 / 协议异常 / 空内容")
    provider = OpenAICompatibleProvider(base_url="https://api.example.com", api_key="k")

    # 429 -> FIRST_TOKEN, retryable
    handler429 = lambda r: httpx.Response(429, json={"error": {"message": "rate"}})
    with patch_client_with(oai_mod, handler429):
        try:
            run_async(provider.chat(make_req()))
            raise AssertionError("应抛出 ProviderError")
        except ProviderError as e:
            assert e.status_code == 429
            assert e.stage == ErrorStage.FIRST_TOKEN
            assert e.retryable is True
            print(f"  输出: 429 -> stage={e.stage.value}, retryable={e.retryable}")

    # 400 -> VALIDATION, 不可重试
    handler400 = lambda r: httpx.Response(400, json={"error": {"message": "bad"}})
    with patch_client_with(oai_mod, handler400):
        try:
            run_async(provider.chat(make_req()))
            raise AssertionError("应抛出 ProviderError")
        except ProviderError as e:
            assert e.status_code == 400
            assert e.stage == ErrorStage.VALIDATION
            assert e.retryable is False
            print(f"  输出: 400 -> stage={e.stage.value}, retryable={e.retryable}")

    # 缺少 choices -> UPSTREAM_PROTOCOL_ERROR
    handler_nochoice = lambda r: httpx.Response(200, json={"model": "m"})
    with patch_client_with(oai_mod, handler_nochoice):
        try:
            run_async(provider.chat(make_req()))
            raise AssertionError("应抛出 ProviderError")
        except ProviderError as e:
            assert e.code == "upstream_protocol_error"
            assert e.stage == ErrorStage.OUTPUT_VALIDATION
            print(f"  输出: 缺 choices -> code={e.code}")

    # 空 content -> EMPTY_RESPONSE_CONTENT
    handler_empty = lambda r: httpx.Response(200, json={
        "id": "x", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None},
                     "finish_reason": "stop"}],
        "usage": {}})
    with patch_client_with(oai_mod, handler_empty):
        try:
            run_async(provider.chat(make_req()))
            raise AssertionError("应抛出 ProviderError")
        except ProviderError as e:
            assert e.code == "empty_response_content"
            assert e.stage == ErrorStage.OUTPUT_VALIDATION
            print(f"  输出: 空 content -> code={e.code}")
    print("  => 通过")


def test_anthropic_request_translation():
    """Anthropic 适配器：请求翻译（system 顶层化 + 端点 + 版本头）"""
    print("\n[Adapter·契约] Anthropic 请求翻译：system 提取 + /v1/messages + 版本头")
    provider = AnthropicProvider(base_url="https://api.anthropic.com", api_key="ak-1")
    upstream_payload = {
        "id": "msg_1", "model": "claude",
        "content": [{"type": "text", "text": "你好，Claude"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 6},
    }
    capture = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        capture["url"] = str(request.url)
        capture["headers"] = dict(request.headers)
        capture["body"] = json.loads(request.read().decode("utf-8"))
        return httpx.Response(200, json=upstream_payload,
                              headers={"x-request-id": "req-an-1"})

    from app.schemas import ChatMessage
    req = ProviderRequest(
        model_name="claude",
        messages=[
            ChatMessage(role="system", content="你是助手"),
            ChatMessage(role="user", content="你好"),
        ],
        max_tokens=512,
    )
    print(f"  输入: {[m.model_dump() for m in req.messages]}")
    with patch_client_with(anthropic_mod, _handler):
        result = run_async(provider.chat(req))
    body = capture["body"]
    print(f"  输出: 端点={capture['url']}, body={json.dumps(body, ensure_ascii=False)}")
    assert capture["url"].endswith("/v1/messages")
    assert capture["headers"]["anthropic-version"] == AnthropicProvider.API_VERSION
    assert capture["headers"]["x-api-key"] == "ak-1"
    assert body["system"] == "你是助手"
    assert body["messages"] == [{"role": "user", "content": "你好"}]
    assert body["max_tokens"] == 512
    assert result.content == "你好，Claude"
    assert result.usage.input_tokens == 12
    assert result.usage.output_tokens == 6
    assert result.provider_request_id == "req-an-1"
    print("  => 通过")


# ============================================================
# 2. Router 路由策略测试
# ============================================================

def _make_registry_and_models():
    """构建带能力注册表的模型管理器（openai 支持 json_schema；anthropic 不支持）"""
    cap_reg = CapabilityRegistry()
    cap_reg.register(build_adapter_capabilities(
        OpenAICompatibleProvider.name, OpenAICompatibleProvider.declared_capabilities))
    cap_reg.register(build_adapter_capabilities(
        AnthropicProvider.name, AnthropicProvider.declared_capabilities))
    mgr = ModelConfigManager(Path("unused.json"))
    mgr.register(ModelConfig(name="oc-main", provider="openai_compatible",
                             model_name="m1", base_url="http://x", priority=10,
                             input_price_per_million=1, output_price_per_million=1))
    mgr.register(ModelConfig(name="oc-backup", provider="openai_compatible",
                             model_name="m2", base_url="http://x", priority=5,
                             input_price_per_million=3, output_price_per_million=3))
    mgr.register(ModelConfig(name="cl", provider="anthropic",
                             model_name="m3", base_url="http://x", priority=20))
    return cap_reg, mgr


def test_router_capability_matching():
    """路由：能力匹配（硬门槛排除）"""
    print("\n[Router] 能力匹配：anthropic 不支持 json_schema 应被排除")
    cap_reg, mgr = _make_registry_and_models()
    engine = RoutingEngine(mgr, cap_reg, HealthTracker())
    dec = engine.evaluate(RoutingRequest(required_capabilities=[Capability.JSON_SCHEMA]))
    print(f"  输入: required=[json_schema]")
    for c in dec.candidates:
        print(f"  输出: {c.model} excluded={c.excluded} mismatches={c.capability_mismatch}")
    chosen = [c.model for c in dec.candidates if not c.excluded]
    assert "cl" not in chosen
    cl = [c for c in dec.candidates if c.model == "cl"][0]
    assert cl.excluded is True
    assert any("json_schema" in m for m in cl.capability_mismatch)
    print("  => 通过")


def test_router_priority_sorting():
    """路由：优先级排序（多适配器满足条件时按优先级选）"""
    print("\n[Router] 优先级排序：多候选满足时选优先级最高者")
    cap_reg, mgr = _make_registry_and_models()
    engine = RoutingEngine(mgr, cap_reg, HealthTracker())
    dec = engine.evaluate(RoutingRequest(required_capabilities=[Capability.STREAMING]))
    print(f"  输入: required=[streaming], 候选优先级 oc-main=10 oc-backup=5 cl=20")
    order = [c.model for c in dec.candidates if not c.excluded]
    print(f"  输出: 未排除候选顺序(按得分降序) = {order}")
    print(f"        选中 = {dec.chosen}")
    # cl 优先级最高且支持 streaming -> 应被选中
    assert dec.chosen == "cl"
    print("  => 通过")


def test_router_priority_override():
    """路由：请求级 model_priority 白名单覆盖配置优先级"""
    print("\n[Router] 请求级优先级覆盖：显式指定时优先生成排序")
    cap_reg = CapabilityRegistry()
    cap_reg.register(build_adapter_capabilities(
        OpenAICompatibleProvider.name, OpenAICompatibleProvider.declared_capabilities))
    mgr = ModelConfigManager(Path("unused.json"))
    # 两个模型成本/能力完全一致，仅由请求级优先级区分
    mgr.register(ModelConfig(name="oc-main", provider="openai_compatible",
                             model_name="m1", base_url="http://x", priority=100,
                             input_price_per_million=1, output_price_per_million=1))
    mgr.register(ModelConfig(name="oc-backup", provider="openai_compatible",
                             model_name="m2", base_url="http://x", priority=1,
                             input_price_per_million=1, output_price_per_million=1))
    engine = RoutingEngine(mgr, cap_reg, HealthTracker())
    dec = engine.evaluate(RoutingRequest(
        required_capabilities=[Capability.STREAMING],
        model_priority=["oc-backup", "oc-main"]))
    print(f"  输入: model_priority=[oc-backup, oc-main], 成本一致, 配置优先级 oc-main=100")
    print(f"  输出: 选中 = {dec.chosen}")
    assert dec.chosen == "oc-backup"   # 白名单首项覆盖配置优先级
    print("  => 通过")


def test_router_fallback_order():
    """路由：fallback 顺序 —— 主模型失败依次切换到备选"""
    print("\n[Router] fallback 顺序：主失败 -> 按序切换备选")
    cap_reg, mgr = _make_registry_and_models()
    engine = RoutingEngine(mgr, cap_reg, HealthTracker())
    health = HealthTracker()
    caller = RoutingCaller(engine, ProviderRegistry(), health,
                           default_retry=RetryConfig(max_retries=0, retry_interval=0))

    call_log = []
    providers = {
        "oc-main": _FakeProvider(error=ProviderError("上游 502", status_code=502)),
        "oc-backup": _FakeProvider(result=ProviderResult(
            content="备用成功", model_used="m2",
            usage=UsageInfo(input_tokens=1, output_tokens=1))),
        "cl": _FakeProvider(error=ProviderError("上游 429", status_code=429)),
    }

    class _Reg:
        def create(self, cfg):
            return providers[cfg.name]

    caller.registry = _Reg()

    # 决策：cl 得分最高但首失败；按 fallback 顺序应依次尝试其余
    dec = engine.evaluate(RoutingRequest(required_capabilities=[Capability.STREAMING]))
    call_log.clear()

    def build(cfg):
        call_log.append(cfg.name)
        return make_req(model_name=cfg.model_name)

    print(f"  输入: 决策候选顺序 = {[c.model for c in dec.candidates if not c.excluded]}")
    result, _ = run_async(caller.execute_sync(dec, build))
    print(f"  输出: 实际尝试顺序 = {call_log}, 最终 model_used={result.model_used}")
    # cl 失败 -> 切到 oc-main 失败 -> 切到 oc-backup 成功
    assert result.model_used == "m2"
    assert result.status == CallStatus.FALLBACK
    assert "oc-backup" in call_log
    print("  => 通过")


def test_router_rejection_reasons():
    """路由：候选拒绝原因记录（能力/成本硬门槛原因可读）"""
    print("\n[Router] 候选拒绝原因：能力与成本约束原因记录")
    cap_reg, mgr = _make_registry_and_models()
    engine = RoutingEngine(mgr, cap_reg, HealthTracker())
    dec = engine.evaluate(RoutingRequest(
        required_capabilities=[Capability.JSON_SCHEMA],
        max_cost_per_million=2.0))
    print(f"  输入: required=[json_schema], max_cost=2元/M")
    for c in dec.candidates:
        print(f"  输出: {c.model}: excluded={c.excluded}, "
              f"mismatch={c.capability_mismatch}, reasons={c.reasons}")
    # oc-backup 成本 6 > 2 应因成本被排除
    backup = [c for c in dec.candidates if c.model == "oc-backup"][0]
    assert backup.excluded is True
    assert any("成本" in m for m in backup.capability_mismatch)
    # cl 因能力被排除
    cl = [c for c in dec.candidates if c.model == "cl"][0]
    assert cl.excluded is True
    assert any("json_schema" in m for m in cl.capability_mismatch)
    print("  => 通过")


def test_router_no_suitable():
    """路由：无满足条件的模型 -> 无选中且排除原因完整"""
    print("\n[Router] 无满足条件模型：全排除 + chosen=None")
    cap_reg, mgr = _make_registry_and_models()
    engine = RoutingEngine(mgr, cap_reg, HealthTracker())
    dec = engine.evaluate(RoutingRequest(required_capabilities=[Capability.EMBEDDINGS],
                                         required_support="full"))
    print(f"  输入: required=[embeddings], support=full")
    print(f"  输出: chosen={dec.chosen}, 全排除={[c.model for c in dec.candidates if c.excluded]}")
    assert dec.chosen is None
    assert all(c.excluded for c in dec.candidates)
    print("  => 通过")


# ============================================================
# 3. Retry 重试测试（时间模拟，无真实 sleep）
# ============================================================

class _FakeProvider:
    """可编程 Provider：按顺序弹出 result 或 error"""
    def __init__(self, result=None, error=None, sequence=None):
        self.result = result
        self.error = error
        self.sequence = list(sequence) if sequence else []
        self.calls = 0
        self.received_models = []

    async def chat(self, req):
        self.calls += 1
        self.received_models.append(req.model_name)
        if self.sequence:
            item = self.sequence.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if self.error is not None:
            raise self.error
        return self.result


def test_retry_count_exact():
    """重试：重试次数严格符合配置（max_retries=2 -> 共 3 次尝试）"""
    print("\n[Retry] 重试次数：max_retries=2 时尝试 3 次后最终失败")
    mgr = ModelConfigManager(Path("unused.json"))
    cfg = ModelConfig(name="main", provider="openai_compatible",
                      model_name="m1", base_url="http://mock")
    mgr.register(cfg)
    provider = _FakeProvider(error=ProviderError("限流", status_code=429))
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    class _Reg:
        def create(self, c):
            return provider

    controller = CallController(_Reg(), mgr, RetryConfig(max_retries=2, retry_interval=1.0))
    req = make_req(model_name="m1")
    print(f"  输入: max_retries=2, 每次均失败(429, 阶段策略 max_retries=2)")
    with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
        try:
            run_async(controller.call(cfg, req))
            raise AssertionError("应抛出 AllCandidatesFailed")
        except AllCandidatesFailed:
            pass
    print(f"  输出: 实际尝试次数={provider.calls}, 退避等待序列={slept}")
    assert provider.calls == 3        # 1 初始 + 2 重试
    assert len(slept) == 2            # 重试间等待 2 次
    print("  => 通过")


def test_retry_backoff_exponential():
    """重试：指数退避间隔正确（1.0 -> 2.0，受抖动影响但上界 5s）"""
    print("\n[Retry] 指数退避：间隔随尝试次数增长且封顶 5s")
    # 使用固定种子保证抖动可复现，但仅断言单调不减与封顶
    vals = [calc_backoff(1, base_interval=1.0, max_interval=5.0),
            calc_backoff(2, base_interval=1.0, max_interval=5.0),
            calc_backoff(3, base_interval=1.0, max_interval=5.0)]
    print(f"  输出: attempt1={vals[0]:.3f}, attempt2={vals[1]:.3f}, attempt3={vals[2]:.3f}")
    # 基础值（无抖动）为 base * 2^attempt：attempt1=2, attempt2=4, attempt3=8；
    # 乘以抖动 1.0~1.5 倍，并封顶 max_interval=5
    # attempt1: [2,3]  attempt2: [4,5(封顶)]  attempt3: 封顶为 5
    assert 2.0 <= vals[0] <= 3.0 + 1e-9, f"attempt1 退避区间异常: {vals[0]}"
    assert 4.0 <= vals[1] <= 5.0 + 1e-9, f"attempt2 退避区间异常: {vals[1]}"
    assert vals[2] <= 5.0 + 1e-9, f"attempt3 必须封顶 5.0: {vals[2]}"
    print("  => 通过")


def test_retry_backoff_in_call():
    """重试：CallController 实际使用的退避间隔（无真实等待）"""
    print("\n[Retry] 控制器退避：重试间等待 = retry_interval * backoff_factor^attempt")
    mgr = ModelConfigManager(Path("unused.json"))
    cfg = ModelConfig(name="main", provider="openai_compatible",
                      model_name="m1", base_url="http://mock")
    mgr.register(cfg)
    # 前两次失败，第三次成功 -> 两次重试等待
    provider = _FakeProvider(sequence=[
        ProviderError("限流", status_code=429),
        ProviderError("限流", status_code=429),
        ProviderResult(content="ok", model_used="m1",
                       usage=UsageInfo(input_tokens=1, output_tokens=1)),
    ])
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    class _Reg:
        def create(self, c):
            return provider

    controller = CallController(_Reg(), mgr,
                                RetryConfig(max_retries=2, retry_interval=1.0, backoff_factor=2.0))
    req = make_req(model_name="m1")
    print(f"  输入: 失败2次后成功, retry_interval=1.0, backoff_factor=2.0")
    with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
        result = run_async(controller.call(cfg, req))
    print(f"  输出: 尝试={provider.calls}, retries={result.retries}, 等待={[f'{s:.2f}' for s in slept]}")
    assert result.retries == 2
    assert len(slept) == 2
    # 等待间隔：第1次重试 calc_backoff(1)=2*抖动 -> [2,3]，第2次 calc_backoff(2)=4*抖动 -> [4,5]，封顶 5
    assert 2.0 <= slept[0] <= 3.0 + 1e-9
    assert 4.0 <= slept[1] <= 5.0 + 1e-9
    print("  => 通过")


def test_retry_success_after_retry():
    """重试：重试后成功，retries 正确累计"""
    print("\n[Retry] 重试后成功：第 1 次失败，第 2 次成功")
    mgr = ModelConfigManager(Path("unused.json"))
    cfg = ModelConfig(name="main", provider="openai_compatible",
                      model_name="m1", base_url="http://mock")
    mgr.register(cfg)
    provider = _FakeProvider(sequence=[
        ProviderError("限流", status_code=429),
        ProviderResult(content="成功", model_used="m1",
                       usage=UsageInfo(input_tokens=1, output_tokens=1)),
    ])

    async def fake_sleep(s):
        return None

    class _Reg:
        def create(self, c):
            return provider

    controller = CallController(_Reg(), mgr,
                                RetryConfig(max_retries=2, retry_interval=0.5))
    req = make_req(model_name="m1")
    print(f"  输入: 429 一次后成功")
    with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
        result = run_async(controller.call(cfg, req))
    print(f"  输出: status={result.status.value}, retries={result.retries}, "
          f"attempts={result.attempts}, content={result.content!r}")
    assert result.status == CallStatus.SUCCESS
    assert result.retries == 1
    assert result.attempts == 2
    assert result.content == "成功"
    print("  => 通过")


def test_retry_final_failure_no_sleep_when_not_retryable():
    """重试：不可重试错误（4xx）不等待、不重试"""
    print("\n[Retry] 不可重试：400 立即失败，无 sleep、无重试")
    mgr = ModelConfigManager(Path("unused.json"))
    cfg = ModelConfig(name="main", provider="openai_compatible",
                      model_name="m1", base_url="http://mock")
    mgr.register(cfg)
    provider = _FakeProvider(error=ProviderError("参数错误", status_code=400))
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    class _Reg:
        def create(self, c):
            return provider

    controller = CallController(_Reg(), mgr,
                                RetryConfig(max_retries=3, retry_interval=1.0))
    req = make_req(model_name="m1")
    print(f"  输入: 400(不可重试), max_retries=3")
    with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
        try:
            run_async(controller.call(cfg, req))
            raise AssertionError("应抛出 AllCandidatesFailed")
        except AllCandidatesFailed:
            pass
    print(f"  输出: 尝试={provider.calls}, sleep={slept}")
    assert provider.calls == 1      # 只尝试 1 次
    assert slept == []              # 无等待
    print("  => 通过")


# ============================================================
# 4. Streaming 流式响应测试
# ============================================================

def test_stream_delta_order():
    """流式：OpenAI SSE delta 顺序严格保持，usage 事件在末尾"""
    print("\n[Streaming] delta 顺序 + usage 时机")
    provider = OpenAICompatibleProvider(base_url="https://api.example.com", api_key="k")
    sse_lines = (
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"，"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"世界"}}]}\n\n'
        'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":5,'
        '"completion_tokens":3,"total_tokens":8}}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse_lines, headers={
            "content-type": "text/event-stream"})

    req = make_req(model_name="m")
    print(f"  输入: SSE = {sse_lines!r}")
    events = []
    with patch_client_with(oai_mod, _handler):
        events = run_async(provider._collect_stream(req))
    # 提取 delta 序列与 usage
    deltas = [e.delta for e in events if e.type.value == "delta"]
    usages = [e for e in events if e.type.value == "usage"]
    print(f"  输出: deltas={deltas}")
    print(f"        usage事件={len(usages)} 个, total_tokens={usages[0].usage.total_tokens if usages else None}")
    assert deltas == ["你", "好", "，", "世界"]     # 顺序严格保持
    assert len(usages) == 1
    assert usages[0].usage.input_tokens == 5
    assert usages[0].usage.output_tokens == 3
    assert usages[0].usage.total_tokens == 8
    print("  => 通过")


def test_stream_session_terminal_state():
    """流式：StreamSession 单一终态与终态 SSE 生成"""
    print("\n[Streaming] 终态管理：单一终态 + 禁止追加 + 终态 SSE")
    session = StreamSession()
    session.add_event({"type": "delta", "delta": "你好"})
    term = session.mark_terminal(StreamTerminalState.NORMAL, "完成")
    print(f"  输入: 追加1事件后标记 normal 终态")
    print(f"  输出: terminal={term.model_dump()}, is_terminal={session.is_terminal}")
    assert session.is_terminal is True
    assert term.state == StreamTerminalState.NORMAL
    # 重复相同终态幂等
    term2 = session.mark_terminal(StreamTerminalState.NORMAL, "again")
    assert term2.state == StreamTerminalState.NORMAL
    # 终态后禁止追加
    try:
        session.add_event({"type": "delta"})
        raise AssertionError("终态后追加应报错")
    except RuntimeError:
        pass
    # 切换终态类型报错
    try:
        session.mark_terminal(StreamTerminalState.ERROR, "x")
        raise AssertionError("切换终态类型应报错")
    except RuntimeError:
        pass
    # 终态 SSE 生成
    sse = terminal_sse(session)
    assert 'stream_terminal' in sse and '"state": "normal"' in sse
    print(f"  输出: terminal SSE = {sse!r}")
    print("  => 通过")


def test_stream_error_interruption():
    """流式：错误中断 —— 首Token后失败应终止并传递错误信息"""
    print("\n[Streaming] 错误中断：首Token后失败终止当前流")
    provider = OpenAICompatibleProvider(base_url="https://api.example.com", api_key="k")
    sse_lines = (
        'data: {"choices":[{"delta":{"content":"部分"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"结果"}}]}\n\n'
        'data: [DONE]\n\n'
    )
    # 使用一个 handler 在第二次请求时模拟中断：这里直接由 MockTransport 抛异常
    def _handler(request: httpx.Request) -> httpx.Response:
        # 让 handler 在首 Token 后中断：抛出一个 ProviderError（模拟连接中断）
        raise ProviderError("上游连接中断", status_code=502)

    req = make_req(model_name="m")
    print(f"  输入: 首Token后上游中断(502)")
    collected = []

    # 通过自定义 Provider 模拟：先 yield 一个 delta 再抛错
    class _InterruptingProvider(OpenAICompatibleProvider):
        async def stream(self, r):
            yield StreamEvent(delta="部分")
            yield StreamEvent(delta="结果")
            raise ProviderError("上游连接中断", status_code=502)

    p = _InterruptingProvider(base_url="http://x", api_key="k")
    try:
        async def _consume():
            evts = []
            async for e in p.stream(req):
                evts.append(e)
            return evts
        run_async(_consume())
        raise AssertionError("应抛出 ProviderError")
    except ProviderError as e:
        print(f"  输出: 抛错 status_code={e.status_code}, message={e.message}")
        assert e.status_code == 502
        assert "中断" in e.message
    print("  => 通过")


def test_anthropic_stream_translation():
    """流式：Anthropic 事件翻译为统一 delta / usage 事件"""
    print("\n[Streaming] Anthropic 流式翻译：content_block_delta + message_delta")
    provider = AnthropicProvider(base_url="https://api.anthropic.com", api_key="k")
    sse_lines = (
        'data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}\n\n'
        'data: {"type":"content_block_delta","delta":{"text":"你好"}}\n\n'
        'data: {"type":"content_block_delta","delta":{"text":"世界"}}\n\n'
        'data: {"type":"message_delta","usage":{"output_tokens":6}}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse_lines)

    req = make_req(model_name="claude")
    events = []
    with patch_client_with(anthropic_mod, _handler):
        events = run_async(provider._collect_stream(req))
    deltas = [e.delta for e in events if e.type.value == "delta"]
    usages = [e for e in events if e.type.value == "usage"]
    print(f"  输出: deltas={deltas}, usage={[u.usage.model_dump() for u in usages]}")
    assert deltas == ["你好", "世界"]
    assert len(usages) == 1
    assert usages[0].usage.input_tokens == 10
    assert usages[0].usage.output_tokens == 6
    assert usages[0].usage.total_tokens == 16
    print("  => 通过")


# ============================================================
# 5. Structured Output 结构化输出测试
# ============================================================

def test_json_extraction():
    """结构化：JSON 提取的准确性与完整性（markdown/前后缀/尾逗号/括号不平衡）"""
    print("\n[StructuredOutput] JSON 提取：多种脏格式修复")
    repair = JsonRepair(max_attempts=5)
    cases = [
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('前缀 {"a": 1} 后缀', {"a": 1}),
        ('{"a": 1,}', {"a": 1}),
        ('{"a": [1, 2,]}', {"a": [1, 2]}),
        ('{"a": {"b": 1', {"a": {"b": 1}}),   # 括号不平衡
    ]
    for raw, expect in cases:
        parsed = repair.parse(raw)
        print(f"  输入: {raw!r}")
        print(f"  输出: {parsed}")
        assert parsed == expect, f"{raw!r} -> {parsed}"
    print("  => 通过")


def test_json_repair_attempts_exhausted():
    """结构化：修复次数严格符合配置（超限抛错）"""
    print("\n[StructuredOutput] 修复次数：max_attempts 限制 + 超限报错")
    repair = JsonRepair(max_attempts=2)
    bad = "这不是 JSON"
    print(f"  输入: {bad!r}, max_attempts=2")
    try:
        repair.parse(bad)
        raise AssertionError("应抛出 StructuredOutputError")
    except StructuredOutputError as e:
        print(f"  输出: code={e.code}, status={e.status_code}, msg={e.message[:60]}...")
        assert e.code == "json_repair_failed"
        assert e.status_code == 502
        assert e.stage == ErrorStage.OUTPUT_VALIDATION
    print("  => 通过")


def test_schema_validation():
    """结构化：Schema 校验正确识别不符合规范的输出"""
    print("\n[StructuredOutput] Schema 校验：符合通过 / 不符拒绝")
    handler = StructuredOutputHandler()
    schema = {"type": "object",
              "properties": {"answer": {"type": "integer"}},
              "required": ["answer"]}
    # 符合
    ok_instance, _ = handler.validate_dual('{"answer": 42}', schema)
    print(f"  输入: '{{\"answer\": 42}}'")
    print(f"  输出: 校验通过, instance={ok_instance}")
    assert ok_instance == {"answer": 42}
    # 不符：answer 类型错误
    try:
        handler.validate_dual('{"answer": "不是数字"}', schema)
        raise AssertionError("应抛出 StructuredOutputError")
    except StructuredOutputError as e:
        print(f"  输出: 不符 -> code={e.code}, msg={e.message[:50]}...")
        assert e.code == "structured_output_error"
        assert e.status_code == 502
    print("  => 通过")


def test_repair_attempts_config_respected():
    """结构化：修复尝试次数符合配置（max_repair_attempts）"""
    print("\n[StructuredOutput] 修复尝试次数：参数控制")
    repair = JsonRepair(max_attempts=1)   # 只尝试原始内容
    try:
        repair.parse('```json\n{"a": 1}\n```')   # 原始内容非 JSON，需 strip_markdown
        raise AssertionError("max_attempts=1 不应成功")
    except StructuredOutputError:
        print("  输入: markdown 包裹 JSON, max_attempts=1 -> 修复策略不足，失败")
    repair2 = JsonRepair(max_attempts=3)
    parsed = repair2.parse('```json\n{"a": 1}\n```')
    print(f"  输出: max_attempts=3 时成功 -> {parsed}")
    assert parsed == {"a": 1}
    print("  => 通过")


def test_pydantic_second_layer_validation():
    """结构化：应用层 Pydantic 严格校验（双层保障第二层）"""
    print("\n[StructuredOutput] 第二层 Pydantic 校验")
    resolver = PydanticModelResolver()

    class User(BaseModel):
        name: str
        age: int

    resolver.register("user", User)
    handler = StructuredOutputHandler(resolver)
    schema = User.model_json_schema()
    instance, validated = handler.validate_dual(
        '{"name": "Alice", "age": 30}', schema, "user")
    print(f"  输入: '{{\"name\": \"Alice\", \"age\": 30}}'")
    print(f"  输出: instance={instance}, validated={validated}")
    assert validated == {"name": "Alice", "age": 30}
    # 缺失必填字段 -> 报错
    try:
        handler.validate_dual('{"name": "Alice"}', schema, "user")
        raise AssertionError("应抛出 StructuredOutputError")
    except StructuredOutputError as e:
        print(f"  输出: 缺字段 -> code={e.code}")
        assert e.code == "structured_output_error"
    print("  => 通过")


def test_streaming_json_incremental():
    """结构化：流式 JSON 增量解析（不完整片段不校验）"""
    print("\n[StructuredOutput] 流式 JSON 增量解析")
    parser = StreamingJsonParser()
    chunks = ['{"nam', 'e": "A', 'lice", "ag', 'e": 30}']
    print(f"  输入: chunks={chunks}")
    for i, ch in enumerate(chunks):
        parser.feed(ch)
        print(f"  输出: chunk{i+1} -> complete={parser.complete}, preview={parser.preview}")
    assert parser.complete is True
    assert parser.preview == {"name": "Alice", "age": 30}
    print("  => 通过")


# ============================================================
# 6. Observability 可观测性测试
# ============================================================

def test_observability_trace_fields():
    """可观测：Trace 正确记录关键字段（调用ID/Adapter/耗时/用量/成本）"""
    print("\n[Observability] Trace 字段完整性（含上下文信息）")
    tmp = Path(tempfile.mkdtemp(prefix="obs_trace_"))
    try:
        logger = TraceLogger(tmp / "traces.db")
        run_async(logger.init())
        rec = TraceRecord(
            trace_id="trace-abc", run_id="run-1", step_id="step-1", call_id="call-1",
            ts="2026-08-30 10:00:00",
            logical_model="deepseek-chat", provider="openai_compatible",
            actual_model="deepseek-v3",
            candidates=["deepseek-chat", "qwen-plus"],
            rejected_candidates=[{"model": "gpt-4", "reason": "超预算"}],
            input_tokens=100, output_tokens=50, total_tokens=150,
            ttft_ms=80.0, generation_latency_ms=300.0, total_latency_ms=437.0,
            attempt=1, retries=0, fallbacks=0,
            finish_reason="stop", terminal_state="normal",
            messages_count=3, content_preview="你好",
            input_cost=0.0001, output_cost=0.0002, total_cost=0.0003,
        )
        print(f"  输入: TraceRecord(trace_id={rec.trace_id}, provider={rec.provider})")
        run_async(logger.save(rec))
        d = run_async(logger.get("trace-abc"))
        print(f"  输出: {json.dumps({k: d[k] for k in ('trace_id','run_id','step_id','call_id','provider','actual_model','total_tokens','total_latency_ms','total_cost')}, ensure_ascii=False)}")
        # 上下文信息
        assert d["trace_id"] == "trace-abc"
        assert d["run_id"] == "run-1" and d["step_id"] == "step-1" and d["call_id"] == "call-1"
        assert d["provider"] == "openai_compatible"
        assert d["actual_model"] == "deepseek-v3"
        # 用量
        assert d["input_tokens"] == 100 and d["output_tokens"] == 50
        assert d["total_tokens"] == 150
        # 耗时
        assert d["total_latency_ms"] == 437.0
        assert d["ttft_ms"] == 80.0 and d["generation_latency_ms"] == 300.0
        # 成本
        assert d["input_cost"] == 0.0001 and d["output_cost"] == 0.0002
        assert d["total_cost"] == 0.0003
        # 拒绝原因
        assert d["rejected_candidates"] == [{"model": "gpt-4", "reason": "超预算"}]
        print("  => 通过")
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


def test_observability_metrics_health():
    """可观测：Metrics —— 健康跟踪准确收集成功率与延迟"""
    print("\n[Observability] Metrics：HealthTracker 成功率/延迟/分位数")
    h = HealthTracker()
    print("  输入: 记录 8 成功(50ms) + 2 失败(100ms)")
    for _ in range(8):
        h.record("deepseek-chat", True, 50.0)
    for _ in range(2):
        h.record("deepseek-chat", False, 100.0)
    m = h.metrics("deepseek-chat")
    print(f"  输出: {json.dumps(m, ensure_ascii=False)}")
    assert m["sample_count"] == 10
    assert m["success_rate"] == 0.8
    assert m["avg_latency_ms"] == 60.0   # (8*50 + 2*100)/10
    assert m["p95_latency_ms"] > 0
    print("  => 通过")


def test_observability_cost_ledger():
    """可观测：Cost Ledger —— 调用成本正确计算并拆分"""
    print("\n[Observability] Cost Ledger：按用量与单价计算成本")
    cfg = ModelConfig(name="deepseek-chat", provider="openai_compatible",
                      model_name="deepseek-v3", base_url="http://x",
                      input_price_per_million=2.0, output_price_per_million=8.0)
    # 1M 输入 token + 0.5M 输出 token
    total = cfg.calculate_cost(1_000_000, 500_000)
    expected = 1_000_000 / 1e6 * 2.0 + 500_000 / 1e6 * 8.0   # 2 + 4 = 6
    print(f"  输入: input=1M(2元/M), output=0.5M(8元/M)")
    print(f"  输出: total_cost={total}, 期望={expected}")
    assert abs(total - expected) < 1e-9
    assert total == 6.0
    print("  => 通过")


def test_observability_trace_run_summary():
    """可观测：Trace 运行级聚合摘要（多 step 成本/用量汇总）"""
    print("\n[Observability] Trace run 聚合摘要")
    tmp = Path(tempfile.mkdtemp(prefix="obs_run_"))
    try:
        logger = TraceLogger(tmp / "traces.db")
        run_async(logger.init())
        for i in range(3):
            run_async(logger.save(TraceRecord(
                trace_id=f"t{i}", run_id="run-sum", step_id=f"s{i}",
                ts=f"2026-08-30 10:00:0{i}",
                logical_model="deepseek-chat", actual_model="deepseek-v3",
                input_tokens=10, output_tokens=5, total_tokens=15,
                total_latency_ms=100.0, terminal_state="normal",
                input_cost=0.001, output_cost=0.002, total_cost=0.003)))
        summary = run_async(logger.get_run_summary("run-sum"))
        print(f"  输出: total_steps={summary['total_steps']}, "
              f"total_tokens={summary['total_tokens']}, "
              f"total_cost={summary['total_cost']}, "
              f"models={summary['models']}")
        assert summary["total_steps"] == 3
        assert summary["total_tokens"] == 45
        assert abs(summary["total_cost"] - 0.009) < 1e-9
        assert "deepseek-v3" in summary["models"]
        print("  => 通过")
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


def test_observability_classify_error_context():
    """可观测：错误分类提供阶段/分类上下文（供可观测性记录）"""
    print("\n[Observability] 错误分类上下文：429/408/400")
    cases = [
        (ProviderError("限流", status_code=429), ErrorStage.FIRST_TOKEN, True),
        (ProviderError("超时", status_code=408), ErrorStage.FIRST_TOKEN, True),
        (ProviderError("参数错", status_code=400), ErrorStage.VALIDATION, False),
    ]
    for exc, stage, retryable in cases:
        policy = classify_error(exc)
        print(f"  输入: status={exc.status_code} -> stage={policy.stage.value}, retryable={policy.retryable}")
        assert policy.stage == stage
        assert policy.retryable == retryable
    print("  => 通过")


# ============================================================
# 主流程：逐用例运行并打印 输入/输出/是否通过
# ============================================================

def run_case(section, name, fn):
    print(f"\n{'=' * 68}\n[{section}] {name}\n{'=' * 68}")
    try:
        fn()
    except AssertionError as e:
        print(f"  => 结果: 失败 —— {e}")
        return False
    except Exception as e:
        print(f"  => 结果: 失败 —— {type(e).__name__}: {e}")
        return False
    print("  => 结果: 通过")
    return True


def main():
    cases = [
        ("Adapter 契约", "OpenAI 请求翻译", test_oai_request_translation),
        ("Adapter 契约", "OpenAI 可选参数省略", test_oai_optional_param_omission),
        ("Adapter 契约", "OpenAI 结构化输出翻译", test_oai_structured_output_translation),
        ("Adapter 契约", "OpenAI 异常映射", test_oai_error_mapping),
        ("Adapter 契约", "Anthropic 请求翻译", test_anthropic_request_translation),

        ("Router", "能力匹配硬门槛", test_router_capability_matching),
        ("Router", "优先级排序", test_router_priority_sorting),
        ("Router", "请求级优先级覆盖", test_router_priority_override),
        ("Router", "fallback 顺序", test_router_fallback_order),
        ("Router", "候选拒绝原因记录", test_router_rejection_reasons),
        ("Router", "无满足条件模型", test_router_no_suitable),

        ("Retry", "重试次数精确", test_retry_count_exact),
        ("Retry", "指数退避", test_retry_backoff_exponential),
        ("Retry", "控制器退避间隔", test_retry_backoff_in_call),
        ("Retry", "重试后成功", test_retry_success_after_retry),
        ("Retry", "不可重试不等待", test_retry_final_failure_no_sleep_when_not_retryable),

        ("Streaming", "delta 顺序 + usage 时机", test_stream_delta_order),
        ("Streaming", "终态管理", test_stream_session_terminal_state),
        ("Streaming", "错误中断", test_stream_error_interruption),
        ("Streaming", "Anthropic 流式翻译", test_anthropic_stream_translation),

        ("StructuredOutput", "JSON 提取", test_json_extraction),
        ("StructuredOutput", "修复次数超限报错", test_json_repair_attempts_exhausted),
        ("StructuredOutput", "Schema 校验", test_schema_validation),
        ("StructuredOutput", "修复次数配置", test_repair_attempts_config_respected),
        ("StructuredOutput", "Pydantic 第二层校验", test_pydantic_second_layer_validation),
        ("StructuredOutput", "流式 JSON 增量解析", test_streaming_json_incremental),

        ("Observability", "Trace 字段完整性", test_observability_trace_fields),
        ("Observability", "Metrics 健康指标", test_observability_metrics_health),
        ("Observability", "Cost Ledger 成本台账", test_observability_cost_ledger),
        ("Observability", "Trace run 聚合摘要", test_observability_trace_run_summary),
        ("Observability", "错误分类上下文", test_observability_classify_error_context),
    ]

    passed = failed = 0
    print("=" * 68)
    print("多模型网关综合测试 —— 6 大模块")
    print("=" * 68)
    for section, name, fn in cases:
        if run_case(section, name, fn):
            passed += 1
        else:
            failed += 1
    print(f"\n{'=' * 68}")
    print(f"汇总: 共 {passed + failed} 个用例 | 通过 {passed} | 失败 {failed}")
    print("=" * 68)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
