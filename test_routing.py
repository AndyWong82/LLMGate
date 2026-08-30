"""多模型适配与路由系统测试

覆盖:
  - 能力注册表: 适配器能力声明 / 多维检索 API
  - 路由引擎: 基于能力的候选评估 / 硬门槛排除 / 权重与原因
  - 路由解释接口 /v1/router/explain
  - 路由同步调用（含 fallback）与决策持久化
  - 路由流式调用: 首 Token 边界控制（首Token前失败可切换 / 首Token后失败终止禁止拼接）
  - 路由评估接口 /v1/router/eval
  - 错误分类 classify_error
  - Adapter 同步模式 chat_sync
"""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app import config as app_config
from app.capabilities import (Capability, CapabilityRegistry,
                              CapabilitySupport, build_adapter_capabilities)
from app.errors import ErrorCategory, ErrorStage, ProviderError, classify_error
from app.model_config import ModelConfig, ModelConfigManager
from app.providers.anthropic import AnthropicProvider
from app.providers.base import ProviderRequest, ProviderResult, StreamEvent
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.registry import ProviderRegistry
from app.router.engine import RoutingEngine
from app.router.health import HealthTracker
from app.router.models import RoutingRequest
from app.schemas import UsageInfo
from main import app


# ---------- 准备: 临时目录(DB/Prompt) + TestClient ----------
_tmp = Path(tempfile.mkdtemp(prefix="route_test_"))
_prompts = _tmp / "prompts"
_prompts.mkdir(parents=True)
for _f in (app_config.BASE_DIR / "config" / "prompts").glob("*.json"):
    shutil.copy(_f, _prompts / _f.name)
app_config.Settings.prompt_dir = _prompts
app_config.Settings.db_path = _tmp / "traces.db"


def run_async(coro):
    return asyncio.run(coro)


def http(client, method, path, payload=None):
    print(f"  输入: {method.upper()} {path}")
    if payload is not None:
        print(f"        请求体: {json.dumps(payload, ensure_ascii=False)}")
    resp = (client.post(path, json=payload) if payload is not None
            else getattr(client, method.lower())(path))
    print(f"  输出: 状态码 {resp.status_code}")
    try:
        print(f"        {json.dumps(resp.json(), ensure_ascii=False, indent=2)}")
    except Exception:
        print(f"        {resp.text}")
    return resp


def _set_settings(**kwargs):
    s = app.state.gateway.settings
    saved = {k: getattr(s, k) for k in kwargs}
    for k, v in kwargs.items():
        setattr(s, k, v)
    return saved


def _restore_settings(saved):
    for k, v in saved.items():
        setattr(app.state.gateway.settings, k, v)


def _make_cap_registry() -> CapabilityRegistry:
    cap_reg = CapabilityRegistry()
    cap_reg.register(build_adapter_capabilities(
        OpenAICompatibleProvider.name, OpenAICompatibleProvider.declared_capabilities))
    cap_reg.register(build_adapter_capabilities(
        AnthropicProvider.name, AnthropicProvider.declared_capabilities))
    return cap_reg


# ---------- 测试用例 ----------

def test_adapter_capability_declaration(client):
    cap_reg = _make_cap_registry()
    oc = cap_reg.get("openai_compatible")
    an = cap_reg.get("anthropic")
    assert oc.supports(Capability.STREAMING) == CapabilitySupport.FULL
    assert oc.supports(Capability.JSON_SCHEMA) == CapabilitySupport.FULL
    assert oc.supports(Capability.TOOL_CALLING) == CapabilitySupport.FULL
    assert an.supports(Capability.STREAMING) == CapabilitySupport.FULL
    assert an.supports(Capability.JSON_SCHEMA) == CapabilitySupport.NONE
    assert an.supports(Capability.TOOL_CALLING) == CapabilitySupport.FULL
    print("  => 适配器能力声明正确")


def test_capability_query_api(client):
    # 按能力类型检索
    rows = http(client, "get", "/v1/capabilities?capability=json_schema").json()
    names = {r["adapter"]: r["support"] for r in rows}
    assert names.get("openai_compatible") == "full"
    assert names.get("anthropic") == "none"
    # 按能力 + 支持程度检索
    rows2 = http(client, "get", "/v1/capabilities?capability=json_schema&support=full").json()
    assert len(rows2) == 1 and rows2[0]["adapter"] == "openai_compatible"
    # 无效能力 -> 400
    r = http(client, "get", "/v1/capabilities?capability=not_exist")
    assert r.status_code == 400


def test_engine_capability_gate(client=None):
    mgr = ModelConfigManager(Path("unused.json"))
    mgr.register(ModelConfig(name="oc", provider="openai_compatible",
                             model_name="m1", base_url="http://x"))
    mgr.register(ModelConfig(name="cl", provider="anthropic",
                             model_name="m2", base_url="http://x"))
    engine = RoutingEngine(mgr, _make_cap_registry(), HealthTracker())
    dec = engine.evaluate(RoutingRequest(required_capabilities=[Capability.JSON_SCHEMA]))
    print(f"  => 决策: {dec.summary}")
    assert dec.chosen == "oc"
    excluded = [c.model for c in dec.candidates if c.excluded]
    assert excluded == ["cl"]
    cl = [c for c in dec.candidates if c.model == "cl"][0]
    assert any("json_schema" in m for m in cl.capability_mismatch)


def test_engine_priority(client):
    dec = http(client, "post", "/v1/router/explain",
               {"required_capabilities": ["json_schema"],
                "model_priority": ["deepseek-chat-backup"]}).json()
    print(f"  => 决策: {dec['summary']}")
    assert dec["chosen"] == "deepseek-chat-backup"   # 显式优先级优先于默认顺序
    assert dec["weights"]["capability"] == 0.5
    for c in dec["candidates"]:
        if c["excluded"]:
            continue
        assert any("优先级" in r for r in c["reasons"])


def test_engine_health_influence(client):
    health = app.state.gateway.health
    health.reset()
    # 给 deepseek-chat 制造大量失败与高延迟，其它模型无样本
    for _ in range(5):
        health.record("deepseek-chat", False, 3000.0)
    dec = http(client, "post", "/v1/router/explain",
               {"model_priority": ["deepseek-chat", "deepseek-chat-backup"]}).json()
    print(f"  => 决策: {dec['summary']}")
    # 因健康分低，backup（无样本健康分=1）胜出，证明健康状态参与决策
    assert dec["chosen"] == "deepseek-chat-backup"
    health.reset()


def test_route_sync_success(client):
    app.state.gateway.health.reset()   # 隔离健康状态，保证路由结果确定
    providers = {
        "deepseek-chat": _FakeProvider(
            result=ProviderResult(content="路由主模型回复", model_used="deepseek-v4-flash-260425",
                                  usage=UsageInfo(input_tokens=5, output_tokens=3),
                                  finish_reason="stop")),
    }
    payload = {"route": {"required_capabilities": ["json_schema"]},
               "messages": [{"role": "user", "content": "hi"}]}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: providers[cfg.name]):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["requested_model"] == "deepseek-chat"      # 路由选中别名
    assert body["model"] == "deepseek-v4-flash-260425"     # resolved 上游
    assert body["routing"]["chosen"] == "deepseek-chat"
    assert body["routing"]["decision_id"]
    # 决策已持久化
    route = http(client, "get", f"/v1/routes/{body['routing']['decision_id']}").json()
    assert route["chosen"] == "deepseek-chat"
    assert route["outcome"] == "success"


def test_route_sync_fallback(client):
    app.state.gateway.health.reset()
    providers = {
        "deepseek-chat": _FakeProvider(error=ProviderError("上游限流", status_code=429)),
        "deepseek-chat-backup": _FakeProvider(
            result=ProviderResult(content="备用模型回复", model_used="doubao-seed-2-1-turbo-260628",
                                  usage=UsageInfo(input_tokens=2, output_tokens=2))),
    }
    payload = {"route": {"required_capabilities": ["json_schema"]},
               "messages": [{"role": "user", "content": "hi"}],
               "retry_config": {"max_retries": 0}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: providers[cfg.name]):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "fallback"
    assert body["requested_model"] == "deepseek-chat-backup"
    assert body["routing"]["chosen"] == "deepseek-chat-backup"


def test_route_no_suitable_model(client):
    payload = {"route": {"required_capabilities": ["embeddings"]},
               "messages": [{"role": "user", "content": "hi"}]}
    resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 400
    assert body["error"]["code"] == "no_suitable_model"
    assert body["error"]["type"] == "invalid_request_error"


class _FakeStreamRouterProvider:
    """可编程流式 Provider：fail_before_first 首Token前失败；fail_after 首Token后失败"""
    def __init__(self, deltas=None, fail_before_first=False, fail_after=False,
                 chat_result=None, chat_error=None):
        self.deltas = deltas or []
        self.fail_before_first = fail_before_first
        self.fail_after = fail_after
        self.chat_result = chat_result
        self.chat_error = chat_error

    async def chat(self, req):
        if self.chat_error is not None:
            raise self.chat_error
        if self.chat_result is None:
            raise ProviderError("无同步模拟", status_code=500)
        return self.chat_result

    async def stream(self, req):
        if self.fail_before_first:
            raise ProviderError("上游连接失败", status_code=502)
        for d in self.deltas:
            yield StreamEvent(delta=d)
        if self.fail_after:
            raise ProviderError("上游中断", status_code=500)
        yield StreamEvent(usage=UsageInfo(input_tokens=1, output_tokens=1, total_tokens=2))


class _FakeProvider(_FakeStreamRouterProvider):
    """同步 Provider 包装（result=成功返回 / error=抛出的异常）"""
    def __init__(self, result=None, error=None):
        super().__init__(chat_result=result, chat_error=error)


def test_route_stream_fallback_before_first_token(client):
    app.state.gateway.health.reset()
    # 主模型首Token前失败 -> 允许切换备用模型（结果不拼接）
    providers = {
        "deepseek-chat": _FakeStreamRouterProvider(deltas=["不应出现"], fail_before_first=True),
        "deepseek-chat-backup": _FakeStreamRouterProvider(deltas=["来自备用模型"]),
    }
    payload = {"route": {"required_capabilities": ["json_schema"]},
               "messages": [{"role": "user", "content": "hi"}],
               "stream": True, "retry_config": {"max_retries": 0}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: providers[cfg.name]):
        resp = http(client, "post", "/v1/chat/completions", payload)
    text = resp.text
    print(f"  输出: {text}")
    assert "来自备用模型" in text
    assert "不应出现" not in text           # 失败模型内容不进入结果
    assert "data: [DONE]" in text
    assert '"routing"' in text
    assert '"chosen": "deepseek-chat-backup"' in text


def test_route_stream_terminate_after_first_token(client):
    app.state.gateway.health.reset()
    # 首Token后失败 -> 立即终止流，禁止拼接其它模型结果
    providers = {
        "deepseek-chat": _FakeStreamRouterProvider(deltas=["你好"], fail_after=True),
        "deepseek-chat-backup": _FakeStreamRouterProvider(deltas=["禁止拼接的内容"]),
    }
    payload = {"route": {"required_capabilities": ["json_schema"]},
               "messages": [{"role": "user", "content": "hi"}],
               "stream": True, "retry_config": {"max_retries": 0}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: providers[cfg.name]):
        resp = http(client, "post", "/v1/chat/completions", payload)
    text = resp.text
    print(f"  输出: {text}")
    assert "你好" in text
    assert "stream_terminated" in text       # 错误事件
    assert "禁止拼接的内容" not in text       # 没有切换到其它模型
    # 单一终态：错误终止标记 + [DONE]
    assert '"state": "error"' in text
    assert "data: [DONE]" in text
    assert '"state": "normal"' not in text   # 不允许出现正常终态


def test_route_eval_and_log(client):
    # 已有多条决策日志（来自前面用例），评估接口应返回结构化指标
    resp = http(client, "get", "/v1/router/eval?limit=100")
    assert resp.status_code == 200
    metrics = resp.json()
    print(f"  输出: {json.dumps(metrics, ensure_ascii=False)}")
    assert metrics["total"] >= 1
    assert "fallback_rate" in metrics and "success_rate" in metrics


def test_error_classification(client=None):
    # 429 限流 -> 首 Token 前阶段，可重试可 fallback
    p = classify_error(ProviderError("x", status_code=429))
    assert p.category == ErrorCategory.UPSTREAM_ERROR
    assert p.stage == ErrorStage.FIRST_TOKEN
    assert p.retryable is True
    assert p.fallback_allowed is True
    # 400 参数错误 -> 校验阶段，不可重试不可 fallback
    p2 = classify_error(ProviderError("x", status_code=400))
    assert p2.retryable is False
    assert p2.fallback_allowed is False
    assert p2.stage == ErrorStage.VALIDATION
    # 401 鉴权 -> 认证阶段
    p3 = classify_error(ProviderError("x", status_code=401))
    assert p3.stage == ErrorStage.AUTHENTICATION
    assert p3.retryable is False
    # 500 上游错误 -> 连接阶段
    p4 = classify_error(ProviderError("x", status_code=500))
    assert p4.stage == ErrorStage.CONNECTION
    assert p4.retryable is True
    # asyncio.TimeoutError -> 首 Token 前超时
    p5 = classify_error(asyncio.TimeoutError())
    assert p5.category == ErrorCategory.TIMEOUT
    assert p5.stage == ErrorStage.FIRST_TOKEN
    # TemplateError -> Prompt 构建阶段
    from app.errors import TemplateError
    p6 = classify_error(TemplateError("missing var"))
    assert p6.stage == ErrorStage.PROMPT_BUILD
    assert p6.retryable is False
    print("  => 错误分类策略正确（10 阶段映射）")


def test_adapter_sync_mode(client=None):
    # 同步调用模式（面向非异步环境）
    p = OpenAICompatibleProvider(base_url="http://mock", api_key="x")

    async def fake_chat(self, req):
        return ProviderResult(content="同步模式OK", model_used=req.model_name,
                              usage=UsageInfo(input_tokens=1, output_tokens=1))

    with mock.patch.object(OpenAICompatibleProvider, "chat", new=fake_chat):
        r = p.chat_sync(ProviderRequest(model_name="m", messages=[]))
    assert r.content == "同步模式OK"
    print("  => chat_sync 同步模式正常")


# ---------- 主流程 ----------

def run_case(client, name, fn):
    print(f"\n{'=' * 64}\n[测试] {name}\n{'=' * 64}")
    try:
        fn(client)
    except Exception as e:
        print(f"  => 结果: 失败 —— {type(e).__name__}: {e}")
        return False
    print("  => 结果: 通过")
    return True


def main():
    passed = failed = 0
    cases = [
        ("适配器能力声明", test_adapter_capability_declaration),
        ("能力注册表检索 API", test_capability_query_api),
        ("路由引擎能力硬门槛", test_engine_capability_gate),
        ("路由优先级影响", test_engine_priority),
        ("路由健康状态影响", test_engine_health_influence),
        ("路由同步调用成功", test_route_sync_success),
        ("路由同步调用 fallback", test_route_sync_fallback),
        ("路由无满足模型 -> 400", test_route_no_suitable_model),
        ("路由流式: 首Token前失败可切换", test_route_stream_fallback_before_first_token),
        ("路由流式: 首Token后失败立即终止", test_route_stream_terminate_after_first_token),
        ("路由评估与日志接口", test_route_eval_and_log),
        ("错误分类策略", test_error_classification),
        ("Adapter 同步模式", test_adapter_sync_mode),
    ]
    with TestClient(app) as client:
        _set_settings(rate_limit_enabled=False)   # 测试流程关闭限流
        for name, fn in cases:
            if run_case(client, name, fn):
                passed += 1
            else:
                failed += 1
    print(f"\n{'=' * 64}\n汇总: 共 {passed + failed} 个, 通过 {passed} 个, "
          f"失败 {failed} 个\n{'=' * 64}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
