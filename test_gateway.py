"""LLM 网关功能测试脚本

覆盖功能:
  - 健康检查 /health
  - 模型列表 /v1/models
  - Prompt 模板: 列表 / 新增 / 渲染
  - 同步调用 /v1/chat/completions (基础 / 模板渲染 / 结构化输出)
  - 流式调用 /v1/chat/completions (OpenAI 标准 stream=true, SSE)
  - Trace 追踪: 单条查询 / 分页列表 / 不存在 404
  - CallController: 主模型失败->fallback / 重试 / 全部失败
  - 异常: 模型不存在 404 / 参数校验失败 422

说明:
  - 通过 mock 屏蔽上游模型服务商, 不发送真实网络请求
  - 使用临时目录承载 SQLite DB 与 Prompt 模板, 不污染原配置
  - 每个测试均打印 输入 与 输出, 并给出 通过/失败 结论
"""
import asyncio
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import httpx
try:  # 优先使用工作区内本地依赖（沙箱无法安装到系统 site-packages）
    import openai
except ImportError:
    _pylibs = Path(__file__).resolve().parent / ".pylibs"
    if _pylibs.exists():
        sys.path.insert(0, str(_pylibs))
        import openai
from fastapi.testclient import TestClient
from httpx import ASGITransport

from app import config as app_config
from app.call_control import CallController, CallControlResult
from app.enums import CallStatus
from app.errors import AllCandidatesFailed, ProviderError
from app.model_config import ModelConfig, ModelConfigManager
from app.providers.base import ProviderRequest, ProviderResult, StreamEvent
from app.providers.registry import ProviderRegistry
from app.schemas import RetryConfig, UsageInfo
from app.trace_logger import TraceLogger
from main import app


# ---------- 准备: 临时目录(DB/Prompt) + TestClient ----------
_tmp = Path(tempfile.mkdtemp(prefix="gw_test_"))
_prompts = _tmp / "prompts"
_prompts.mkdir(parents=True)
for _f in (app_config.BASE_DIR / "config" / "prompts").glob("*.json"):
    shutil.copy(_f, _prompts / _f.name)
app_config.Settings.prompt_dir = _prompts
app_config.Settings.db_path = _tmp / "traces.db"


def run_async(coro):
    return asyncio.run(coro)


def http(client, method, path, payload=None):
    """发起 HTTP 请求并打印 输入/输出"""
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


# ---------- 测试用例 ----------

def test_health(client):
    resp = http(client, "get", "/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_models(client):
    resp = http(client, "get", "/v1/models")
    data = resp.json()
    names = [m["name"] for m in data]
    assert resp.status_code == 200
    assert "deepseek-chat" in names and "claude" in names
    assert any(m["provider"] == "anthropic" for m in data)


def test_list_prompts(client):
    resp = http(client, "get", "/v1/prompts")
    data = resp.json()
    names = [p["name"] for p in data]
    assert resp.status_code == 200
    assert "default" in names and "calculator" in names


def test_save_prompt(client):
    payload = {"name": "greet", "version": "1.0.0",
               "description": "问候模板", "template": "你好，{name}！"}
    resp = http(client, "post", "/v1/prompts", payload)
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    resp2 = http(client, "get", "/v1/prompts")
    assert any(p["name"] == "greet" for p in resp2.json())


def test_sync_basic(client):
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "你好"}]}

    async def fake_call(self, cfg, req, retry_cfg=None):
        return CallControlResult(
            content="你好，我是模拟回复（非真实模型）",
            model_used=req.model_name,
            usage=UsageInfo(input_tokens=10, output_tokens=5, total_tokens=15),
            latency_ms=12.5, retries=0, status=CallStatus.SUCCESS,
            finish_reason="stop")

    with mock.patch.object(CallController, "call", new=fake_call):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "你好，我是模拟回复（非真实模型）"
    assert body["status"] == "success"
    assert body["trace_id"]
    assert body["model"] == "deepseek-v4-flash-260425"     # resolved 上游模型
    assert body["requested_model"] == "deepseek-chat"       # 调用方请求的别名


def test_sync_template(client):
    captured = {}

    async def fake_call(self, cfg, req, retry_cfg=None):
        captured["messages"] = req.messages
        return CallControlResult(content="模板渲染测试通过", model_used=req.model_name,
                                 usage=UsageInfo(input_tokens=1, output_tokens=1),
                                 latency_ms=1, retries=0, status=CallStatus.SUCCESS)

    payload = {"model": "deepseek-chat", "prompt_template": "default",
               "template_variables": {"question": "1+1=?"}}
    with mock.patch.object(CallController, "call", new=fake_call):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["prompt_template"] == "default"
    assert body["prompt_template_version"] == "1.0.0"
    sys_msg = captured["messages"][0]
    print(f"  => 上游实际收到 system 消息: {sys_msg.content!r}")
    assert sys_msg.role == "system"
    assert "用户问题：1+1=?" in sys_msg.content


def test_sync_structured(client):
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}},
              "required": ["answer"]}
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "1+1=?"}],
               "structured_output": {"format": "json_schema", "json_schema": schema}}

    async def fake_call(self, cfg, req, retry_cfg=None):
        return CallControlResult(content='{"answer": 2}', model_used=req.model_name,
                                 usage=UsageInfo(input_tokens=3, output_tokens=1),
                                 latency_ms=2, retries=0, status=CallStatus.SUCCESS)

    with mock.patch.object(CallController, "call", new=fake_call):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["structured_output"] == {"answer": 2}


def test_model_not_found(client):
    payload = {"model": "not-exist", "messages": [{"role": "user", "content": "hi"}]}
    resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 404
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "model_not_found"
    assert "not-exist" in body["error"]["message"]


def test_validation_error(client):
    # 既没有 messages 也没有 prompt_template, 触发 Pydantic 校验
    payload = {"model": "deepseek-chat"}
    resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 400                      # OpenAI 参数错误统一为 400
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "request_validation_error"


def test_range_validation(client):
    # temperature 超出 OpenAI 允许范围 0~2 -> 400 invalid_request_error
    resp = http(client, "post", "/v1/chat/completions",
                {"model": "deepseek-chat",
                 "messages": [{"role": "user", "content": "hi"}],
                 "temperature": 5.0})
    body = resp.json()
    assert resp.status_code == 400
    assert body["error"]["type"] == "invalid_request_error"

    # max_tokens 与 max_completion_tokens 不能同时提供
    resp2 = http(client, "post", "/v1/chat/completions",
                 {"model": "deepseek-chat",
                  "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 100, "max_completion_tokens": 100})
    assert resp2.status_code == 400

    # response_format.type 必须是 OpenAI 支持的值
    resp3 = http(client, "post", "/v1/chat/completions",
                 {"model": "deepseek-chat",
                  "messages": [{"role": "user", "content": "hi"}],
                  "response_format": {"type": "bogus"}})
    assert resp3.status_code == 400


class _FakeStreamProvider:
    """模拟上游流式返回: 3 个文本增量 + 1 个 usage（统一领域事件 StreamEvent）"""

    async def stream(self, req):
        for ch in ["你好", "，", "世界"]:
            yield StreamEvent(delta=ch)
        yield StreamEvent(usage=UsageInfo(input_tokens=5, output_tokens=3,
                                          total_tokens=8))


def test_stream(client):
    # OpenAI 标准流式：向 /v1/chat/completions 传 stream=true
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "hi"}],
               "stream": True}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _FakeStreamProvider()):
        resp = http(client, "post", "/v1/chat/completions", payload)
    text = resp.text
    assert resp.status_code == 200
    assert '"object": "chat.completion.chunk"' in text
    assert "你好" in text and "世界" in text
    assert '"requested_model": "deepseek-chat"' in text
    assert "prompt_tokens" in text
    assert "data: [DONE]" in text
    assert "trace_id" in text


def test_trace(client):
    payload = {"model": "deepseek-chat", "messages": [{"role": "user", "content": "记录我"}]}

    async def fake_call(self, cfg, req, retry_cfg=None):
        return CallControlResult(content="已记录", model_used=req.model_name,
                                 usage=UsageInfo(input_tokens=1, output_tokens=1),
                                 latency_ms=3, retries=0, status=CallStatus.SUCCESS)

    with mock.patch.object(CallController, "call", new=fake_call):
        resp = http(client, "post", "/v1/chat/completions", payload)
    trace_id = resp.json()["trace_id"]

    resp2 = http(client, "get", f"/v1/traces/{trace_id}")
    assert resp2.status_code == 200
    assert resp2.json()["trace_id"] == trace_id
    assert resp2.json()["terminal_state"] == "normal"
    # 全字段完整性校验：9 大类关键字段均存在
    td = resp2.json()
    for key in ("trace_id", "ts", "logical_model", "actual_model",
                "input_tokens", "output_tokens", "total_latency_ms",
                "total_cost", "messages_count"):
        assert key in td, f"trace 缺少字段: {key}"

    resp3 = http(client, "get", "/v1/traces?limit=10")
    assert any(t["trace_id"] == trace_id for t in resp3.json())

    resp4 = http(client, "get", "/v1/traces/not-exist-trace")
    assert resp4.status_code == 404


def test_controller_fallback(client):
    main_cfg = ModelConfig(name="main", provider="openai_compatible",
                           model_name="m1", base_url="http://mock",
                           fallback_models=["backup"])
    backup_cfg = ModelConfig(name="backup", provider="openai_compatible",
                             model_name="m2", base_url="http://mock")
    mgr = ModelConfigManager(Path("unused.json"))
    mgr.register(main_cfg)
    mgr.register(backup_cfg)

    behavior = {
        "m1": ProviderError("上游限流", status_code=429),
        "m2": ProviderResult(content="备用模型回复成功", model_used="m2",
                             usage=UsageInfo(input_tokens=1, output_tokens=1)),
    }

    class _FakeProvider:
        def __init__(self, behavior):
            self.behavior = behavior

        async def chat(self, req):
            item = self.behavior[req.model_name]
            if isinstance(item, Exception):
                raise item
            return item

    class FakeRegistry:
        def create(self, cfg):
            return _FakeProvider(behavior)

    controller = CallController(FakeRegistry(), mgr, RetryConfig(max_retries=0))
    req = ProviderRequest(model_name="m1", messages=[])
    print("  输入: 主模型 m1 返回 429(可重试,但 max_retries=0) -> 切换备用模型 m2")
    result = run_async(controller.call(main_cfg, req))
    print(f"  输出: status={result.status.value}, model_used={result.model_used}, "
          f"content={result.content!r}, errors={result.errors}")
    assert result.status == CallStatus.FALLBACK
    assert result.model_used == "m2"
    assert result.content == "备用模型回复成功"


def test_controller_retry(client):
    mgr = ModelConfigManager(Path("unused.json"))
    cfg = ModelConfig(name="main", provider="openai_compatible",
                      model_name="m1", base_url="http://mock")
    mgr.register(cfg)
    calls = {"n": 0}

    class _FakeProvider:
        def __init__(self, calls):
            self.calls = calls

        async def chat(self, req):
            self.calls["n"] += 1
            if self.calls["n"] == 1:
                raise ProviderError("限流", status_code=429)
            return ProviderResult(content="重试成功", model_used=req.model_name,
                                  usage=UsageInfo(input_tokens=1, output_tokens=1))

    class FakeRegistry:
        def create(self, cfg):
            return _FakeProvider(calls)

    controller = CallController(FakeRegistry(), mgr,
                                RetryConfig(max_retries=1, retry_interval=0))
    req = ProviderRequest(model_name="m1", messages=[])
    print("  输入: m1 第一次 429 -> 指数退避重试, 第二次成功 (max_retries=1)")
    result = run_async(controller.call(cfg, req))
    print(f"  输出: status={result.status.value}, retries={result.retries}, "
          f"content={result.content!r}")
    assert result.status == CallStatus.SUCCESS
    assert result.retries == 1
    assert result.content == "重试成功"


def test_controller_all_failed(client):
    main_cfg = ModelConfig(name="main", provider="openai_compatible",
                           model_name="m1", base_url="http://mock",
                           fallback_models=["backup"])
    backup_cfg = ModelConfig(name="backup", provider="openai_compatible",
                             model_name="m2", base_url="http://mock")
    mgr = ModelConfigManager(Path("unused.json"))
    mgr.register(main_cfg)
    mgr.register(backup_cfg)

    behavior = {"m1": ProviderError("参数错误", status_code=400),
                "m2": ProviderError("参数错误", status_code=400)}

    class _FakeProvider:
        def __init__(self, behavior):
            self.behavior = behavior

        async def chat(self, req):
            raise self.behavior[req.model_name]

    class FakeRegistry:
        def create(self, cfg):
            return _FakeProvider(behavior)

    controller = CallController(FakeRegistry(), mgr, RetryConfig(max_retries=0))
    req = ProviderRequest(model_name="m1", messages=[])
    print("  输入: 主模型与备用模型均返回 400(不可重试)")
    try:
        run_async(controller.call(main_cfg, req))
        raise AssertionError("应抛出 AllCandidatesFailed 但未抛出")
    except AllCandidatesFailed as e:
        print(f"  输出: 抛出 AllCandidatesFailed: {e}")
        # 不可绕过错误时使用原错误消息，可绕过时用标准汇总
        msg = str(e)
        assert ("所有模型调用均失败" in msg or
                "参数错误" in msg or
                e.code == "invalid_parameter"), f"unexpected: {msg}"


# ---------- 安全机制 ----------

def _set_settings(**kwargs):
    """临时修改网关运行配置，返回旧值用于恢复"""
    s = app.state.gateway.settings
    saved = {k: getattr(s, k) for k in kwargs}
    for k, v in kwargs.items():
        setattr(s, k, v)
    return saved


def _restore_settings(saved):
    for k, v in saved.items():
        setattr(app.state.gateway.settings, k, v)


class _FakeChatProvider:
    """模拟上游返回固定文本的 Provider（供鉴权/并发等测试使用）"""

    async def chat(self, req):
        return ProviderResult(content="模拟回复", model_used=req.model_name,
                              usage=UsageInfo(input_tokens=2, output_tokens=2,
                                              total_tokens=4),
                              latency_ms=1.0, finish_reason="stop")


def test_auth(client):
    print("  输入: 配置网关 API Key 后，未携带/携带错误/携带正确 Key 三种请求")
    saved = _set_settings(gateway_api_key="test-secret")
    app.state.gateway.rate_limiter.reset()
    try:
        payload = {"model": "deepseek-chat",
                   "messages": [{"role": "user", "content": "hi"}]}
        with mock.patch.object(ProviderRegistry, "create",
                               new=lambda self, cfg: _FakeChatProvider()):
            # 1) 无 Authorization 头 -> 401 authentication_error
            r1 = http(client, "post", "/v1/chat/completions", payload)
            assert r1.status_code == 401
            assert r1.json()["error"]["type"] == "authentication_error"
            # 2) 错误 Key -> 401
            r2 = client.post("/v1/chat/completions", json=payload,
                             headers={"Authorization": "Bearer wrong-key"})
            print(f"  输出: 错误 Key 状态码 {r2.status_code}")
            assert r2.status_code == 401
            # 3) 正确 Key -> 200
            r3 = client.post("/v1/chat/completions", json=payload,
                             headers={"Authorization": "Bearer test-secret"})
            print(f"  输出: 正确 Key 状态码 {r3.status_code}")
            assert r3.status_code == 200
    finally:
        _restore_settings(saved)
        app.state.gateway.rate_limiter.reset()


def test_rate_limit(client):
    print("  输入: 窗口上限=3，连续发起 5 个请求")
    saved = _set_settings(rate_limit_enabled=True, rate_limit_per_minute=3)
    app.state.gateway.rate_limiter.reset()
    try:
        payload = {"model": "deepseek-chat",
                   "messages": [{"role": "user", "content": "hi"}]}
        with mock.patch.object(ProviderRegistry, "create",
                               new=lambda self, cfg: _FakeChatProvider()):
            codes = []
            for _ in range(5):
                r = client.post("/v1/chat/completions", json=payload)
                codes.append(r.status_code)
                if r.status_code == 429:
                    print(f"  输出: 第 {len(codes)} 个请求被限流 -> 429 "
                          f"type={r.json()['error']['type']}")
                    break
        print(f"  输出: 状态码序列 {codes}")
        assert codes.count(200) == 3
        assert codes[-1] == 429
    finally:
        _restore_settings(saved)
        app.state.gateway.rate_limiter.reset()


# ---------- OpenAI SDK 兼容性（真实 SDK + ASGI 传输，无需真实网络） ----------

def test_openai_sdk_compat(client):
    async def fake_call(self, cfg, req, retry_cfg=None):
        return CallControlResult(
            content="SDK 兼容测试通过", model_used=req.model_name,
            usage=UsageInfo(input_tokens=8, output_tokens=4, total_tokens=12),
            latency_ms=5.0, retries=0, status=CallStatus.SUCCESS, finish_reason="stop")

    async def _run():
        sdk = openai.AsyncOpenAI(
            api_key="sk-test", base_url="http://test/v1",
            http_client=httpx.AsyncClient(transport=ASGITransport(app=app)))
        return await sdk.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "hello"}],
        )

    print("  输入: openai SDK chat.completions.create（走 ASGI 传输直连网关）")
    with mock.patch.object(CallController, "call", new=fake_call), \
         mock.patch.object(TraceLogger, "save", new=_noop_save):
        resp = run_async(_run())
    print(f"  输出: SDK 解析成功, model={resp.model!r}, "
          f"content={resp.choices[0].message.content!r}, "
          f"usage.total_tokens={resp.usage.total_tokens}")
    assert resp.choices[0].message.content == "SDK 兼容测试通过"
    assert resp.model == "deepseek-v4-flash-260425"
    assert resp.usage.total_tokens == 12


def test_openai_sdk_stream(client):
    async def _run():
        sdk = openai.AsyncOpenAI(
            api_key="sk-test", base_url="http://test/v1",
            http_client=httpx.AsyncClient(transport=ASGITransport(app=app)))
        stream = await sdk.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        parts = [c.choices[0].delta.content or ""
                 async for c in stream if c.choices]
        return "".join(parts)

    print("  输入: openai SDK 流式调用 stream=True")
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _FakeStreamProvider()), \
         mock.patch.object(TraceLogger, "save", new=_noop_save):
        text = run_async(_run())
    print(f"  输出: SDK 流式累积文本 {text!r}")
    assert text == "你好，世界"


# ---------- 高并发性能测试 ----------

async def _noop_save(self, rec):
    """性能测试中屏蔽 Trace 落库，隔离测量 API 调用链路本身"""
    return None


def test_concurrency(client):
    import asyncio
    print("  输入: 50 个并发同步请求（httpx AsyncClient + ASGI 传输）")
    app.state.gateway.rate_limiter.reset()

    async def fire_all():
        transport = ASGITransport(app=app)
        payload = {"model": "deepseek-chat",
                   "messages": [{"role": "user", "content": "并发测试"}]}
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://test") as ac:
            tasks = [ac.post("/v1/chat/completions", json=payload)
                     for _ in range(50)]
            return await asyncio.gather(*tasks)

    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _FakeChatProvider()), \
         mock.patch.object(TraceLogger, "save", new=_noop_save):
        start = time.perf_counter()
        results = run_async(fire_all())
        elapsed = time.perf_counter() - start
    codes = [r.status_code for r in results]
    ok = sum(1 for c in codes if c == 200)
    print(f"  输出: 50 并发完成, 200={ok}, 其他={[c for c in codes if c != 200]}, "
          f"耗时 {elapsed:.2f}s")
    assert ok == 50
    assert elapsed < 20.0


# ---------- 主流程 ----------

def run_case(client, name, fn):
    print(f"\n{'=' * 64}\n[测试] {name}\n{'=' * 64}")
    try:
        fn(client)
    except AssertionError as e:
        print(f"  => 结果: 失败 —— {e}")
        return False
    except Exception as e:
        print(f"  => 结果: 失败 —— {type(e).__name__}: {e}")
        return False
    print("  => 结果: 通过")
    return True


def main():
    passed = failed = 0
    cases = [
        ("健康检查 /health", test_health),
        ("模型列表 /v1/models", test_list_models),
        ("Prompt 模板列表 /v1/prompts", test_list_prompts),
        ("新增 Prompt 模板 /v1/prompts", test_save_prompt),
        ("同步调用(基础) /v1/chat/completions", test_sync_basic),
        ("同步调用 + Prompt 模板渲染", test_sync_template),
        ("同步调用 + 结构化输出校验", test_sync_structured),
        ("模型不存在 -> 404", test_model_not_found),
        ("参数校验失败 -> 400", test_validation_error),
        ("范围/格式校验 -> 400", test_range_validation),
        ("流式调用(SSE) /v1/chat/completions stream=true", test_stream),
        ("Trace 追踪: 单条查询 + 列表 + 不存在 404", test_trace),
        ("CallController: 主模型失败 -> fallback 备用模型", test_controller_fallback),
        ("CallController: 重试后成功", test_controller_retry),
        ("CallController: 全部候选失败 -> AllCandidatesFailed",
         test_controller_all_failed),
        ("安全: API Key 鉴权 (401/200)", test_auth),
        ("安全: 限流 (429)", test_rate_limit),
        ("OpenAI SDK 兼容: 同步调用", test_openai_sdk_compat),
        ("OpenAI SDK 兼容: 流式调用", test_openai_sdk_stream),
        ("性能: 50 并发同步请求", test_concurrency),
    ]
    with TestClient(app) as client:  # 进入上下文时执行 lifespan 初始化
        # 全局关闭限流（默认配置已开启限流），避免测试请求累积触发 429；
        # 限流专项测试内部自行开启并复位。
        _set_settings(rate_limit_enabled=False)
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
