"""AI 服务接口综合测试（基于 FastAPI TestClient 的 API 层集成测试）

覆盖模块与测试目标：
  1. 统一抽象层测试：适配器模式 + 动态路由（按 model 字段分发）+ 屏蔽差异
     （鉴权、请求体结构、返回格式统一）
  2. 三大核心能力测试：流式输出（SSE）+ 结构化输出（JSON Schema）+ 提示词版本管理
  3. 可观测性测试：Token 消耗统计（input/output/total）+ 延迟测量（TTFT/总延迟）
  4. 韧性基础测试：统一错误码封装 + 指数退避重试（最多3次）+ 按模型独立限流（429）

说明：
  - 使用 FakeProvider 注入到 ProviderRegistry，完全隔离真实上游调用
  - 所有测试用例打印 输入参数 / 实际输出 / 是否通过
  - 运行方式：python test_api_comprehensive.py
"""
import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.enums import CallStatus
from app.errors import ProviderError
from app.providers.base import (ProviderResult, StreamEvent, StreamEventType,
                                 UsageInfo)
from app.schemas import ChatMessage

# 确保环境变量占位符不报错（测试中使用 FakeProvider，不真正发请求）
os.environ.setdefault("DB_API_KEY", "test-key")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")


# ============================================================
# FakeProvider：可编程的假 Provider，用于注入到 ProviderRegistry
# ============================================================

class FakeProvider:
    """完全可控的假 Provider —— 替代真正的 OpenAI/Anthropic 客户端"""

    name = "fake"
    declared_capabilities = {}

    def __init__(self, *, result=None, error=None, stream_events=None,
                 delay_ms: float = 0.0, record=None):
        self.result = result or ProviderResult(
            content="你好，我是助手",
            model_used="fake-model",
            usage=UsageInfo(input_tokens=10, output_tokens=20, total_tokens=30),
            finish_reason="stop",
            latency_ms=0.0,
        )
        self.error = error
        self.stream_events = stream_events    # list[StreamEvent] 或 None
        self.delay_ms = delay_ms              # 模拟首 Token 延迟 ms
        self.record = record if record is not None else []   # 记录收到的请求

    async def chat(self, req):
        self.record.append(req)
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000.0)
        if self.error is not None:
            raise self.error
        # 拷贝一份，保留原始 usage
        return ProviderResult(
            content=self.result.content,
            model_used=self.result.model_used,
            usage=UsageInfo(**self.result.usage.model_dump()),
            finish_reason=self.result.finish_reason,
            latency_ms=self.result.latency_ms or self.delay_ms,
            retries=0,
            attempts=1,
            status=CallStatus.SUCCESS,
        )

    async def stream(self, req):
        self.record.append(req)
        if self.error is not None:
            raise self.error
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000.0)
        if self.stream_events is not None:
            for ev in self.stream_events:
                yield ev
            return
        # 默认流式事件：几个 content delta + 一个 usage
        text = "你好，我是助手"
        for ch in text:
            yield StreamEvent(delta=ch)
        yield StreamEvent(
            type=StreamEventType.DONE,
            usage=UsageInfo(input_tokens=10, output_tokens=len(text),
                            total_tokens=10 + len(text)),
        )


# ============================================================
# 工具：构造 client 并 patch registry
# ============================================================

def make_client_with(provider_factory):
    """返回 TestClient（已进入 lifespan 上下文），其中 ProviderRegistry.create 被替换为 provider_factory(cfg)"""
    from main import app
    client = TestClient(app)
    # 进入 lifespan（TestClient 作为上下文管理器时触发）
    client.__enter__()
    original_create = app.state.gateway.registry.create

    def _fake_create(cfg):
        return provider_factory(cfg)

    patcher = mock.patch.object(app.state.gateway.registry, "create",
                                side_effect=_fake_create)
    patcher.start()
    client._patchers = [patcher]
    return client


def stop_client(client):
    for p in getattr(client, "_patchers", []):
        p.stop()
    try:
        client.__exit__(None, None, None)
    except Exception:
        pass
    client.close()


# ============================================================
# 通用：运行单个测试用例并打印 输入/输出/通过
# ============================================================

def run_case(name, fn):
    print(f"\n{'='*68}\n{name}\n{'='*68}")
    try:
        fn()
    except AssertionError as e:
        print(f"  => 结果: 失败 —— {e}")
        return False
    except Exception as e:
        import traceback
        print(f"  => 结果: 失败 —— {type(e).__name__}: {e}")
        traceback.print_exc()
        return False
    print("  => 结果: 通过")
    return True


# ============================================================
# 1. 统一抽象层测试
# ============================================================

def test_unified_abstraction_model_routing():
    """统一抽象层：不同 model 字段 → 正确分发到对应 provider"""
    print("\n[统一抽象层] 动态路由：按 model 字段分发到对应适配器")
    calls = {}

    def factory(cfg):
        calls.setdefault(cfg.provider, []).append(cfg.name)
        return FakeProvider(result=ProviderResult(
            content=f"来自 {cfg.provider} 的响应",
            model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=5, output_tokens=5, total_tokens=10),
            finish_reason="stop"))

    client = make_client_with(factory)
    try:
        # 请求 deepseek-chat → openai_compatible 适配器
        resp = client.post("/v1/chat/completions",
                           json={"model": "deepseek-chat",
                                 "messages": [{"role": "user", "content": "你好"}]})
        print(f"  输入: model=deepseek-chat")
        print(f"  输出: status={resp.status_code}, model={resp.json().get('model')}, "
              f"content={resp.json()['choices'][0]['message']['content']!r}")
        assert resp.status_code == 200
        assert resp.json()["model"] == "deepseek-v4-flash-260425"
        assert "openai_compatible" in calls
        assert "deepseek-chat" in calls["openai_compatible"]
        calls.clear()

        # 请求 claude → anthropic 适配器
        resp2 = client.post("/v1/chat/completions",
                            json={"model": "claude",
                                  "messages": [{"role": "user", "content": "你好"}]})
        print(f"  输入: model=claude")
        print(f"  输出: status={resp2.status_code}, model={resp2.json().get('model')}, "
              f"content={resp2.json()['choices'][0]['message']['content']!r}")
        assert resp2.status_code == 200
        assert resp2.json()["model"] == "claude-3-5-sonnet-latest"
        assert "anthropic" in calls
        assert "claude" in calls["anthropic"]
    finally:
        stop_client(client)
    print("  => 不同 model 正确分发到不同适配器")


def test_unified_abstraction_request_format():
    """统一抽象层：请求体统一为 OpenAI 格式，内部正确翻译为 ProviderRequest"""
    print("\n[统一抽象层] 请求体统一：OpenAI 格式 → ProviderRequest")
    received = []

    def factory(cfg):
        fp = FakeProvider(record=received)
        fp.result = ProviderResult(
            content="ok", model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=1, output_tokens=1, total_tokens=2))
        return fp

    client = make_client_with(factory)
    try:
        payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.5,
            "max_tokens": 512,
            "top_p": 0.9,
            "seed": 7,
            "stop": ["STOP"],
            "user": "u-42",
        }
        print(f"  输入: {json.dumps(payload, ensure_ascii=False)}")
        resp = client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        req = received[0]
        print(f"  输出: ProviderRequest(model={req.model_name}, "
              f"temperature={req.temperature}, max_tokens={req.max_tokens}, "
              f"top_p={req.top_p}, seed={req.seed}, stop={req.stop}, user={req.user})")
        assert req.model_name == "deepseek-v4-flash-260425"
        assert req.temperature == 0.5
        assert req.max_tokens == 512
        assert req.top_p == 0.9
        assert req.seed == 7
        assert req.stop == ["STOP"]
        assert req.user == "u-42"
    finally:
        stop_client(client)


def test_unified_abstraction_response_format():
    """统一抽象层：返回格式统一为 OpenAI Chat Completions 响应格式"""
    print("\n[统一抽象层] 响应格式统一：ProviderResult → OpenAI ChatResponse")
    client = make_client_with(lambda cfg: FakeProvider(
        result=ProviderResult(
            content="统一响应内容", model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=12, output_tokens=8, total_tokens=20),
            finish_reason="stop", latency_ms=123.45)))
    try:
        print(f"  输入: model=deepseek-chat, messages=[user:hi]")
        resp = client.post("/v1/chat/completions",
                           json={"model": "deepseek-chat",
                                 "messages": [{"role": "user", "content": "hi"}]})
        data = resp.json()
        print(f"  输出: status={resp.status_code}")
        print(f"        id={data.get('id')}, object={data.get('object')}, "
              f"created={data.get('created')}, model={data.get('model')}")
        print(f"        choices[0].message.content={data['choices'][0]['message']['content']!r}")
        print(f"        usage={data['usage']}")
        print(f"        latency_ms={data.get('latency_ms')}, cost={data.get('cost')}")
        # OpenAI 标准字段
        assert resp.status_code == 200
        assert data["object"] == "chat.completion"
        assert "id" in data and "created" in data and "model" in data
        assert len(data["choices"]) == 1
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert data["choices"][0]["message"]["content"] == "统一响应内容"
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"]["prompt_tokens"] == 12
        assert data["usage"]["completion_tokens"] == 8
        assert data["usage"]["total_tokens"] == 20
        # 网关扩展字段
        assert "latency_ms" in data
        assert "cost" in data
        assert "trace_id" in data
        assert "retries" in data
    finally:
        stop_client(client)


def test_unified_abstraction_model_not_found():
    """统一抽象层：模型不存在时返回标准 404 错误码"""
    print("\n[统一抽象层] 错误统一：模型不存在 → 404 + model_not_found")
    client = make_client_with(lambda cfg: FakeProvider())
    try:
        print(f"  输入: model=nonexistent-model")
        resp = client.post("/v1/chat/completions",
                           json={"model": "nonexistent-model",
                                 "messages": [{"role": "user", "content": "hi"}]})
        print(f"  输出: status={resp.status_code}, body={resp.json()}")
        assert resp.status_code == 404
        err = resp.json()["error"]
        assert err["code"] == "model_not_found"
        assert "模型不存在" in err["message"]
    finally:
        stop_client(client)


# ============================================================
# 2. 三大核心能力测试
# ============================================================

def test_streaming_sse_format():
    """核心能力·流式输出：SSE 格式逐块返回，终态与 [DONE] 完整"""
    print("\n[核心能力·流式] SSE 事件序列 + [DONE] 终态")
    events = [
        StreamEvent(delta="你"),
        StreamEvent(delta="好"),
        StreamEvent(delta="，"),
        StreamEvent(delta="世界"),
    ]
    # usage 事件（DONE 类型携带 usage）
    done_evt = StreamEvent(type=StreamEventType.DONE,
                           usage=UsageInfo(input_tokens=10, output_tokens=4,
                                           total_tokens=14))

    def factory(cfg):
        fp = FakeProvider()
        fp.stream_events = events + [done_evt]
        return fp

    client = make_client_with(factory)
    try:
        print(f"  输入: stream=true, model=deepseek-chat")
        resp = client.post("/v1/chat/completions",
                           json={"model": "deepseek-chat", "stream": True,
                                 "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        # TestClient 会缓冲整个响应体，直接用 text 解析 SSE
        chunks = []
        for part in resp.text.split("\n\n"):
            part = part.strip()
            if not part:
                continue
            if part.startswith("data:"):
                chunks.append(part[5:].strip())
        print(f"  输出: 共 {len(chunks)} 个 data 事件")
        # 解析每个 chunk
        content_chunks = []
        usage_chunk = None
        terminal_chunk = None
        done_seen = False
        for c in chunks:
            if c == "[DONE]":
                done_seen = True
                continue
            try:
                data = json.loads(c)
            except json.JSONDecodeError:
                continue
            if "error" in data:
                continue
            choices = data.get("choices", [])
            if choices and "delta" in choices[0]:
                delta = choices[0]["delta"].get("content", "")
                if delta:
                    content_chunks.append(delta)
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
            if data.get("usage"):
                usage_chunk = data["usage"]
            if "state" in data and "terminal" in data.get("type", ""):
                terminal_chunk = data
            elif data.get("object") == "stream_terminal":
                terminal_chunk = data

        print(f"        content deltas = {content_chunks}")
        print(f"        usage = {usage_chunk}")
        print(f"        terminal = {terminal_chunk}")
        print(f"        [DONE] 出现 = {done_seen}")

        # 断言
        assert content_chunks == ["你", "好", "，", "世界"]    # 顺序严格保持
        assert usage_chunk is not None
        assert usage_chunk["prompt_tokens"] == 10
        assert usage_chunk["completion_tokens"] == 4
        assert usage_chunk["total_tokens"] == 14
        assert terminal_chunk is not None
        assert terminal_chunk.get("state") == "normal"
        assert done_seen is True
    finally:
        stop_client(client)


def test_structured_output_json_schema():
    """核心能力·结构化输出：指定 response_format → 严格返回合法 JSON"""
    print("\n[核心能力·结构化] JSON Schema 输出：response_format=json_schema")
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    valid_json = json.dumps({"name": "Alice", "age": 30}, ensure_ascii=False)

    def factory(cfg):
        fp = FakeProvider()
        fp.result = ProviderResult(
            content=valid_json,
            model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=20, output_tokens=30, total_tokens=50),
            finish_reason="stop")
        return fp

    client = make_client_with(factory)
    try:
        payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "生成一个用户"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "User", "schema": schema},
            },
        }
        print(f"  输入: response_format=json_schema, schema={json.dumps(schema)}")
        resp = client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        structured = data.get("structured_output")
        print(f"  输出: content={content!r}")
        print(f"        structured_output={structured}")
        # 内容是合法 JSON 且符合 schema
        parsed = json.loads(content)
        assert isinstance(parsed["name"], str)
        assert isinstance(parsed["age"], int)
        assert structured is not None
        assert structured["name"] == "Alice"
        assert structured["age"] == 30
    finally:
        stop_client(client)


def test_prompt_template_versioning():
    """核心能力·提示词版本管理：存储 + 变量替换 + 版本引用"""
    print("\n[核心能力·提示词] 模板版本管理 + 变量动态替换 + 版本引用")
    from main import app
    tmp_dir = Path(tempfile.mkdtemp(prefix="prompt_test_"))
    try:
        # 备份原 prompts 目录路径，切换到临时目录
        original_prompts = app.state.gateway.prompts
        original_dir = original_prompts.directory

        from app.prompt_manager import PromptManager, PromptTemplate
        mgr = PromptManager(tmp_dir)
        # 保存两个版本
        mgr.save(PromptTemplate(
            name="greet", version="1.0.0",
            template="你好，{name}！欢迎使用 {product}。",
            description="问候模板 v1"))
        mgr.save(PromptTemplate(
            name="greet", version="2.0.0",
            template="亲爱的 {name}，欢迎来到 {product}！今天是 {day}。",
            description="问候模板 v2"))
        app.state.gateway.prompts = mgr

        # 测试1: 默认版本（最新）
        def factory(cfg):
            return FakeProvider(result=ProviderResult(
                content="你好", model_used=cfg.model_name,
                usage=UsageInfo(input_tokens=10, output_tokens=5, total_tokens=15)))
        client = make_client_with(factory)
        try:
            print(f"  输入-1: prompt_template=greet, 版本默认(最新), variables={{name:Tom, product:AI, day:周一}}")
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "prompt_template": "greet",
                "template_variables": {"name": "Tom", "product": "AI", "day": "周一"},
            })
            assert resp.status_code == 200
            # 检查传入的 provider request 中 system 消息（渲染后）
            # （通过 fake provider 的 record 检查）
            # 但我们在 client 外无法直接拿到 record... 换方式：直接用 mgr 测试渲染
            rendered, tpl = mgr.render("greet", None, {"name": "Tom", "product": "AI", "day": "周一"})
            print(f"  输出-1: 最新版本 = {tpl.version}, 渲染结果 = {rendered!r}")
            assert tpl.version == "2.0.0"
            assert "亲爱的 Tom" in rendered
            assert "欢迎来到 AI" in rendered

            # 测试2: 指定版本 1.0.0
            rendered1, tpl1 = mgr.render("greet", "1.0.0",
                                          {"name": "Tom", "product": "AI"})
            print(f"  输入-2: 指定版本=1.0.0, variables={{name:Tom, product:AI}}")
            print(f"  输出-2: 版本 = {tpl1.version}, 渲染结果 = {rendered1!r}")
            assert tpl1.version == "1.0.0"
            assert "你好，Tom！欢迎使用 AI。" in rendered1

            # 测试3: 列出所有模板版本
            tpl_list = mgr.list_templates()
            greet_versions = [t["versions"] for t in tpl_list if t["name"] == "greet"][0]
            print(f"  输出-3: greet 所有版本 = {greet_versions}")
            assert "1.0.0" in greet_versions
            assert "2.0.0" in greet_versions

            # 测试4: 缺少变量时报错
            try:
                mgr.render("greet", "1.0.0", {"name": "Tom"})
                raise AssertionError("缺少 {product} 变量应报错")
            except Exception as e:
                print(f"  输出-4: 缺少变量报 template_render_error -> {e.code if hasattr(e,'code') else str(e)[:40]}")
                assert hasattr(e, "code") and e.code == "template_render_error"
        finally:
            stop_client(client)

        # 恢复
        app.state.gateway.prompts = original_prompts
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
# 3. 可观测性测试
# ============================================================

def test_observability_token_stats():
    """可观测·Token 统计：input/output/total 分类准确"""
    print("\n[可观测·Token] 同步调用用量统计：input/output/total")
    client = make_client_with(lambda cfg: FakeProvider(
        result=ProviderResult(
            content="ok", model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=128, output_tokens=64, total_tokens=192),
            finish_reason="stop")))
    try:
        print(f"  输入: model=deepseek-chat, messages=1")
        resp = client.post("/v1/chat/completions",
                           json={"model": "deepseek-chat",
                                 "messages": [{"role": "user", "content": "统计测试"}]})
        assert resp.status_code == 200
        data = resp.json()
        usage = data["usage"]
        print(f"  输出: prompt_tokens={usage['prompt_tokens']}, "
              f"completion_tokens={usage['completion_tokens']}, "
              f"total_tokens={usage['total_tokens']}")
        assert usage["prompt_tokens"] == 128
        assert usage["completion_tokens"] == 64
        assert usage["total_tokens"] == 192
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    finally:
        stop_client(client)


def test_observability_latency_fields():
    """可观测·延迟：响应包含 latency_ms，Trace 包含 TTFT 和总延迟"""
    print("\n[可观测·延迟] 总响应延迟 + Trace 中 TTFT/总延迟字段")
    client = make_client_with(lambda cfg: FakeProvider(
        delay_ms=50,   # 模拟 50ms 首 Token 延迟（chat 模式即总延迟）
        result=ProviderResult(
            content="延迟测试", model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=10, output_tokens=5, total_tokens=15),
            finish_reason="stop", latency_ms=50.0)))
    try:
        print(f"  输入: model=deepseek-chat (模拟延迟 50ms)")
        resp = client.post("/v1/chat/completions",
                           json={"model": "deepseek-chat",
                                 "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        data = resp.json()
        latency = data.get("latency_ms")
        trace_id = data.get("trace_id")
        print(f"  输出: latency_ms={latency:.2f}, trace_id={trace_id}")
        assert latency is not None
        assert latency > 0
        assert trace_id is not None

        # 查询 Trace，验证 TTFT / total_latency_ms
        trace_resp = client.get(f"/v1/traces/{trace_id}")
        assert trace_resp.status_code == 200
        trace = trace_resp.json()
        print(f"        trace.total_latency_ms={trace.get('total_latency_ms'):.2f}")
        print(f"        trace.generation_latency_ms={trace.get('generation_latency_ms'):.2f}")
        # 同步调用下 generation_latency 近似等于 total_latency
        assert trace["total_latency_ms"] > 0
        assert trace["generation_latency_ms"] > 0
        assert trace["input_tokens"] == 10
        assert trace["output_tokens"] == 5
        assert trace["total_tokens"] == 15
    finally:
        stop_client(client)


def test_observability_stream_ttft():
    """可观测·流式延迟：Trace 中 TTFT > 0 且小于总延迟"""
    print("\n[可观测·流式延迟] TTFT（首Token延迟）+ 生成延迟分解")
    events = [
        StreamEvent(delta="H"), StreamEvent(delta="e"),
        StreamEvent(delta="l"), StreamEvent(delta="l"), StreamEvent(delta="o"),
        StreamEvent(type=StreamEventType.DONE,
                    usage=UsageInfo(input_tokens=5, output_tokens=5, total_tokens=10)),
    ]

    def factory(cfg):
        fp = FakeProvider()
        fp.delay_ms = 30       # 首 Token 前模拟 30ms 延迟
        fp.stream_events = events
        return fp

    client = make_client_with(factory)
    try:
        print(f"  输入: stream=true (模拟首Token延迟 30ms)")
        resp = client.post("/v1/chat/completions",
                           json={"model": "deepseek-chat", "stream": True,
                                 "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        trace_id = None
        # TestClient 会缓冲整个响应体，直接用 text 解析 SSE
        for part in resp.text.split("\n\n"):
            line = part.strip()
            if not line:
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if data.get("usage") and isinstance(data.get("usage"), dict):
                trace_id = data.get("trace_id")

        assert trace_id is not None, f"未从流中提取到 trace_id"
        trace_resp = client.get(f"/v1/traces/{trace_id}")
        assert trace_resp.status_code == 200
        trace = trace_resp.json()
        print(f"  输出: ttft_ms={trace.get('ttft_ms'):.2f}, "
              f"total_latency_ms={trace.get('total_latency_ms'):.2f}, "
              f"generation_latency_ms={trace.get('generation_latency_ms'):.2f}")
        assert trace["ttft_ms"] > 0
        assert trace["total_latency_ms"] > trace["ttft_ms"]
        assert abs(trace["total_latency_ms"] - trace["ttft_ms"]
                   - trace["generation_latency_ms"]) < 1e-6
    finally:
        stop_client(client)


# ============================================================
# 4. 韧性基础测试
# ============================================================

def test_resilience_error_codes():
    """韧性·统一错误码：不同错误类型 → 标准化 code + message + http_status"""
    print("\n[韧性·错误码] 统一错误码封装（模型不存在/参数错误/限流）")
    client = make_client_with(lambda cfg: FakeProvider())
    try:
        cases = [
            ("/v1/chat/completions", {"model": "nonexistent", "messages": [{"role":"user","content":"hi"}]},
             404, "model_not_found"),
            # 缺少必填 messages 字段
            ("/v1/chat/completions", {"model": "deepseek-chat"},
             400, "request_validation_error"),
        ]
        for endpoint, payload, exp_status, exp_code in cases:
            resp = client.post(endpoint, json=payload)
            err = resp.json()["error"]
            print(f"  输入: {endpoint}  {json.dumps(payload, ensure_ascii=False)[:50]}")
            print(f"  输出: status={resp.status_code}, code={err.get('code')}, "
                  f"message={err.get('message','')[:50]}...")
            assert resp.status_code == exp_status, f"状态码 {resp.status_code} != {exp_status}"
            assert err["code"] == exp_code, f"错误码 {err['code']} != {exp_code}"
            assert "message" in err
            assert "type" in err
    finally:
        stop_client(client)


def test_resilience_exponential_backoff_retries():
    """韧性·指数退避重试：允许重试的场景自动重试"""
    print("\n[韧性·重试] 指数退避重试：重试 + 无真实等待 + 退避递增")
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    call_count = 0

    def factory(cfg):
        fp = FakeProvider()

        async def counting_chat(req):
            nonlocal call_count
            call_count += 1
            # 前2次失败（429 → FIRST_TOKEN，max_retries=2），第3次成功
            if call_count < 3:
                raise ProviderError("限流", status_code=429)
            return ProviderResult(
                content="重试后成功", model_used=cfg.model_name,
                usage=UsageInfo(input_tokens=1, output_tokens=1, total_tokens=2),
                finish_reason="stop", latency_ms=0.0)

        fp.chat = counting_chat
        return fp

    client = make_client_with(factory)
    try:
        with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
            # 使用无 fallback 的模型，专注测试重试逻辑
            print(f"  输入: 429 错误持续失败2次后成功, model=deepseek-chat-backup")
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat-backup",
                "messages": [{"role": "user", "content": "重试测试"}],
            })
            print(f"  输出: status={resp.status_code}, "
                  f"attempts={call_count}, retries={resp.json().get('retries')}, "
                  f"sleep_calls={[f'{s:.2f}s' for s in sleep_calls]}")
            assert resp.status_code == 200
            assert resp.json()["retries"] >= 1
            assert len(sleep_calls) >= 1
            # 退避间隔递增（指数）
            for i in range(1, len(sleep_calls)):
                assert sleep_calls[i] > sleep_calls[i-1], "退避应递增"
            print(f"        退避递增: {' → '.join(f'{s:.2f}s' for s in sleep_calls)}")
    finally:
        stop_client(client)


def test_resilience_final_failure_after_max_retries():
    """韧性·最终失败：重试达到上限后返回统一错误码"""
    print("\n[韧性·重试最终失败] 达到重试上限后返回 502 + all_candidates_failed")
    call_count = 0
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    def factory(cfg):
        fp = FakeProvider(error=ProviderError("上游服务不可用", status_code=502))
        # 包装 chat 以计数
        original_chat = fp.chat

        async def counting_chat(req):
            nonlocal call_count
            call_count += 1
            return await original_chat(req)

        fp.chat = counting_chat
        return fp

    client = make_client_with(factory)
    try:
        with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
            # 使用无 fallback 的模型，验证单模型的重试次数
            print(f"  输入: 502 错误，持续失败, model=deepseek-chat-backup")
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat-backup",
                "messages": [{"role": "user", "content": "失败测试"}],
            })
            print(f"  输出: status={resp.status_code}, code={resp.json()['error']['code']}")
            print(f"        实际尝试次数={call_count}, 退避次数={len(sleep_calls)}")
            assert resp.status_code == 502
            assert resp.json()["error"]["code"] == "all_candidates_failed"
            # CONNECTION 阶段策略 max_retries=3 → 4 次尝试
            assert call_count == 4
            assert len(sleep_calls) == 3
    finally:
        stop_client(client)


def test_resilience_rate_limit_per_model():
    """韧性·按模型限流：独立令牌桶，超限返回 429 + rate_limit_exceeded"""
    print("\n[韧性·限流] 按模型独立限流：超限返回 429")
    from main import app
    client = make_client_with(lambda cfg: FakeProvider(
        result=ProviderResult(
            content="ok", model_used=cfg.model_name,
            usage=UsageInfo(input_tokens=1, output_tokens=1, total_tokens=2))))
    try:
        model_limiter = app.state.gateway.model_limiter
        # 手动将 deepseek-chat 的令牌桶打空（剩 0 令牌）
        key = f"model:deepseek-chat"
        model_limiter._buckets[key] = {"_tokens": 0, "_last_refill": time.monotonic()}

        print(f"  输入: model=deepseek-chat 令牌桶已耗尽（模拟高频请求）")
        resp = client.post("/v1/chat/completions", json={
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "限流测试"}],
        })
        print(f"  输出: status={resp.status_code}, code={resp.json()['error']['code']}")
        print(f"        headers: "
              f"X-RateLimit-Limit={resp.headers.get('X-RateLimit-Limit')}, "
              f"Retry-After={resp.headers.get('Retry-After')}")
        assert resp.status_code == 429
        assert resp.json()["error"]["code"] == "rate_limit_exceeded"
        assert "X-RateLimit-Limit" in resp.headers
        assert "Retry-After" in resp.headers
        assert int(resp.headers["Retry-After"]) >= 1

        # 另一个模型不受影响（桶独立）
        # 重新打满 claude 的令牌
        model_limiter._buckets["model:claude"] = {
            "_tokens": model_limiter.capacity, "_last_refill": time.monotonic()}
        resp2 = client.post("/v1/chat/completions", json={
            "model": "claude",
            "messages": [{"role": "user", "content": "另一模型"}],
        })
        print(f"  输入: model=claude（另一模型，令牌充足）")
        print(f"  输出: status={resp2.status_code}")
        assert resp2.status_code == 200, "不同模型的限流桶应相互独立"
    finally:
        stop_client(client)


def test_resilience_400_no_retry():
    """韧性·不可重试错误：400 类错误不重试、立即失败"""
    print("\n[韧性·不可重试] 400 错误不触发重试")
    call_count = 0
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    def factory(cfg):
        fp = FakeProvider(error=ProviderError("参数错误", status_code=400))
        original_chat = fp.chat

        async def counting_chat(req):
            nonlocal call_count
            call_count += 1
            return await original_chat(req)

        fp.chat = counting_chat
        return fp

    client = make_client_with(factory)
    try:
        with mock.patch("app.call_control.asyncio.sleep", new=fake_sleep):
            print(f"  输入: 400 参数错误（不可重试）")
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "参数错误测试"}],
            })
            print(f"  输出: status={resp.status_code}, 尝试次数={call_count}, "
                  f"sleep次数={len(sleep_calls)}")
            assert resp.status_code == 400
            assert call_count == 1        # 只尝试 1 次
            assert sleep_calls == []      # 无退避等待
    finally:
        stop_client(client)


# ============================================================
# 主流程
# ============================================================

def main():
    cases = [
        ("[统一抽象层] 动态路由（按 model 分发）", test_unified_abstraction_model_routing),
        ("[统一抽象层] 请求体格式统一", test_unified_abstraction_request_format),
        ("[统一抽象层] 响应格式统一", test_unified_abstraction_response_format),
        ("[统一抽象层] 模型不存在 404", test_unified_abstraction_model_not_found),

        ("[核心能力·流式] SSE 事件序列", test_streaming_sse_format),
        ("[核心能力·结构化] JSON Schema 输出", test_structured_output_json_schema),
        ("[核心能力·提示词] 版本管理+变量替换", test_prompt_template_versioning),

        ("[可观测·Token] 用量统计", test_observability_token_stats),
        ("[可观测·延迟] 总延迟 + Trace 字段", test_observability_latency_fields),
        ("[可观测·流式延迟] TTFT + 延迟分解", test_observability_stream_ttft),

        ("[韧性·错误码] 统一错误码封装", test_resilience_error_codes),
        ("[韧性·重试] 指数退避重试", test_resilience_exponential_backoff_retries),
        ("[韧性·重试最终失败] 达上限返回 502", test_resilience_final_failure_after_max_retries),
        ("[韧性·限流] 按模型独立限流 429", test_resilience_rate_limit_per_model),
        ("[韧性·不可重试] 400 不重试", test_resilience_400_no_retry),
    ]

    passed = failed = 0
    print("=" * 68)
    print("AI 服务接口综合测试 —— 4 大模块 / 16 用例")
    print("=" * 68)
    for name, fn in cases:
        if run_case(name, fn):
            passed += 1
        else:
            failed += 1
    print(f"\n{'='*68}")
    print(f"汇总: 共 {passed+failed} 个用例 | 通过 {passed} | 失败 {failed}")
    print("=" * 68)
    import sys
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
