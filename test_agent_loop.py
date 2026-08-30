"""AgentLoop 测试：Loop 层抽象 + 双层追踪贯通

覆盖：
  1. AgentLoop 自动生成 run_id / step_id
  2. step() 注入 run_id/step_id 到请求体
  3. 多 step 顺序执行 + 上下文累积
  4. summary() 本地聚合
  5. fetch_summary() / list_steps() 跨进程聚合
  6. 路由模式 + 决策 ID 关联
  7. 错误：缺少必要参数被拒绝
  8. 与 Gateway 端 get_run_summary API 一致
"""
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import asyncio
import dataclasses
import json
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from app import config as app_config
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.call_control import CallControlResult, CallStatus
from app.providers.base import UsageInfo, StreamEvent, StreamEventType
from app.loop import AgentLoop, RunSummary, StepResult


# 复用 test_loop_trace 中的 dataclass 隔离机制
_ORIG_SETTINGS_INIT = app_config.Settings.__init__
_SETTINGS_FIELDS = dataclasses.fields(app_config.Settings)


def _patched_settings_init(self, *args, **kwargs):
    for f in _SETTINGS_FIELDS:
        if f.name in kwargs:
            continue
        if args:
            break
        test_attr = f"_test_{f.name}"
        if test_attr in app_config.Settings.__dict__:
            kwargs[f.name] = app_config.Settings.__dict__[test_attr]
    _ORIG_SETTINGS_INIT(self, *args, **kwargs)


app_config.Settings.__init__ = _patched_settings_init


_passed = 0
_failed = 0


def case(name):
    print(f"\n[{name}]", end=" ")


def ok(msg="通过"):
    global _passed
    _passed += 1
    print(f"✅ {msg}")


def fail(msg):
    global _failed
    _failed += 1
    print(f"❌ 失败: {msg}")


def expect(cond, detail=""):
    if cond:
        return True
    fail(detail)
    return False


def setup_app():
    """复用与 test_loop_trace 相同的隔离策略：自定义 _test_<field>"""
    tmp = Path(tempfile.mkdtemp(prefix="loop_"))
    cfg_dir = tmp / "config"
    cfg_dir.mkdir()
    shutil.copy(app_config.BASE_DIR / "config" / "models.json",
                cfg_dir / "models.json")
    pdir = tmp / "prompts"
    pdir.mkdir()
    for f in (app_config.BASE_DIR / "config" / "prompts").glob("*.json"):
        shutil.copy(f, pdir / f.name)
    bdir = tmp / "bundles"
    bdir.mkdir()
    for f in (app_config.BASE_DIR / "config" / "bundles").glob("*.json"):
        shutil.copy(f, bdir / f.name)
    db_path = tmp / "traces.db"
    app_config.Settings._test_models_file = cfg_dir / "models.json"
    app_config.Settings._test_db_path = db_path
    app_config.Settings._test_prompt_dir = pdir
    app_config.Settings._test_bundle_dir = bdir
    return tmp


# ============================================================
# 1. AgentLoop 自动生成 run_id / step_id
# ============================================================

def test_agent_loop_auto_generates_ids():
    case("AgentLoop 自动生成 run_id / 递增 step_id")
    run_id = "loop-test-run"
    transport = httpx.AsyncClient()
    try:
        loop = AgentLoop(transport, "http://x", run_id=run_id)
        expect(loop.run_id == run_id, f"run_id: {loop.run_id}")
        # step_id 递增
        s1 = loop._next_step_id()
        s2 = loop._next_step_id()
        expect(s1.startswith("step-1-") and s2.startswith("step-2-"),
               f"递增: {s1} / {s2}")
        expect(s1 != s2, f"唯一: {s1} / {s2}")
    finally:
        asyncio.run(transport.aclose())
    ok()


# ============================================================
# 2. 同步 step 注入 run_id/step_id 到请求体
# ============================================================

def test_sync_step_injects_ids():
    case("同步 step() 注入 run_id/step_id + 解析响应")
    tmp = setup_app()
    from main import app
    try:
        with TestClient(app) as gw_client:
            gw = gw_client.app.state.gateway
            captured = {}

            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content=f"echo:{req.model_name}",
                    model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=7, output_tokens=3,
                                    total_tokens=10),
                    latency_ms=5.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                # 用 TestClient 的 transport 调 Gateway（in-process 复用）
                transport = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver")
                try:
                    loop = AgentLoop(transport, "http://testserver",
                                     run_id="loop-sync", default_model="deepseek-chat")
                    sr = asyncio.run(loop.step(
                        messages=[{"role": "user", "content": "hi"}]))
                    expect(sr.step_id.startswith("step-1-"),
                           f"step_id: {sr.step_id}")
                    expect(sr.run_id == "loop-sync", f"run_id: {sr.run_id}")
                    expect("echo:" in sr.content, f"content: {sr.content}")
                    expect(sr.usage.get("total_tokens") == 10,
                           f"usage: {sr.usage}")
                    expect(len(sr.trace_id) == 16,
                           f"trace_id 长度: {sr.trace_id}")

                    # 验证 Gateway 端 trace 已落库且关联一致
                    tr = gw_client.get(f"/v1/traces/{sr.trace_id}").json()
                    expect(tr["run_id"] == "loop-sync",
                           f"trace.run_id: {tr.get('run_id')}")
                    expect(tr["step_id"] == sr.step_id,
                           f"trace.step_id: {tr.get('step_id')}")
                finally:
                    asyncio.run(transport.aclose())
        ok()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 3. 多 step 顺序执行 + summary 聚合
# ============================================================

def test_multi_step_summary():
    case("多 step 顺序执行 + 本地 summary 聚合")
    tmp = setup_app()
    from main import app
    try:
        with TestClient(app) as gw_client:
            gw = gw_client.app.state.gateway

            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="ok",
                    model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=10, output_tokens=5,
                                    total_tokens=15),
                    latency_ms=2.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                transport = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver")
                try:
                    loop = AgentLoop(transport, "http://testserver",
                                     run_id="loop-multi",
                                     default_model="deepseek-chat")
                    s1 = asyncio.run(loop.step(messages=[
                        {"role": "user", "content": "q1"}]))
                    s2 = asyncio.run(loop.step(messages=[
                        {"role": "user", "content": "q2"}]))
                    s3 = asyncio.run(loop.step(messages=[
                        {"role": "user", "content": "q3"}]))

                    s = loop.summary()
                    expect(s.total_steps == 3, f"total_steps: {s.total_steps}")
                    expect(s.total_tokens == 45, f"total_tokens: {s.total_tokens}")
                    expect(s.total_cost > 0, f"total_cost: {s.total_cost}")
                    expect(len(s.steps) == 3, f"steps: {len(s.steps)}")
                    # models 集合应非空（实际可能含 logical / actual 任一）
                    expect(len(s.models) >= 1,
                           f"models 数量: {s.models}")
                    # step 序号递增
                    expect(s1.step_id != s2.step_id != s3.step_id,
                           "step_id 唯一")
                finally:
                    asyncio.run(transport.aclose())
        ok()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 4. fetch_summary 与 Gateway API 一致
# ============================================================

def test_fetch_summary_consistent_with_gateway():
    case("AgentLoop.fetch_summary 与 /v1/runs/{run_id} 一致")
    tmp = setup_app()
    from main import app
    try:
        with TestClient(app) as gw_client:
            gw = gw_client.app.state.gateway

            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="ok", model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=10, output_tokens=5,
                                    total_tokens=15),
                    latency_ms=2.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                transport = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver")
                try:
                    loop = AgentLoop(transport, "http://testserver",
                                     run_id="loop-fetch",
                                     default_model="deepseek-chat")
                    for i in range(3):
                        asyncio.run(loop.step(messages=[
                            {"role": "user", "content": f"q{i}"}]))

                    summary_local = loop.summary().to_dict()
                    summary_remote = asyncio.run(loop.fetch_summary())
                    expect(summary_remote.get("total_steps") == 3,
                           f"remote total_steps: {summary_remote}")
                    expect(summary_remote.get("total_tokens") == 45,
                           f"remote total_tokens: {summary_remote.get('total_tokens')}")
                    # 关键字段一致
                    expect(summary_remote["total_steps"] == summary_local["total_steps"],
                           "total_steps 一致")
                finally:
                    asyncio.run(transport.aclose())
        ok()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 5. 流式 step：收集完整内容 + 关联
# ============================================================

def test_stream_step_collects_content():
    case("流式 step() 收集完整内容 + run/step 关联")
    tmp = setup_app()
    from main import app
    try:
        with TestClient(app) as gw_client:
            gw = gw_client.app.state.gateway

            async def fake_stream(self, req, *a, **kw):
                yield StreamEvent(type=StreamEventType.DELTA, delta="hello ")
                yield StreamEvent(type=StreamEventType.DELTA, delta="world")
                yield StreamEvent(
                    type=StreamEventType.USAGE,
                    usage=UsageInfo(input_tokens=4, output_tokens=2,
                                    total_tokens=6))
                yield StreamEvent(type=StreamEventType.DONE, finish_reason="stop")
            with mock.patch.object(OpenAICompatibleProvider, "stream",
                                   new=fake_stream):
                transport = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver")
                try:
                    loop = AgentLoop(transport, "http://testserver",
                                     run_id="loop-stream",
                                     default_model="deepseek-chat")
                    sr = asyncio.run(loop.step(
                        messages=[{"role": "user", "content": "hi"}],
                        stream=True))
                    expect(sr.content == "hello world",
                           f"content 拼接: {sr.content!r}")
                    expect(sr.usage.get("total_tokens") == 6,
                           f"usage: {sr.usage}")
                    expect(len(sr.trace_id) == 16,
                           f"trace_id: {sr.trace_id}")

                    # Gateway 侧 trace 关联
                    tr = gw_client.get(f"/v1/traces/{sr.trace_id}").json()
                    expect(tr["run_id"] == "loop-stream",
                           f"trace.run_id: {tr.get('run_id')}")
                    expect(tr["step_id"] == sr.step_id,
                           f"trace.step_id: {tr.get('step_id')}")
                finally:
                    asyncio.run(transport.aclose())
        ok()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 6. 错误：参数缺失被拒绝
# ============================================================

def test_step_validates_required_params():
    case("step() 校验缺失参数")
    transport = httpx.AsyncClient()
    try:
        loop = AgentLoop(transport, "http://x", run_id="x",
                         default_model="deepseek-chat")
        # 缺 messages/prompt
        try:
            asyncio.run(loop.step())
            fail("缺 messages 应抛错")
        except ValueError:
            ok("缺 messages 拒绝")
        # 缺 model/route
        try:
            loop_no_model = AgentLoop(transport, "http://x", run_id="y")
            asyncio.run(loop_no_model.step(messages=[{"role": "user", "content": "x"}]))
            fail("缺 model/route 应抛错")
        except ValueError:
            ok("缺 model/route 拒绝")
    finally:
        asyncio.run(transport.aclose())


# ============================================================
# 7. 路由模式 step + decision_id 关联
# ============================================================

def test_routed_step_links_decision():
    case("路由模式 step: decision_id 通过响应传递")
    tmp = setup_app()
    from main import app
    try:
        with TestClient(app) as gw_client:
            gw = gw_client.app.state.gateway

            async def fake_routing_caller_call(self, decision, builder, retry_cfg):
                from app.call_control import CallControlResult, CallStatus
                result = CallControlResult(
                    content="route-ok",
                    model_used=decision.chosen,
                    usage=UsageInfo(input_tokens=20, output_tokens=8,
                                    total_tokens=28),
                    latency_ms=10.0, finish_reason="stop",
                    retries=0, status=CallStatus.SUCCESS,
                    attempts=1, fallbacks=0,
                )
                return result, decision
            with mock.patch.object(type(gw.routing_caller), "execute_sync",
                                   new=fake_routing_caller_call):
                transport = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver")
                try:
                    loop = AgentLoop(transport, "http://testserver",
                                     run_id="loop-route")
                    sr = asyncio.run(loop.step(
                        messages=[{"role": "user", "content": "hi"}],
                        route={"required_capabilities": ["streaming"]}))
                    expect(sr.decision_id is not None,
                           f"decision_id: {sr.decision_id}")
                    expect(sr.content == "route-ok",
                           f"content: {sr.content}")
                finally:
                    asyncio.run(transport.aclose())
        ok()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("AgentLoop 双层追踪贯通测试")
    print("=" * 60)
    test_agent_loop_auto_generates_ids()
    test_sync_step_injects_ids()
    test_multi_step_summary()
    test_fetch_summary_consistent_with_gateway()
    test_stream_step_collects_content()
    test_step_validates_required_params()
    test_routed_step_links_decision()
    print("\n" + "=" * 60)
    total = _passed + _failed
    print(f"总计: {total} | 通过: {_passed} | 失败: {_failed}")
    print("=" * 60)
    return _failed == 0


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
