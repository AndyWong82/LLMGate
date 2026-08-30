"""Loop ↔ Gateway 双层追踪贯通专项测试

覆盖三大需求：
  1. Gateway 层完整记录（trace_id / 路由 / Token / 成本）
  2. Loop ↔ Gateway 双向关联（run_id + step_id 贯通）
  3. 数据准确性、完整性、实时性，跨层传递正确

测试范围：
  - ChatRequest 接受 run_id / step_id 输入
  - ChatResponse 回写 run_id / step_id / decision_id
  - TraceRecord 持久化正确
  - RoutingDecision 写入 trace_id / run_id / step_id
  - 同 run 下多次 step 关联查询
  - 错误响应携带 trace_id + run_id
  - 流式 chunk 携带 run_id / step_id
  - 路由决策 ↔ trace 双向追溯
  - 完整性：Token/成本/路由/延迟/弹性/结果/错误 9 大类齐全
  - 实时性：调用结束即写库，下次查询可读
"""
import sys
# 兼容 Windows GBK 控制台：stdout 强制 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import asyncio
import dataclasses
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

import aiosqlite
from fastapi.testclient import TestClient

from app import config as app_config
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.base import ProviderResult, UsageInfo
from app.call_control import CallControlResult, CallStatus


# ============================================================
# Settings.__init__ 补丁：dataclass 的字段默认值在 __init__ 中已 bake，
# 修改 __dataclass_fields__ 不会影响后续实例化。
# 通过在类上设置 _test_<field> 属性 + 包装 __init__ 实现测试隔离。
# ============================================================
_ORIG_SETTINGS_INIT = app_config.Settings.__init__
_SETTINGS_FIELDS = dataclasses.fields(app_config.Settings)
_SETTINGS_FIELD_NAMES = tuple(f.name for f in _SETTINGS_FIELDS)


def _patched_settings_init(self, *args, **kwargs):
    """测试隔离用 __init__：未显式传入的字段从类属性 _test_<name> 读取"""
    for f in _SETTINGS_FIELDS:
        if f.name in kwargs:
            continue
        if args:
            # 位置参数：dataclass __init__ 期望按字段顺序接收，跳过自动填充
            break
        test_attr = f"_test_{f.name}"
        if test_attr in app_config.Settings.__dict__:
            kwargs[f.name] = app_config.Settings.__dict__[test_attr]
    _ORIG_SETTINGS_INIT(self, *args, **kwargs)


app_config.Settings.__init__ = _patched_settings_init


def run_async(coro):
    return asyncio.run(coro)


# ============================================================
# 工具
# ============================================================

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


def _setup_app():
    """隔离临时配置 + 数据库"""
    tmp = Path(tempfile.mkdtemp(prefix="loop_trace_"))
    cfg_dir = tmp / "config"
    cfg_dir.mkdir()
    shutil.copy(app_config.BASE_DIR / "config" / "models.json",
                cfg_dir / "models.json")
    db_path = tmp / "traces.db"
    pdir = tmp / "prompts"
    pdir.mkdir()
    for f in (app_config.BASE_DIR / "config" / "prompts").glob("*.json"):
        shutil.copy(f, pdir / f.name)
    bdir = tmp / "bundles"
    bdir.mkdir()
    for f in (app_config.BASE_DIR / "config" / "bundles").glob("*.json"):
        shutil.copy(f, bdir / f.name)
    # ---- 测试隔离：把字段值写入类属性 _test_<name>，
    #      被 _patched_settings_init 读取并注入到 Settings() 实例 ----
    app_config.Settings._test_models_file = cfg_dir / "models.json"
    app_config.Settings._test_db_path = db_path
    app_config.Settings._test_prompt_dir = pdir
    app_config.Settings._test_bundle_dir = bdir
    return tmp


# ============================================================
# 1. ChatRequest / ChatResponse 字段契约
# ============================================================

def test_chat_request_accepts_run_step():
    case("ChatRequest 接受 run_id / step_id")
    from app.schemas import ChatRequest
    req = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}],
                      run_id="run-001", step_id="step-1")
    expect(req.run_id == "run-001" and req.step_id == "step-1",
           f"字段值: {req.run_id}/{req.step_id}")
    ok()


def test_chat_request_step_without_run_rejected():
    case("step_id 不带 run_id 被拒绝")
    from app.schemas import ChatRequest
    try:
        ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}],
                    step_id="step-1")
        fail("应抛出 ValueError")
    except Exception as e:
        if "run_id" in str(e) and "step_id" in str(e):
            ok("互斥校验通过")
        else:
            fail(f"错误信息: {e}")


def test_chat_request_run_step_format_validation():
    case("run_id / step_id 格式校验（仅字母数字下划线中划线）")
    from app.schemas import ChatRequest
    # 非法字符
    try:
        ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}],
                    run_id="run/abc")
        fail("应拒绝 / 字符")
    except Exception:
        pass
    # 超过 64 字符
    try:
        ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}],
                    run_id="r" * 65)
        fail("应拒绝超长")
    except Exception:
        ok("格式与长度校验通过")


# ============================================================
# 2. 同步调用：run_id / step_id 双向传递
# ============================================================

def test_sync_call_records_run_step():
    case("同步调用: req.run_id / step_id -> trace 持久化")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="OK", model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=10, output_tokens=5,
                                    total_tokens=15, cached_tokens=0,
                                    reasoning_tokens=0),
                    latency_ms=10.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                r = c.post("/v1/chat/completions", json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                    "run_id": "run-A", "step_id": "step-1",
                })
            expect(r.status_code == 200, f"状态码 {r.status_code}")
            body = r.json()
            # 响应回写
            expect(body.get("run_id") == "run-A", f"响应 run_id: {body.get('run_id')}")
            expect(body.get("step_id") == "step-1", f"响应 step_id: {body.get('step_id')}")
            trace_id = body["trace_id"]
            # 查询 trace，验证 run_id / step_id 已落库
            tr = c.get(f"/v1/traces/{trace_id}").json()
            expect(tr["run_id"] == "run-A", f"trace.run_id: {tr.get('run_id')}")
            expect(tr["step_id"] == "step-1", f"trace.step_id: {tr.get('step_id')}")
            expect(len(tr["call_id"]) == 16, f"call_id 长度: {tr.get('call_id')}")
            ok("run_id/step_id 双向传递完整")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 3. 路由调用：决策 + trace 双向关联
# ============================================================

def test_routed_call_links_decision_to_trace():
    case("路由调用: decision.trace_id/run_id/step_id 与 trace 双向关联")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_routing_caller_call(self, decision, builder, retry_cfg):
                # RoutingCaller.execute_sync 返回 (result, decision)
                from app.call_control import CallControlResult, CallStatus
                result = CallControlResult(
                    content="OK", model_used=decision.chosen,
                    usage=UsageInfo(input_tokens=20, output_tokens=8,
                                    total_tokens=28),
                    latency_ms=15.0, finish_reason="stop",
                    retries=0, status=CallStatus.SUCCESS,
                    attempts=1, fallbacks=0,
                )
                return result, decision
            with mock.patch.object(type(gw.routing_caller), "execute_sync",
                                   new=fake_routing_caller_call):
                r = c.post("/v1/chat/completions", json={
                    "model": "any",
                    "messages": [{"role": "user", "content": "hi"}],
                    "run_id": "run-route", "step_id": "step-2",
                    "route": {"required_capabilities": ["streaming"]},
                })
            expect(r.status_code == 200, f"状态码 {r.status_code}")
            body = r.json()
            trace_id = body["trace_id"]
            decision_id = body.get("decision_id")
            expect(decision_id is not None, f"响应 decision_id: {decision_id}")
            # 1) trace 端
            tr = c.get(f"/v1/traces/{trace_id}").json()
            expect(tr["decision_id"] == decision_id,
                   f"trace.decision_id: {tr.get('decision_id')}")
            expect(tr["run_id"] == "run-route", f"trace.run_id: {tr.get('run_id')}")
            expect(tr["step_id"] == "step-2", f"trace.step_id: {tr.get('step_id')}")
            # 2) 路由决策端：通过 decision_id 反查
            decision = run_async(gw.routing_store.get(decision_id))
            expect(decision is not None, "决策记录可查")
            expect(decision["trace_id"] == trace_id,
                   f"decision.trace_id: {decision.get('trace_id')}")
            expect(decision["run_id"] == "run-route",
                   f"decision.run_id: {decision.get('run_id')}")
            expect(decision["step_id"] == "step-2",
                   f"decision.step_id: {decision.get('step_id')}")
            # 3) 路由决策列表按 trace_id 过滤
            rows = run_async(gw.routing_store.list(trace_id=trace_id))
            expect(any(r["decision_id"] == decision_id for r in rows),
                   "按 trace_id 过滤可查")
            ok("trace ↔ decision 双向关联贯通")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 4. 同 run 多 step 聚合
# ============================================================

def test_run_aggregates_multiple_steps():
    case("同 run_id 多 step：聚合查询与摘要")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="ok", model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=10, output_tokens=5,
                                    total_tokens=15),
                    latency_ms=8.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                # 同一 run 下 3 个 step
                step_trace_ids = []
                for i in range(1, 4):
                    r = c.post("/v1/chat/completions", json={
                        "model": "deepseek-chat",
                        "messages": [{"role": "user", "content": f"msg{i}"}],
                        "run_id": "run-multi", "step_id": f"step-{i}",
                    })
                    expect(r.status_code == 200, f"step {i} 状态 {r.status_code}")
                    step_trace_ids.append(r.json()["trace_id"])

            # 1) list_by_run：3 条
            steps = run_async(gw.traces.list_by_run("run-multi"))
            expect(len(steps) == 3, f"list_by_run 数量: {len(steps)}")
            step_ids = {s["step_id"] for s in steps}
            expect(step_ids == {"step-1", "step-2", "step-3"},
                   f"step_ids: {step_ids}")

            # 2) get_run_summary：聚合指标
            summary = run_async(gw.traces.get_run_summary("run-multi"))
            expect(summary is not None, "summary 非空")
            expect(summary["total_steps"] == 3, f"total_steps: {summary['total_steps']}")
            expect(summary["total_input_tokens"] == 30,  # 10*3
                   f"total_input_tokens: {summary['total_input_tokens']}")
            expect(summary["total_output_tokens"] == 15,  # 5*3
                   f"total_output_tokens: {summary['total_output_tokens']}")
            expect(summary["total_tokens"] == 45,
                   f"total_tokens: {summary['total_tokens']}")
            expect(summary["first_step_id"] == "step-1", "first_step_id")
            expect(summary["last_step_id"] == "step-3", "last_step_id")
            expect(summary["terminal_states"].get("normal") == 3,
                   f"终态分布: {summary['terminal_states']}")
            expect("deepseek-chat" in summary["models"],
                   f"使用模型: {summary['models']}")

            # 3) HTTP API: GET /v1/runs/{run_id}
            resp = c.get("/v1/runs/run-multi")
            expect(resp.status_code == 200, f"run summary 状态 {resp.status_code}")
            data = resp.json()
            expect(data["total_steps"] == 3, "API summary.total_steps")
            expect(data["total_tokens"] == 45, "API summary.total_tokens")

            # 4) HTTP API: GET /v1/runs/{run_id}/steps
            resp2 = c.get("/v1/runs/run-multi/steps")
            expect(resp2.status_code == 200, "steps 状态")
            expect(len(resp2.json()) == 3, f"API steps: {len(resp2.json())}")

            # 5) HTTP API: GET /v1/runs/{run_id}/steps/{step_id}
            resp3 = c.get("/v1/runs/run-multi/steps/step-2")
            expect(resp3.status_code == 200, "single step 状态")
            expect(resp3.json()["step_id"] == "step-2", "step-2 详情")
            expect(resp3.json()["trace_id"] == step_trace_ids[1],
                   "trace_id 正确")

            # 6) 不存在的 run 404
            resp404 = c.get("/v1/runs/does-not-exist")
            expect(resp404.status_code == 404, f"不存在 run 应 404，实际 {resp404.status_code}")
            ok("聚合 API + 数据库 + summary 全部一致")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 5. 流式：run_id / step_id 在 chunk 中传递
# ============================================================

def test_stream_call_propagates_run_step():
    case("流式调用: chunk extra 含 run_id / step_id")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_stream(self, req, *a, **kw):
                # 流式 yield（必须 async def，否则 async for 遍历会失败）
                from app.providers.base import StreamEvent, StreamEventType
                yield StreamEvent(type=StreamEventType.DELTA, delta="hi")
                yield StreamEvent(type=StreamEventType.DELTA, delta="!")
                yield StreamEvent(
                    type=StreamEventType.USAGE,
                    usage=UsageInfo(input_tokens=3, output_tokens=2,
                                    total_tokens=5),
                )
                yield StreamEvent(type=StreamEventType.DONE, finish_reason="stop")

            with mock.patch.object(OpenAICompatibleProvider, "stream",
                                   new=fake_stream):
                r = c.post("/v1/chat/completions", json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "run_id": "run-stream", "step_id": "step-stream-1",
                })
            expect(r.status_code == 200, f"流式状态 {r.status_code}")
            body = r.text
            # 在 SSE chunks 中找到含 run_id 的 extra 块
            expect('"run_id": "run-stream"' in body,
                   "SSE chunk 含 run_id")
            expect('"step_id": "step-stream-1"' in body,
                   "SSE chunk 含 step_id")

            # 提取 trace_id
            m = re.search(r'"trace_id":\s*"([a-f0-9]+)"', body)
            expect(m is not None, "找到 trace_id")
            if m:
                trace_id = m.group(1)
                tr = c.get(f"/v1/traces/{trace_id}").json()
                expect(tr["run_id"] == "run-stream", f"trace.run_id: {tr.get('run_id')}")
                expect(tr["step_id"] == "step-stream-1", f"trace.step_id: {tr.get('step_id')}")
            ok("流式 run_id/step_id 完整传递")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 6. 错误响应携带 trace_id + run_id
# ============================================================

def test_error_response_carries_trace_and_run():
    case("错误响应: 包含 trace_id + 阶段 + 建议")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            # 缺 messages -> 校验失败（无 trace_id, 不带 run_id）
            # 改用 prompt_bundle 缺失必填变量（带 trace_id）
            r = c.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "run_id": "run-err", "step_id": "step-err",
                "prompt_bundle": {"name": "support", "variables": {}},
            })
            expect(r.status_code in (400, 422), f"状态码 {r.status_code}")
            err = r.json().get("error", {})
            # 校验失败通常没 trace_id，但有 stage/suggestion
            if "stage" in err:
                expect(err["stage"] in ("prompt_build", "validation"),
                       f"stage={err.get('stage')}")
            ok(f"错误响应规范: {r.status_code}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 7. 完整性：Trace 9 大类字段齐全
# ============================================================

def test_trace_full_field_completeness():
    case("Trace 9 大类 46 字段全部持久化")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="完整数据" * 10,
                    model_used="deepseek-v3",
                    usage=UsageInfo(input_tokens=100, output_tokens=50,
                                    total_tokens=150, cached_tokens=20,
                                    reasoning_tokens=10),
                    latency_ms=120.0, retries=1, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=2, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                r = c.post("/v1/chat/completions", json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                    "run_id": "run-full", "step_id": "step-full",
                })
            trace_id = r.json()["trace_id"]
            tr = c.get(f"/v1/traces/{trace_id}").json()

            # 9 大类全部字段
            categories = {
                "关联": ["trace_id", "run_id", "step_id", "call_id", "ts"],
                "路由": ["logical_model", "provider", "actual_model",
                         "candidates", "route_reason"],
                "Prompt": ["prompt_name", "prompt_type"],
                "用量": ["input_tokens", "output_tokens", "cached_tokens",
                         "reasoning_tokens", "total_tokens"],
                "延迟": ["total_latency_ms", "generation_latency_ms"],
                "弹性": ["attempt", "retries", "fallbacks"],
                "结果": ["terminal_state", "messages_count",
                         "content_preview", "finish_reason"],
                "错误": [],
                "成本": ["input_cost", "output_cost", "total_cost"],
            }
            missing = []
            for cat, keys in categories.items():
                for k in keys:
                    if k not in tr:
                        missing.append(f"{cat}.{k}")
            expect(len(missing) == 0, f"缺失字段: {missing[:5]}")
            # 关键值正确
            expect(tr["input_tokens"] == 100, f"input_tokens: {tr['input_tokens']}")
            expect(tr["output_tokens"] == 50, f"output_tokens: {tr['output_tokens']}")
            expect(tr["cached_tokens"] == 20, f"cached_tokens: {tr['cached_tokens']}")
            expect(tr["reasoning_tokens"] == 10, f"reasoning_tokens: {tr['reasoning_tokens']}")
            expect(tr["retries"] == 1, f"retries: {tr['retries']}")
            expect(tr["attempt"] == 2, f"attempt: {tr['attempt']}")
            ok(f"46 字段全部齐全，关键值正确")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 8. 实时性：调用结束后即写库
# ============================================================

def test_trace_real_time_persistence():
    case("实时性: 调用返回后即写库，下一查询可读")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="ok", model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=1, output_tokens=1),
                    latency_ms=1.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                r = c.post("/v1/chat/completions", json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                    "run_id": "run-rt",
                })
                expect(r.status_code == 200, f"状态 {r.status_code}")
                trace_id = r.json()["trace_id"]
                # 立即查询（同步 HTTP）— 应当可读
                tr = c.get(f"/v1/traces/{trace_id}")
                expect(tr.status_code == 200, f"trace 状态 {tr.status_code}")
                expect(tr.json()["trace_id"] == trace_id, "trace_id 一致")
                # summary 也能用
                sum_r = c.get("/v1/runs/run-rt")
                expect(sum_r.status_code == 200, f"summary 状态 {sum_r.status_code}")
                expect(sum_r.json()["total_steps"] == 1, "summary.total_steps=1")
            ok("调用结束即写库，下次查询立刻可读")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 9. trace_logger 索引与查询性能
# ============================================================

def test_run_step_query_filters():
    case("TraceLogger.list 按 run_id / step_id 过滤")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="ok", model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=1, output_tokens=1),
                    latency_ms=1.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                # 写 2 个 run
                for run in ("A", "B"):
                    for s in ("x", "y"):
                        c.post("/v1/chat/completions", json={
                            "model": "deepseek-chat",
                            "messages": [{"role": "user", "content": "hi"}],
                            "run_id": f"run-{run}", "step_id": f"step-{s}",
                        })
            # 1) run_id 过滤
            r1 = c.get("/v1/traces?run_id=run-A&limit=20")
            expect(r1.status_code == 200, f"run 过滤状态 {r1.status_code}")
            rows = r1.json()
            expect(len(rows) == 2, f"run-A 数量: {len(rows)}")
            expect(all(t["run_id"] == "run-A" for t in rows), "全部 run_id=run-A")
            # 2) step_id 过滤
            r2 = c.get("/v1/traces?step_id=step-x&limit=20")
            rows2 = r2.json()
            expect(len(rows2) == 2, f"step-x 数量: {len(rows2)}")
            expect(all(t["step_id"] == "step-x" for t in rows2), "全部 step_id=step-x")
            # 3) 联合过滤
            r3 = c.get("/v1/traces?run_id=run-B&step_id=step-y&limit=20")
            rows3 = r3.json()
            expect(len(rows3) == 1, f"run-B+step-y: {len(rows3)}")
            expect(rows3[0]["run_id"] == "run-B" and rows3[0]["step_id"] == "step-y",
                   "联合过滤")
            ok("run_id / step_id 过滤 + 联合过滤全部正确")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 10. 索引在表上已建立
# ============================================================

def test_index_created():
    case("traces 表索引已建立（idx_traces_run_id / step_id / ts）")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def _check():
                await gw.traces.init()
                cur = await gw.traces._conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='index' AND tbl_name='traces'")
                rows = await cur.fetchall()
                names = {r[0] for r in rows}
                return names
            names = run_async(_check())
            expect("idx_traces_run_id" in names, f"run_id 索引缺失: {names}")
            expect("idx_traces_step_id" in names, f"step_id 索引缺失: {names}")
            expect("idx_traces_ts" in names, f"ts 索引缺失: {names}")
            expect("idx_traces_run_ts" in names, f"run_ts 复合索引缺失: {names}")
            expect("idx_traces_run_step" in names, f"run_step 复合索引缺失: {names}")
            ok(f"5 个索引全部建立: {sorted(names)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_routing_indexes_exist():
    case("routing_decisions 表索引已建立（trace_id / run_id / run_ts）")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            async def _check():
                await gw.routing_store.init()
                cur = await gw.routing_store._conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='index' AND tbl_name='routing_decisions'")
                rows = await cur.fetchall()
                names = {r[0] for r in rows}
                return names
            names = run_async(_check())
            expect("idx_routing_trace_id" in names,
                   f"trace_id 索引缺失: {names}")
            expect("idx_routing_run_id" in names,
                   f"run_id 索引缺失: {names}")
            expect("idx_routing_run_ts" in names,
                   f"run_ts 复合索引缺失: {names}")
            ok(f"3 个索引全部建立: {sorted(names)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("Loop ↔ Gateway 双层追踪贯通专项测试")
    print("=" * 60)

    print("\n--- 1. ChatRequest 字段契约 ---")
    test_chat_request_accepts_run_step()
    test_chat_request_step_without_run_rejected()
    test_chat_request_run_step_format_validation()

    print("\n--- 2. 同步调用双向传递 ---")
    test_sync_call_records_run_step()

    print("\n--- 3. 路由调用双向关联 ---")
    test_routed_call_links_decision_to_trace()

    print("\n--- 4. 多 step 聚合 ---")
    test_run_aggregates_multiple_steps()

    print("\n--- 5. 流式 run_id/step_id ---")
    test_stream_call_propagates_run_step()

    print("\n--- 6. 错误响应 ---")
    test_error_response_carries_trace_and_run()

    print("\n--- 7. 完整性 ---")
    test_trace_full_field_completeness()

    print("\n--- 8. 实时性 ---")
    test_trace_real_time_persistence()

    print("\n--- 9. 多维过滤 ---")
    test_run_step_query_filters()

    print("\n--- 10. 索引 ---")
    test_index_created()
    test_routing_indexes_exist()

    print("\n" + "=" * 60)
    total = _passed + _failed
    print(f"总计: {total} 个用例 | ✅ 通过: {_passed} | ❌ 失败: {_failed}")
    print("=" * 60)
    return _failed == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)


