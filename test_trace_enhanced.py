"""Trace 系统扩展专项测试

覆盖 9 大类字段：
  1. TraceRecord 模型完整性（45 字段）
  2. TraceLogger 基本 CRUD（保存 / 查询单条 / 列表）
  3. 多维度过滤（model / prompt_name / terminal_state）
  4. JSON 字段序列化/反序列化（candidates / rejected_candidates）
  5. 表结构自动迁移（旧表升级到新字段）
  6. 全链路追踪：同步调用 trace 9 大类字段完整性
  7. 全链路追踪：流式调用 trace 延迟分解（TTFT / generation / total）
  8. 全链路追踪：Prompt Bundle 元数据集成（name/version/hash/type）
  9. 全链路追踪：路由调用 trace 路由信息（候选/拒绝原因）
  10. 成本拆分：input_cost + output_cost = total_cost
"""
import asyncio
import json
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app import config as app_config
from app.trace_logger import TraceLogger, TraceRecord

# ---------- 工具 ----------

def run_async(coro):
    return asyncio.run(coro)


_tmp = None  # 用于 API 测试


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


# ============================================================
# 1. TraceRecord 模型完整性
# ============================================================

def test_record_9_categories():
    case("模型-9 大类 45 字段完整性")
    # 直接构造一个完整的 TraceRecord 并验证所有字段
    rec = TraceRecord(
        trace_id="t001", ts="2026-01-01 00:00:00",
        run_id="r001", step_id="s001", call_id="c001",
        logical_model="deepseek-chat", provider="openai_compatible",
        actual_model="deepseek-v3",
        candidates=["deepseek-chat", "qwen-plus"],
        rejected_candidates=[
            {"model": "gpt-4", "reason": "超预算"}
        ],
        route_reason="能力匹配度最高",
        prompt_name="support", prompt_version="1.1.0",
        prompt_hash="abc123def456", prompt_schema_version="1",
        prompt_type="bundle",
        input_tokens=100, output_tokens=50, cached_tokens=20,
        reasoning_tokens=10, total_tokens=150,
        queue_latency_ms=5.0, route_latency_ms=12.0, ttft_ms=120.0,
        generation_latency_ms=300.0, total_latency_ms=437.0,
        attempt=2, retries=1, fallbacks=0,
        timeout_budget_ms=30000.0, used_timeout_ms=437.0,
        finish_reason="stop", terminal_state="normal",
        validation_result="passed",
        messages_count=5, content_preview="你好",
        error_code=None, error_message=None,
        http_status=200, provider_request_id="req-xyz",
        error_category=None,
        input_cost=0.0001, output_cost=0.0002,
        cached_cost=0.00002, total_cost=0.0003,
    )
    d = rec.model_dump()
    # 验证 9 大类的关键字段都存在
    categories = {
        "关联": ["trace_id", "run_id", "step_id", "call_id", "ts"],
        "路由": ["logical_model", "provider", "actual_model",
                 "candidates", "rejected_candidates", "route_reason"],
        "Prompt": ["prompt_name", "prompt_version", "prompt_hash",
                   "prompt_schema_version", "prompt_type"],
        "用量": ["input_tokens", "output_tokens", "cached_tokens",
                 "reasoning_tokens", "total_tokens"],
        "延迟": ["queue_latency_ms", "route_latency_ms", "ttft_ms",
                 "generation_latency_ms", "total_latency_ms"],
        "弹性": ["attempt", "retries", "fallbacks",
                 "timeout_budget_ms", "used_timeout_ms"],
        "结果": ["finish_reason", "terminal_state", "validation_result",
                 "messages_count", "content_preview"],
        "错误": ["error_code", "error_message", "http_status",
                 "provider_request_id", "error_category"],
        "成本": ["input_cost", "output_cost", "cached_cost", "total_cost"],
    }
    for cat, keys in categories.items():
        for k in keys:
            if k not in d:
                fail(f"{cat} 类缺少字段 {k}")
                return
    expect(len(d) >= 45, f"字段数应 >= 45，实际 {len(d)}")
    ok(f"{len(d)} 个字段，9 大类齐全")


def test_record_to_row_and_back():
    case("模型-to_row / 反序列化 一致性")
    rec = TraceRecord(
        trace_id="t002", ts="2026-01-01 00:00:00",
        logical_model="m", actual_model="u",
        candidates=["a", "b"],
        rejected_candidates=[{"model": "c", "reason": "x"}],
        prompt_name="p", prompt_version="1.0",
        input_tokens=10, output_tokens=5, total_tokens=15,
        total_latency_ms=100.0,
        terminal_state="normal",
        total_cost=0.001,
    )
    row = rec.to_row()
    # 从 row 重建 dict
    from app.trace_logger import _row_keys
    d = TraceLogger._row_to_dict(row)
    expect(d["trace_id"] == rec.trace_id, "trace_id 一致")
    expect(d["candidates"] == rec.candidates, "candidates 反序列化一致")
    expect(d["rejected_candidates"] == rec.rejected_candidates,
           "rejected_candidates 反序列化一致")
    expect(d["total_latency_ms"] == rec.total_latency_ms, "延迟一致")
    ok()


# ============================================================
# 2-5. TraceLogger 功能
# ============================================================

def _make_logger():
    tmp = Path(tempfile.mkdtemp(prefix="trace_test_"))
    logger = TraceLogger(tmp / "traces.db")
    run_async(logger.init())
    return logger, tmp


def test_logger_save_and_get():
    case("存储-保存与查询单条")
    logger, tmp = _make_logger()
    try:
        rec = TraceRecord(
            trace_id="abc123", ts="2026-01-01 00:00:00",
            logical_model="deepseek-chat", actual_model="deepseek-v3",
            input_tokens=100, output_tokens=50, total_tokens=150,
            total_latency_ms=200.0, terminal_state="normal",
            total_cost=0.0005,
            candidates=["deepseek-chat", "qwen-plus"],
        )
        run_async(logger.save(rec))
        d = run_async(logger.get("abc123"))
        expect(d is not None, "查询到记录")
        expect(d["trace_id"] == "abc123", "trace_id 匹配")
        expect(d["logical_model"] == "deepseek-chat", "逻辑模型正确")
        expect(d["actual_model"] == "deepseek-v3", "实际模型正确")
        expect(d["input_tokens"] == 100, "输入 tokens 正确")
        expect(d["candidates"] == ["deepseek-chat", "qwen-plus"],
               "candidates 列表正确")
        expect(d["terminal_state"] == "normal", "终态正确")
        ok()
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


def test_logger_list_filters():
    case("存储-多维度过滤查询")
    logger, tmp = _make_logger()
    try:
        # 插入多条不同属性的记录
        records = [
            TraceRecord(trace_id="t1", ts="2026-01-01 00:00:01",
                        logical_model="model-a", actual_model="up-a",
                        terminal_state="normal", prompt_name="p1",
                        total_latency_ms=100, total_cost=0.001),
            TraceRecord(trace_id="t2", ts="2026-01-01 00:00:02",
                        logical_model="model-b", actual_model="up-b",
                        terminal_state="error", prompt_name="p1",
                        total_latency_ms=200, total_cost=0.002),
            TraceRecord(trace_id="t3", ts="2026-01-01 00:00:03",
                        logical_model="model-a", actual_model="up-a",
                        terminal_state="normal", prompt_name="p2",
                        total_latency_ms=300, total_cost=0.003),
        ]
        for r in records:
            run_async(logger.save(r))

        all_list = run_async(logger.list(limit=10))
        expect(len(all_list) == 3, f"全部 3 条，实际 {len(all_list)}")

        by_terminal = run_async(logger.list(terminal_state="error"))
        expect(len(by_terminal) == 1 and by_terminal[0]["trace_id"] == "t2",
               "按 terminal_state 过滤")

        by_model = run_async(logger.list(model="model-a"))
        ids = {r["trace_id"] for r in by_model}
        expect(ids == {"t1", "t3"}, f"按 model 过滤: {ids}")

        by_prompt = run_async(logger.list(prompt_name="p2"))
        expect(len(by_prompt) == 1 and by_prompt[0]["trace_id"] == "t3",
               "按 prompt_name 过滤")

        ok("4 种过滤方式均正确")
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


def test_logger_get_nonexistent():
    case("存储-不存在的 trace 返回 None")
    logger, tmp = _make_logger()
    try:
        d = run_async(logger.get("nonexistent"))
        expect(d is None, "返回 None")
        ok()
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


def test_logger_migration():
    case("存储-表结构自动迁移（旧库升级）")
    import aiosqlite
    tmp = Path(tempfile.mkdtemp(prefix="trace_mig_"))
    db_path = tmp / "old.db"

    # 先用旧表结构建库（只有 trace_id, ts, model_name 等旧字段）
    async def _old_setup():
        conn = await aiosqlite.connect(db_path)
        await conn.execute(
            "CREATE TABLE traces (trace_id TEXT PRIMARY KEY, "
            "ts TEXT, model_name TEXT, model_used TEXT, "
            "prompt_template TEXT, prompt_template_version TEXT, "
            "input_tokens INTEGER, output_tokens INTEGER, "
            "cost REAL, latency_ms REAL, retries INTEGER, "
            "status TEXT, error TEXT, messages_count INTEGER, "
            "content_preview TEXT)")
        await conn.execute(
            "INSERT INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("old-t1", "2025-01-01", "m", "u", None, None,
             10, 5, 0.01, 100.0, 0, "success", None, 3, "hi"))
        await conn.commit()
        await conn.close()

    run_async(_old_setup())

    # 用新 TraceLogger 打开，应自动迁移
    logger = TraceLogger(db_path)
    run_async(logger.init())
    try:
        d = run_async(logger.get("old-t1"))
        expect(d is not None, "旧记录仍可读")
        # 新字段应存在且为 None 或默认值
        expect("terminal_state" in d, "新字段 terminal_state 存在")
        expect("ttft_ms" in d, "新字段 ttft_ms 存在")
        expect("total_cost" in d, "新字段 total_cost 存在")
        expect("input_cost" in d, "新字段 input_cost 存在")
        expect("candidates" in d, "新字段 candidates 存在")
        ok("旧数据迁移后可完整读取")
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 6-10. 全链路追踪（HTTP API 集成）
# ============================================================

def _setup_app():
    """复制配置到临时目录，初始化 TestClient"""
    global _tmp
    _tmp = Path(tempfile.mkdtemp(prefix="trace_api_"))

    # models
    models_dir = _tmp / "config"
    models_dir.mkdir(parents=True)
    src_models = app_config.BASE_DIR / "config" / "models.json"
    shutil.copy(src_models, models_dir / "models.json")
    app_config.Settings.model_config = models_dir / "models.json"

    # prompts
    prompts_dir = _tmp / "prompts"
    prompts_dir.mkdir()
    src_prompts = app_config.BASE_DIR / "config" / "prompts"
    for f in src_prompts.glob("*.json"):
        shutil.copy(f, prompts_dir / f.name)
    app_config.Settings.prompt_dir = prompts_dir

    # bundles
    bundles_dir = _tmp / "bundles"
    bundles_dir.mkdir()
    src_bundles = app_config.BASE_DIR / "config" / "bundles"
    for f in src_bundles.glob("*.json"):
        shutil.copy(f, bundles_dir / f.name)
    app_config.Settings.bundle_dir = bundles_dir

    app_config.Settings.db_path = _tmp / "traces.db"


def test_api_sync_trace_full_fields():
    case("API-同步调用 trace 9 大类字段完整性")
    _setup_app()
    from main import app
    try:
        with TestClient(app) as client:
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
            })
            expect(resp.status_code == 200, f"状态 {resp.status_code}")
            trace_id = resp.json()["trace_id"]

            trace_resp = client.get(f"/v1/traces/{trace_id}")
            expect(trace_resp.status_code == 200, "trace 查询成功")
            td = trace_resp.json()

            # 验证 9 大类关键字段
            checks = [
                # 关联
                ("trace_id", trace_id),
                ("ts", lambda v: isinstance(v, str) and len(v) > 0),
                # 路由
                ("logical_model", "deepseek-chat"),
                ("actual_model", lambda v: v and len(v) > 0),
                # Prompt（未使用模板应为 None/空）
                ("prompt_name", None),
                ("prompt_type", None),
                # 用量
                ("input_tokens", lambda v: isinstance(v, int) and v > 0),
                ("output_tokens", lambda v: isinstance(v, int) and v > 0),
                ("total_tokens", lambda v: isinstance(v, int) and v > 0),
                # 延迟
                ("total_latency_ms", lambda v: isinstance(v, (int, float)) and v >= 0),
                # 弹性
                ("attempt", lambda v: isinstance(v, int) and v >= 1),
                # 结果
                ("terminal_state", "normal"),
                ("messages_count", 1),
                ("content_preview", lambda v: isinstance(v, str)),
                # 成本
                ("total_cost", lambda v: isinstance(v, (int, float)) and v >= 0),
                ("input_cost", lambda v: isinstance(v, (int, float)) and v >= 0),
                ("output_cost", lambda v: isinstance(v, (int, float)) and v >= 0),
            ]
            failures = []
            for key, expected in checks:
                actual = td.get(key)
                ok_flag = False
                if callable(expected):
                    ok_flag = expected(actual)
                else:
                    ok_flag = actual == expected
                if not ok_flag:
                    failures.append(f"{key}: 期望 {expected}, 实际 {actual}")
            if failures:
                fail("; ".join(failures[:3]))
            else:
                ok(f"9 大类 {len(checks)} 个关键字段全部正确")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


def test_api_stream_trace_latency_breakdown():
    case("API-流式调用 trace 延迟分解（TTFT/generation/total）")
    _setup_app()
    from main import app
    try:
        with TestClient(app) as client:
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            })
            expect(resp.status_code == 200, f"状态 {resp.status_code}")
            # 累积完整 SSE 流，提取 trace_id
            body = resp.text
            # 找到 trace_id（出现在最后一个 chunk 的 extra 中）
            import re
            m = re.search(r'"trace_id":\s*"([a-f0-9]+)"', body)
            expect(m is not None, "流中找到 trace_id")
            trace_id = m.group(1) if m else ""

            # 查询 trace
            td = client.get(f"/v1/traces/{trace_id}").json()
            expect(td["terminal_state"] == "normal", "流式终态 normal")
            expect(td["total_latency_ms"] > 0, "总延迟 > 0")
            # TTFT 在流式中应该被记录
            expect("ttft_ms" in td, "含 ttft_ms 字段")
            expect("generation_latency_ms" in td, "含 generation_latency_ms 字段")
            ok(f"流式 trace 延迟分解字段齐全，total={td['total_latency_ms']:.1f}ms")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


def test_api_bundle_trace_prompt_fields():
    case("API-Prompt Bundle 元数据集成到 trace")
    _setup_app()
    from main import app
    try:
        with TestClient(app) as client:
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "prompt_bundle": {
                    "name": "support",
                    "variables": {"question": "如何使用？"},
                },
            })
            expect(resp.status_code == 200, f"状态 {resp.status_code}")
            trace_id = resp.json()["trace_id"]

            td = client.get(f"/v1/traces/{trace_id}").json()
            expect(td["prompt_name"] == "support",
                   f"prompt_name: {td['prompt_name']}")
            expect(td["prompt_version"] is not None,
                   f"prompt_version: {td['prompt_version']}")
            expect(td["prompt_type"] == "bundle",
                   f"prompt_type: {td['prompt_type']}")
            expect(td["prompt_hash"] is not None and len(td["prompt_hash"]) == 16,
                   f"prompt_hash: {td['prompt_hash']}")
            ok(f"Bundle 元数据完整写入 trace (v{td['prompt_version']})")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


def test_api_routed_trace_routing_info():
    case("API-路由调用 trace 路由信息（候选/选择原因）")
    _setup_app()
    from main import app
    try:
        with TestClient(app) as client:
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "route": {"required_capabilities": ["streaming"]},
            })
            expect(resp.status_code == 200, f"状态 {resp.status_code}")
            trace_id = resp.json()["trace_id"]

            td = client.get(f"/v1/traces/{trace_id}").json()
            expect(isinstance(td["candidates"], list) and len(td["candidates"]) > 0,
                   f"candidates: {td['candidates']}")
            expect("route_reason" in td and td["route_reason"],
                   f"route_reason: {td['route_reason']}")
            expect("route_latency_ms" in td and td["route_latency_ms"] >= 0,
                   "route_latency_ms 存在")
            ok(f"路由 trace 候选数: {len(td['candidates'])}")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


def test_api_cost_breakdown():
    case("API-成本拆分：input_cost + output_cost ≈ total_cost")
    _setup_app()
    from main import app
    try:
        with TestClient(app) as client:
            resp = client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
            })
            trace_id = resp.json()["trace_id"]
            td = client.get(f"/v1/traces/{trace_id}").json()

            total = td["total_cost"]
            inp = td["input_cost"]
            out = td["output_cost"]
            # 容差：因为近似拆分（4:6）可能有浮点误差
            expect(abs((inp + out) - total) < total * 0.01 + 1e-9,
                   f"input({inp}) + output({out}) ≈ total({total})")
            expect(inp >= 0 and out >= 0 and total >= 0, "成本非负")
            ok(f"成本拆分合理: in={inp:.6f}, out={out:.6f}, total={total:.6f}")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


def test_api_trace_list_filters():
    case("API-trace 列表多过滤参数")
    _setup_app()
    from main import app
    try:
        with TestClient(app) as client:
            # 发起 2 次不同模型的调用
            client.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
            })
            client.post("/v1/chat/completions", json={
                "model": "qwen-plus",
                "messages": [{"role": "user", "content": "hi"}],
            })

            # 默认列表
            r1 = client.get("/v1/traces?limit=10")
            expect(r1.status_code == 200 and len(r1.json()) >= 2,
                   f"列表 {len(r1.json())} 条")

            # 按 model 过滤
            r2 = client.get("/v1/traces?model=deepseek-chat&limit=10")
            for t in r2.json():
                ok_flag = (t["logical_model"] == "deepseek-chat"
                           or t["actual_model"].startswith("deepseek"))
                if not ok_flag:
                    fail(f"model 过滤不正确: {t['logical_model']}")
                    break
            else:
                pass

            # 按 terminal_state 过滤
            r3 = client.get("/v1/traces?terminal_state=normal&limit=10")
            for t in r3.json():
                if t["terminal_state"] != "normal":
                    fail(f"terminal_state 过滤不正确: {t['terminal_state']}")
                    break

            ok("列表 + model + terminal_state 过滤正常")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("Trace 系统扩展专项测试")
    print("=" * 60)

    print("\n--- 1. TraceRecord 模型 ---")
    test_record_9_categories()
    test_record_to_row_and_back()

    print("\n--- 2-5. TraceLogger ---")
    test_logger_save_and_get()
    test_logger_list_filters()
    test_logger_get_nonexistent()
    test_logger_migration()

    print("\n--- 6-10. 全链路追踪 API ---")
    test_api_sync_trace_full_fields()
    test_api_stream_trace_latency_breakdown()
    test_api_bundle_trace_prompt_fields()
    test_api_routed_trace_routing_info()
    test_api_cost_breakdown()
    test_api_trace_list_filters()

    print("\n" + "=" * 60)
    total = _passed + _failed
    print(f"总计: {total} 个用例 | ✅ 通过: {_passed} | ❌ 失败: {_failed}")
    print("=" * 60)
    return _failed == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
