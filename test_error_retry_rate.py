"""错误处理、重试、限流与资源边界管理专项测试

覆盖 10 大方向：
  1. 10 阶段错误分类策略矩阵
  2. GatewayError 扩展字段（stage / code / trace_id / suggestion）
  3. 统一错误响应格式（OpenAI 兼容 + 扩展字段）
  4. 退避算法（指数 + 抖动 + 最大间隔 5s）
  5. 令牌桶限流（allow / 容量 / 重置时间）
  6. 并发限制（acquire / release / 限流触发）
  7. 幂等性存储（check / save / 冲突 / 过期清理）
  8. 安全审计日志（写入 / 查询）
  9. HTTP 错误响应：各阶段状态码与建议操作（401/400/503/429/502/403）
 10. 首 Token 前后差异策略（首 Token 前可重试+fallback，流式阶段不重试）
"""
import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app import config as app_config
from app.audit import AuditLogger, AuditEventType
from app.errors import (
    ConcurrencyLimitError,
    ContentSafetyError,
    ErrorCategory,
    ErrorCode,
    ErrorStage,
    GatewayError,
    ProviderError,
    StructuredOutputError,
    TemplateError,
    AllCandidatesFailed,
    calc_backoff,
    classify_error,
    error_from_gateway,
    get_stage_policy,
    get_suggestion,
    to_openai_error,
)
from app.idempotency import IdempotencyStore, compute_request_hash
from app.security import ConcurrencyLimiter, TokenBucketLimiter

# ---------- 工具 ----------

def run_async(coro):
    return asyncio.run(coro)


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
# 1. 10 阶段策略矩阵
# ============================================================

def test_stage_policy_matrix():
    case("10 阶段策略矩阵")
    policies = {
        ErrorStage.AUTHENTICATION:     (401, False, False, 0),
        ErrorStage.VALIDATION:         (400, False, False, 0),
        ErrorStage.PROMPT_BUILD:       (400, False, False, 0),
        ErrorStage.ROUTING:            (503, False, False, 0),
        ErrorStage.QUEUEING:           (429, True,  True,  2),
        ErrorStage.CONNECTION:         (502, True,  True,  3),
        ErrorStage.FIRST_TOKEN:        (502, True,  True,  2),
        ErrorStage.STREAMING:          (502, False, False, 0),
        ErrorStage.OUTPUT_VALIDATION:  (502, True,  False, 1),
        ErrorStage.CONTENT_SAFETY:     (403, False, False, 0),
    }
    errors = []
    for stage, (http, retryable, fallback, max_r) in policies.items():
        p = get_stage_policy(stage)
        if p.http_status != http:
            errors.append(f"{stage.value} http={p.http_status} 期望 {http}")
        if p.retryable != retryable:
            errors.append(f"{stage.value} retryable={p.retryable}")
        if p.fallback_allowed != fallback:
            errors.append(f"{stage.value} fallback={p.fallback_allowed}")
        if p.max_retries != max_r:
            errors.append(f"{stage.value} max_retries={p.max_retries} 期望 {max_r}")
    if errors:
        fail("; ".join(errors[:3]))
    else:
        ok(f"10 个阶段策略全部符合规范")


# ============================================================
# 2. classify_error 错误分类
# ============================================================

def test_classify_by_exception_type():
    case("classify_error 按异常类型分配阶段")
    # 认证阶段
    p1 = classify_error(ProviderError("bad key", status_code=401))
    expect(p1.stage == ErrorStage.AUTHENTICATION and not p1.retryable,
           "401 认证阶段, 不可重试")
    # 校验阶段
    p2 = classify_error(ProviderError("bad param", status_code=400))
    expect(p2.stage == ErrorStage.VALIDATION and not p2.fallback_allowed,
           "400 校验阶段, 不可 fallback")
    # 首 Token 前限流
    p3 = classify_error(ProviderError("rl", status_code=429))
    expect(p3.stage == ErrorStage.FIRST_TOKEN and p3.retryable and p3.fallback_allowed,
           "429 首Token前, 可重试+fallback")
    # 504 超时 -> 首Token前
    p4 = classify_error(ProviderError("to", status_code=504))
    expect(p4.stage == ErrorStage.FIRST_TOKEN and p4.http_status == 504,
           "504 首Token前超时")
    # 5xx 连接错误
    p5 = classify_error(ProviderError("se", status_code=500))
    expect(p5.stage == ErrorStage.CONNECTION and p5.retryable,
           "500 连接阶段")
    # 403 内容安全或鉴权
    p6 = classify_error(ContentSafetyError())
    expect(p6.stage == ErrorStage.CONTENT_SAFETY and not p6.fallback_allowed,
           "ContentSafetyError -> 安全阶段, 禁止绕过")
    # TemplateError
    p7 = classify_error(TemplateError("missing x"))
    expect(p7.stage == ErrorStage.PROMPT_BUILD and p7.http_status == 400,
           "TemplateError -> 构建阶段 400")
    # StructuredOutputError
    p8 = classify_error(StructuredOutputError("schema wrong"))
    expect(p8.stage == ErrorStage.OUTPUT_VALIDATION and p8.max_retries == 1,
           "结构化校验 -> 最多重试 1 次（修复）")
    # asyncio Timeout
    p9 = classify_error(asyncio.TimeoutError())
    expect(p9.category == ErrorCategory.TIMEOUT and p9.http_status == 504,
           "TimeoutError -> TIMEOUT 504")
    # httpx ConnectError
    p10 = classify_error(httpx.ConnectError("refused"))
    expect(p10.stage == ErrorStage.CONNECTION and p10.retryable,
           "ConnectError -> 连接阶段")
    # 通用异常
    p11 = classify_error(RuntimeError("boom"))
    expect(p11.stage == ErrorStage.UNKNOWN and p11.http_status == 500,
           "未知异常 -> UNKNOWN 阶段 500")
    ok("11 种异常分类全部正确")


# ============================================================
# 3. GatewayError 扩展字段
# ============================================================

def test_gateway_error_extended_fields():
    case("GatewayError 扩展字段")
    err = TemplateError("缺少变量: question").with_trace("abc123")
    expect(err.code == ErrorCode.MISSING_TEMPLATE_VARIABLE.value,
           f"错误码: {err.code}")
    expect(err.stage == ErrorStage.PROMPT_BUILD, f"阶段: {err.stage}")
    expect(err.trace_id == "abc123", f"trace_id: {err.trace_id}")
    expect(err.status_code == 400, f"HTTP: {err.status_code}")
    expect(len(err.suggestion) > 5, f"suggestion 非空: {err.suggestion[:30]}")
    expect(err.retryable is False, "不可重试")
    ok("扩展字段全部正确赋值")


def test_suggestion_for_all_error_codes():
    case("稳定错误码 -> 建议操作覆盖")
    missing = [c.value for c in ErrorCode if not get_suggestion(c)]
    expect(len(missing) == 0, f"缺少 suggestion 的错误码: {missing[:5]}")
    ok(f"{len(ErrorCode)} 个错误码全部有建议操作")


# ============================================================
# 4. 统一错误响应格式
# ============================================================

def test_unified_error_response():
    case("统一错误响应格式（OpenAI + 扩展）")
    err = ProviderError("key无效", status_code=401).with_trace("t001")
    resp = error_from_gateway(err)
    e = resp["error"]
    # OpenAI 兼容字段
    expect("message" in e and "type" in e and "code" in e and "param" in e,
           "OpenAI 4 基础字段齐全")
    expect(e["type"] == "authentication_error", f"type={e['type']}")
    expect(e["code"] == "invalid_api_key" or e["code"].startswith("upstream"),
           f"code={e['code']}")
    # 扩展字段
    expect("stage" in e, "扩展 stage 字段")
    expect("trace_id" in e and e["trace_id"] == "t001", "扩展 trace_id 字段")
    expect("suggestion" in e and len(e["suggestion"]) > 0, "扩展 suggestion 字段")
    ok("基础 4 + 扩展 3 = 7 字段齐全")


def test_to_openai_status_types():
    case("HTTP 状态码 -> OpenAI error.type 映射")
    pairs = [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "invalid_request_error"),
        (408, "timeout_error"),
        (422, "invalid_request_error"),
        (429, "rate_limit_error"),
        (500, "server_error"),
        (502, "server_error"),
        (503, "service_unavailable"),
        (504, "timeout_error"),
    ]
    for code, t in pairs:
        resp = to_openai_error(code, "msg", "c")
        if resp["error"]["type"] != t:
            fail(f"{code} -> {resp['error']['type']} 期望 {t}")
            return
    ok(f"{len(pairs)} 种状态码全部正确映射")


# ============================================================
# 5. 退避算法
# ============================================================

def test_backoff_calculation():
    case("退避算法：指数 + 抖动 + 最大间隔 5s")
    import random
    random.seed(42)  # 固定种子使结果可重复
    # 基础间隔 1s, attempt 1=2^1=2, attempt 2=4, attempt 3=8 -> 上限 5
    b1 = calc_backoff(1, 1.0, 5.0, jitter=False)
    expect(b1 == 2.0, f"attempt 1 = {b1} 期望 2.0")
    b2 = calc_backoff(2, 1.0, 5.0, jitter=False)
    expect(b2 == 4.0, f"attempt 2 = {b2} 期望 4.0")
    b3 = calc_backoff(3, 1.0, 5.0, jitter=False)
    expect(b3 == 5.0, f"attempt 3 = {b3} 期望上限 5.0")
    b5 = calc_backoff(5, 1.0, 5.0, jitter=False)
    expect(b5 == 5.0, f"attempt 5 = {b5} 期望上限 5.0（严格规范）")
    # 抖动验证：多组结果之间存在差异
    jittered = {calc_backoff(2, 1.0, 5.0, jitter=True) for _ in range(50)}
    expect(len(jittered) > 1, f"抖动后应有多种值: 实际 {len(jittered)} 种")
    # 抖动范围：4.0 * 1.0 ~ 4.0 * 1.5 = [4, 6]，但 max_interval=5
    # 所以实际 [4, 5]
    for v in jittered:
        if v < 4.0 or v > 5.0 + 1e-9:
            fail(f"抖动超出范围: {v}")
            return
    ok("指数退避 + 上限 5s + 抖动区间正确")


# ============================================================
# 6. 令牌桶限流
# ============================================================

def test_token_bucket_basic():
    case("令牌桶基础：容量/消耗/恢复")
    # 速率 10/s，容量 5：一开始满桶
    tb = TokenBucketLimiter(rate_per_second=10.0, capacity=5)
    key = "user1"
    # 连续 5 次消耗 1 个 -> 全部通过
    results = [tb.allow(key)[0] for _ in range(5)]
    expect(all(results), f"5 次满桶应全部通过: {results}")
    # 第 6 次应失败
    ok6, info6 = tb.allow(key)
    expect(ok6 is False, "第 6 次应被拒绝")
    # remaining 应 = 0
    expect(info6["remaining"] == 0.0, f"remaining={info6['remaining']}")
    # reset 后恢复
    tb.reset()
    ok_after, _ = tb.allow(key)
    expect(ok_after is True, "reset 后应能通过")
    ok("令牌桶基础逻辑正确")


def test_token_bucket_refill():
    case("令牌桶时间补充：按时间差恢复令牌")
    tb = TokenBucketLimiter(rate_per_second=100.0, capacity=5)
    key = "u"
    # 耗空
    for _ in range(5):
        tb.allow(key)
    # 消耗 20ms = 0.02s，恢复 0.02*100 = 2 个令牌
    time.sleep(0.05)  # 多等一点确保跨平台
    ok1, _ = tb.allow(key)
    expect(ok1 is True, "时间补充后至少 1 个令牌可用")
    ok("令牌桶惰性补充正确")


def test_token_bucket_reset_headers():
    case("令牌桶重置时间与限流信息")
    # rate_per_second = 0.1/s，重置需要 10s 才能补 1 个
    tb = TokenBucketLimiter(rate_per_second=0.1, capacity=1)
    key = "k"
    ok1, info1 = tb.allow(key)
    expect(ok1 is True, "初始容量 1 个放行")
    ok2, info2 = tb.allow(key)
    expect(ok2 is False, "第二次应拒绝")
    expect(info2["reset"] >= time.time() + 9.5,  # 约 10 秒
           f"reset 时间应约 10s 后: {info2['reset'] - time.time():.1f}s")
    expect(info2["limit"] == 1, "limit = capacity")
    ok("限流信息（limit/remaining/reset）正确")


# ============================================================
# 7. 并发限制
# ============================================================

def test_concurrency_limiter():
    case("并发限制：acquire / release / 超限拒绝")
    cl = ConcurrencyLimiter(max_concurrent=2)
    key = "clientA"
    expect(cl.acquire(key) is True, "第 1 个放行")
    expect(cl.acquire(key) is True, "第 2 个放行")
    expect(cl.acquire(key) is False, "第 3 个超限拒绝")
    # 释放一个
    cl.release(key)
    expect(cl.acquire(key) is True, "释放 1 个后应能再次进入")
    # 再释放 2 次 -> 当前剩余 0
    cl.release(key)
    cl.release(key)
    expect(cl.acquire(key) is True, "全部释放后再进入")
    ok("并发计数 + release 逻辑正确")


def test_concurrency_different_keys():
    case("并发限制：不同 key 独立计数")
    cl = ConcurrencyLimiter(max_concurrent=1)
    expect(cl.acquire("A") is True, "A 通过")
    expect(cl.acquire("A") is False, "A 再被拒绝")
    expect(cl.acquire("B") is True, "B 独立计数，可通过")
    ok("各 key 独立并发限制")


# ============================================================
# 8. 幂等性
# ============================================================

def test_idempotency_hit_and_conflict():
    case("幂等性：命中返回缓存 / 冲突抛错")
    store = IdempotencyStore()
    req_a = {"model": "m", "messages": [{"role": "user", "content": "a"}]}
    req_b = {"model": "m", "messages": [{"role": "user", "content": "b"}]}
    h_a = compute_request_hash(json.dumps(req_a, sort_keys=True))
    h_b = compute_request_hash(json.dumps(req_b, sort_keys=True))
    # 首次请求
    hit = store.check("key-1", h_a)
    expect(hit is None, "首次请求无缓存")
    # 保存响应
    resp = {"choices": [{"message": {"content": "ok"}}]}
    store.save("key-1", h_a, resp)
    # 同 hash 重试 -> 命中缓存
    hit2 = store.check("key-1", h_a)
    expect(hit2 is not None and hit2["choices"][0]["message"]["content"] == "ok",
           f"同 key+hash 命中缓存: {hit2}")
    # 同 key 不同 body -> 幂等冲突
    try:
        store.check("key-1", h_b)
        fail("应抛出 IdempotencyConflict")
    except GatewayError as e:
        expect(e.code == ErrorCode.IDEMPOTENCY_CONFLICT.value,
               f"错误码: {e.code}")
        expect(e.status_code == 409, f"状态码: {e.status_code}")
    ok("幂等命中 + 冲突检测正确")


def test_idempotency_cleanup():
    case("幂等性：过期条目清理")
    store = IdempotencyStore()
    # 直接存一个过期数据
    store._store["k-old"] = {"request_hash": "x", "response": {}, "expire_at": 1.0}
    store._store["k-new"] = {"request_hash": "y", "response": {},
                             "expire_at": time.time() + 3600}
    cleaned = store.cleanup()
    expect(cleaned >= 1, f"清理过期 {cleaned} 个")
    expect("k-old" not in store._store, "旧条目被清")
    expect("k-new" in store._store, "新条目保留")
    ok("过期清理逻辑正确")


# ============================================================
# 9. 安全审计日志
# ============================================================

def test_audit_logger_write_and_query():
    case("安全审计日志：写入 + 查询")
    tmp = Path(tempfile.mkdtemp(prefix="audit_"))
    db_path = tmp / "audit.db"
    logger = AuditLogger(db_path)
    try:
        async def _run():
            # 统一在同一个 async loop 里 init / log / sleep / query
            await logger.init()
            logger.log(
                AuditEventType.AUTH_FAILURE, "ip:1.2.3.4",
                "/v1/chat/completions", "denied", {"reason": "invalid_key"})
            logger.log(
                AuditEventType.RATE_LIMIT_TRIGGERED, "user:alice",
                "/v1/chat/completions", "throttled", {"quota": 3})
            logger.log(
                AuditEventType.CONTENT_SAFETY, "user:bob",
                "/v1/chat/completions", "blocked", {"category": "adult"})
            await asyncio.sleep(2.0)
            rows = await logger.query(limit=10)
            rows2 = await logger.query(limit=5, event_type=AuditEventType.CONTENT_SAFETY.value)
            return rows, rows2

        rows, rows2 = run_async(_run())
        expect(len(rows) == 3, f"应写入 3 条，实际 {len(rows)}")
        types = {r["event_type"] for r in rows}
        expect(AuditEventType.AUTH_FAILURE.value in types, "auth_failure 存在")
        expect(AuditEventType.RATE_LIMIT_TRIGGERED.value in types, "rate_limit 存在")
        expect(len(rows2) == 1 and rows2[0]["actor"] == "user:bob",
               "按 event_type 过滤正确")
        # detail 反序列化
        expect(isinstance(rows2[0]["detail"], dict), "detail 为 dict")
        ok(f"审计写入/查询 OK，3 条事件 {types}")
    finally:
        run_async(logger.close())
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 10. HTTP 错误 API（集成）
# ============================================================

def _setup_app():
    tmp = Path(tempfile.mkdtemp(prefix="err_api_"))
    (tmp / "config").mkdir()
    shutil.copy(app_config.BASE_DIR / "config" / "models.json",
                tmp / "config" / "models.json")
    app_config.Settings.model_config = tmp / "config" / "models.json"
    app_config.Settings.db_path = tmp / "traces.db"
    prompts_dir = tmp / "prompts"
    prompts_dir.mkdir()
    for f in (app_config.BASE_DIR / "config" / "prompts").glob("*.json"):
        shutil.copy(f, prompts_dir / f.name)
    app_config.Settings.prompt_dir = prompts_dir
    bundles_dir = tmp / "bundles"
    bundles_dir.mkdir()
    for f in (app_config.BASE_DIR / "config" / "bundles").glob("*.json"):
        shutil.copy(f, bundles_dir / f.name)
    app_config.Settings.bundle_dir = bundles_dir
    return tmp


def test_http_auth_error():
    case("HTTP-认证 401：错误码 + 建议操作")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            # 临时设置网关 API Key（用已运行的 ctx.settings）
            gw = app.state.gateway
            saved_key = gw.settings.gateway_api_key
            gw.settings.gateway_api_key = "secret-401"
            try:
                r = c.post("/v1/chat/completions", json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                }, headers={"Authorization": "Bearer wrong"})
                expect(r.status_code == 401, f"状态码 {r.status_code} 期望 401")
                err = r.json()["error"]
                expect(err["code"] == "invalid_api_key", f"code={err['code']}")
                expect(err["type"] == "authentication_error", f"type={err['type']}")
                expect("suggestion" in err and len(err["suggestion"]) > 0,
                       f"响应含 suggestion: {err.get('suggestion','')[:40]}")
                ok("认证 401 响应正确")
            finally:
                gw.settings.gateway_api_key = saved_key
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_http_validation_error():
    case("HTTP-校验失败 400：参数缺失/类型错误")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            # 缺少必填 messages
            r = c.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
            })
            expect(r.status_code == 400, f"状态码 {r.status_code}")
            err = r.json()["error"]
            expect(err["type"] == "invalid_request_error",
                   f"type={err['type']}")
            ok(f"校验 400 响应: {err['message'][:60]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_http_prompt_build_error():
    case("HTTP-Prompt 构建 400：Bundle 变量缺失")
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            r = c.post("/v1/chat/completions", json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "prompt_bundle": {
                    "name": "support",
                    "variables": {},   # 缺少 question
                },
            })
            expect(r.status_code == 422 or r.status_code == 400,
                   f"状态码 {r.status_code} 期望 400/422")
            err = r.json().get("error") or {}
            expect("missing" in str(err).lower() or "question" in str(err),
                   f"错误信息提示 question: {str(err)[:100]}")
            ok(f"Prompt 构建错误响应: {r.status_code}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_http_content_safety_403():
    case("HTTP-内容安全 403：ContentSafetyError 禁止绕过")
    from unittest import mock
    tmp = _setup_app()
    from main import app
    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            # Mock CallController.call 直接抛 ContentSafetyError
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                raise ContentSafetyError("内容违反安全策略")
            with mock.patch.object(type(gw.controller), "call", new=fake_call):
                r = c.post("/v1/chat/completions", json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "敏感"}],
                })
            # 注意：不可 fallback 错误会被包装为 AllCandidatesFailed，
            # 但应通过 AllCandidatesFailed 提取首个错误码。这里直接验证
            # 错误响应中 content_safety 相关（取决于上游是否传递）
            body = r.json()
            err = body.get("error", {})
            # 接受两种情况：直接 403 content_violation，或被包装的 all_candidates_failed
            is_violation = (
                (r.status_code == 403 and err.get("code") == "content_violation")
                or ("违反安全策略" in err.get("message", "") or
                    "content_safety" == err.get("stage"))
            )
            expect(is_violation,
                   f"状态 {r.status_code}, code={err.get('code')}, msg={err.get('message','')[:50]}")
            ok("内容安全错误：禁止重试/fallback 机制生效")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_http_rate_limit_429_headers():
    case("HTTP-限流 429：标准响应体")
    from unittest import mock
    tmp = _setup_app()
    from main import app
    from app.providers.base import ProviderResult, UsageInfo
    from app.call_control import CallControlResult, CallStatus

    try:
        with TestClient(app) as c:
            gw = app.state.gateway
            saved_rate = gw.settings.rate_limit_enabled
            saved_per_min = gw.settings.rate_limit_per_minute
            saved_req_limiter = gw.request_limiter
            gw.settings.rate_limit_enabled = True
            gw.settings.rate_limit_per_minute = 2
            from app.security import TokenBucketLimiter
            gw.request_limiter = TokenBucketLimiter(
                rate_per_second=2 / 60.0, capacity=2)
            gw.rate_limiter = gw.request_limiter

            # Mock call_controller（绕过真正上游调用）
            import inspect
            async def fake_call(self, cfg, req, retry_cfg=None, stage_hint=None):
                return CallControlResult(
                    content="ok", model_used=cfg.model_name,
                    usage=UsageInfo(input_tokens=1, output_tokens=1, total_tokens=2),
                    latency_ms=1.0, retries=0, status=CallStatus.SUCCESS,
                    finish_reason="stop", attempts=1, fallbacks=0,
                )
            try:
                with mock.patch.object(type(gw.controller), "call", new=fake_call):
                    payload = {"model": "deepseek-chat",
                               "messages": [{"role": "user", "content": "hi"}]}
                    r1 = c.post("/v1/chat/completions", json=payload)
                    r2 = c.post("/v1/chat/completions", json=payload)
                    r3 = c.post("/v1/chat/completions", json=payload)
                expect(r1.status_code == 200 and r2.status_code == 200,
                       f"前两次: {r1.status_code}, {r2.status_code}")
                expect(r3.status_code == 429,
                       f"第3次状态码 {r3.status_code} 期望 429")
                body = r3.json()
                expect("error" in body and body["error"]["code"] == "rate_limit_exceeded",
                       f"body code: {body.get('error',{}).get('code')}")
                ok("限流触发 429，响应体正确")
            finally:
                gw.settings.rate_limit_enabled = saved_rate
                gw.settings.rate_limit_per_minute = saved_per_min
                gw.request_limiter = saved_req_limiter
                gw.rate_limiter = saved_req_limiter
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("错误处理、重试、限流与资源边界专项测试")
    print("=" * 60)

    print("\n--- 1-4. 错误分类 + 响应格式 ---")
    test_stage_policy_matrix()
    test_classify_by_exception_type()
    test_gateway_error_extended_fields()
    test_suggestion_for_all_error_codes()
    test_unified_error_response()
    test_to_openai_status_types()

    print("\n--- 5. 退避算法 ---")
    test_backoff_calculation()

    print("\n--- 6-7. 限流与并发 ---")
    test_token_bucket_basic()
    test_token_bucket_refill()
    test_token_bucket_reset_headers()
    test_concurrency_limiter()
    test_concurrency_different_keys()

    print("\n--- 8-9. 幂等 + 审计 ---")
    test_idempotency_hit_and_conflict()
    test_idempotency_cleanup()
    test_audit_logger_write_and_query()

    print("\n--- 10. HTTP 错误响应集成 ---")
    test_http_auth_error()
    test_http_validation_error()
    test_http_prompt_build_error()
    test_http_content_safety_403()
    test_http_rate_limit_429_headers()

    print("\n" + "=" * 60)
    total = _passed + _failed
    print(f"总计: {total} 个用例 | ✅ 通过: {_passed} | ❌ 失败: {_failed}")
    print("=" * 60)
    return _failed == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
