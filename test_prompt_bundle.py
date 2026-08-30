"""Prompt Bundle 管理系统专项测试

覆盖功能:
  1. 受限模板引擎：变量替换 / 条件分支(if/elif/else) / 嵌套条件 / 列表与字面量
  2. 安全沙箱：拒绝代码执行 / 拒绝函数调用 / 拒绝算术运算 / 非法语法报错
  3. 输入变量校验：类型 / 长度 / 范围 / 枚举 / 正则 / 默认值填充 / 硬拒绝策略
  4. 版本管理：加载 / 自动选择(生产>测试>草稿) / 指定版本 / 废弃版本拒绝
  5. 版本差异对比(diff)：字段级 before/after
  6. 回滚(activate)：指定版本提升为生产，原生产降级为测试
  7. 调用元数据持久化：内容hash / 渲染hash / 时间戳 / 90天保留
  8. 调用记录回放：列表 / 单条查询
  9. HTTP API 集成：8 个 Bundle 管理端点 + 聊天请求使用 prompt_bundle 字段
 10. 集成渲染流程：校验失败不进入上游（直接 422 硬拒绝）
"""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app import config as app_config
from app.errors import TemplateError
from app.prompts.engine import SafeTemplateEngine
from app.prompts.manager import PromptBundleManager
from app.prompts.models import (
    BundleStatus, InputVariableSchema, PromptBundle)
from app.prompts.store import PromptCallStore
from app.prompts.validation import validate_input_variables

# ---------- 工具函数 ----------

def run_async(coro):
    return asyncio.run(coro)


def _tmp_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="pb_test_"))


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


def assert_eq(actual, expected, label=""):
    if actual == expected:
        return True
    fail(f"{label} 期望 {expected!r}，实际 {actual!r}")
    return False


def assert_contains(whole, part, label=""):
    if part in whole:
        return True
    fail(f"{label} 期望包含 {part!r}，实际 {whole!r}")
    return False


def assert_raises(fn, exc_type=TemplateError, match=None):
    try:
        fn()
    except exc_type as e:
        if match and match not in str(e):
            fail(f"异常文本不包含 {match!r}，实际: {e}")
            return False
        return True
    except Exception as e:
        fail(f"期望 {exc_type.__name__}，实际抛出 {type(e).__name__}: {e}")
        return False
    fail(f"期望抛出 {exc_type.__name__}，但未抛出")
    return False


# ============================================================
# 1. 受限模板引擎
# ============================================================

def test_engine_variable_basic():
    case("引擎-变量替换")
    out = SafeTemplateEngine.render("你好，{{name}}！", {"name": "小明"})
    if assert_eq(out, "你好，小明！"):
        ok()


def test_engine_variable_nested_path():
    case("引擎-嵌套变量路径")
    out = SafeTemplateEngine.render("用户: {{user.name}} ({{user.age}}岁)",
                                    {"user": {"name": "A", "age": 30}})
    if assert_eq(out, "用户: A (30岁)"):
        ok()


def test_engine_variable_missing_is_empty():
    case("引擎-缺失变量渲染为空")
    out = SafeTemplateEngine.render("值:[{{missing}}]", {})
    if assert_eq(out, "值:[]"):
        ok()


def test_engine_if_basic():
    case("引擎-if 基础分支")
    tpl = "{% if premium %}VIP 用户{% else %}普通用户{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl, {"premium": True}), "VIP 用户")
    assert_eq(SafeTemplateEngine.render(tpl, {"premium": False}), "普通用户")
    ok()


def test_engine_if_elif_else():
    case("引擎-if/elif/else 三分支")
    tpl = "{% if level == 'high' %}高{% elif level == 'mid' %}中{% else %}低{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl, {"level": "high"}), "高")
    assert_eq(SafeTemplateEngine.render(tpl, {"level": "mid"}), "中")
    assert_eq(SafeTemplateEngine.render(tpl, {"level": "low"}), "低")
    ok()


def test_engine_logical_operators():
    case("引擎-逻辑运算符 and/or/not")
    tpl = "{% if a and b %}both{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl, {"a": True, "b": True}), "both")
    assert_eq(SafeTemplateEngine.render(tpl, {"a": True, "b": False}), "")
    tpl2 = "{% if not disabled %}启用{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl2, {"disabled": False}), "启用")
    assert_eq(SafeTemplateEngine.render(tpl2, {"disabled": True}), "")
    tpl3 = "{% if x or y %}yes{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl3, {"x": False, "y": True}), "yes")
    ok()


def test_engine_comparison_operators():
    case("引擎-比较运算符 == != < <= > >=")
    assert_eq(SafeTemplateEngine.render(
        "{% if n == 5 %}eq{% endif %}", {"n": 5}), "eq")
    assert_eq(SafeTemplateEngine.render(
        "{% if n != 5 %}ne{% endif %}", {"n": 3}), "ne")
    assert_eq(SafeTemplateEngine.render(
        "{% if n < 10 %}lt{% endif %}", {"n": 5}), "lt")
    assert_eq(SafeTemplateEngine.render(
        "{% if n <= 5 %}le{% endif %}", {"n": 5}), "le")
    assert_eq(SafeTemplateEngine.render(
        "{% if n > 3 %}gt{% endif %}", {"n": 5}), "gt")
    assert_eq(SafeTemplateEngine.render(
        "{% if n >= 5 %}ge{% endif %}", {"n": 5}), "ge")
    ok()


def test_engine_in_operator():
    case("引擎-in / not in 运算符")
    assert_eq(SafeTemplateEngine.render(
        "{% if role in ['admin','owner'] %}yes{% endif %}",
        {"role": "admin"}), "yes")
    assert_eq(SafeTemplateEngine.render(
        "{% if role not in ['admin','owner'] %}no{% endif %}",
        {"role": "guest"}), "no")
    ok()


def test_engine_nested_if():
    case("引擎-嵌套条件")
    tpl = "{% if a %}A{% if b %}B{% endif %}{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl, {"a": True, "b": True}), "AB")
    assert_eq(SafeTemplateEngine.render(tpl, {"a": True, "b": False}), "A")
    assert_eq(SafeTemplateEngine.render(tpl, {"a": False, "b": True}), "")
    ok()


def test_engine_string_literals():
    case("引擎-字符串字面量比较")
    tpl = "{% if name == 'Alice' %}Hi Alice{% endif %}"
    assert_eq(SafeTemplateEngine.render(tpl, {"name": "Alice"}), "Hi Alice")
    assert_eq(SafeTemplateEngine.render(tpl, {"name": "Bob"}), "")
    ok()


def test_engine_boolean_none_literals():
    case("引擎-布尔与 None 字面量")
    assert_eq(SafeTemplateEngine.render(
        "{% if flag == true %}T{% endif %}", {"flag": True}), "T")
    assert_eq(SafeTemplateEngine.render(
        "{% if flag == false %}F{% endif %}", {"flag": False}), "F")
    assert_eq(SafeTemplateEngine.render(
        "{% if val == none %}N{% endif %}", {"val": None}), "N")
    ok()


def test_engine_parentheses():
    case("引擎-括号分组")
    tpl = "{% if (a or b) and c %}yes{% endif %}"
    assert_eq(SafeTemplateEngine.render(
        tpl, {"a": True, "b": False, "c": True}), "yes")
    assert_eq(SafeTemplateEngine.render(
        tpl, {"a": True, "b": False, "c": False}), "")
    ok()


# ============================================================
# 2. 安全沙箱：拒绝代码执行
# ============================================================

def test_engine_reject_code_execution():
    case("安全-拒绝 eval 风格表达式")
    # 变量路径不允许括号/函数调用
    assert_raises(
        lambda: SafeTemplateEngine.render("{{ __import__('os') }}", {}),
        match="非法变量表达式")
    ok()


def test_engine_reject_function_call_in_condition():
    case("安全-拒绝条件中函数调用语法")
    # 条件表达式中不支持函数调用语法：
    # open('file') 会被解析成 "path 'open' 后跟 ( 操作数" 形成多余内容
    assert_raises(
        lambda: SafeTemplateEngine.render(
            "{% if open('file') %}x{% endif %}", {}),
        match="多余内容")
    ok()


def test_engine_reject_arithmetic():
    case("安全-拒绝算术运算 + - * /")
    # 引擎不支持 + - * / 运算符
    assert_raises(
        lambda: SafeTemplateEngine.render("{% if a + 1 > 2 %}x{% endif %}",
                                          {"a": 1}),
        match="非法字符")
    ok()


def test_engine_reject_unknown_tag():
    case("安全-拒绝未知模板标签")
    assert_raises(
        lambda: SafeTemplateEngine.render("{% for x in y %}{% endfor %}", {}),
        match="不支持的标签")
    ok()


def test_engine_reject_unclosed_var():
    case("安全-未闭合 {{ 报错")
    assert_raises(
        lambda: SafeTemplateEngine.render("hello {{ name", {}),
        match="缺少闭合")
    ok()


def test_engine_reject_unclosed_if():
    case("安全-if 缺少 endif 报错")
    assert_raises(
        lambda: SafeTemplateEngine.render("{% if x %}hello", {}),
        match="缺少 endif")
    ok()


def test_engine_elif_without_if():
    case("安全-elif 无对应 if 报错")
    assert_raises(
        lambda: SafeTemplateEngine.render("{% elif x %}y{% endif %}", {}),
        match="elif 无对应 if")
    ok()


# ============================================================
# 3. 输入变量校验
# ============================================================

def _schema(fields):
    return [InputVariableSchema(**f) for f in fields]


def test_validation_required_missing():
    case("校验-缺失必填变量硬拒绝")
    schema = _schema([{"name": "name", "type": "string", "required": True}])
    assert_raises(lambda: validate_input_variables(schema, {}),
                  match="缺失必填变量")
    ok()


def test_validation_type_mismatch():
    case("校验-类型不匹配硬拒绝")
    schema = _schema([{"name": "age", "type": "integer", "required": True}])
    assert_raises(lambda: validate_input_variables(schema, {"age": "abc"}),
                  match="类型应为 integer")
    ok()


def test_validation_length_limits():
    case("校验-字符串长度限制")
    schema = _schema([{"name": "name", "type": "string", "required": True,
                       "min_length": 2, "max_length": 10}])
    assert_raises(lambda: validate_input_variables(schema, {"name": "a"}),
                  match="小于最小限制")
    assert_raises(lambda: validate_input_variables(schema, {"name": "a" * 20}),
                  match="超过最大限制")
    ok()


def test_validation_number_range():
    case("校验-数字范围限制")
    schema = _schema([{"name": "score", "type": "number", "required": True,
                       "min_value": 0, "max_value": 100}])
    assert_raises(lambda: validate_input_variables(schema, {"score": -1}),
                  match="小于最小值")
    assert_raises(lambda: validate_input_variables(schema, {"score": 101}),
                  match="大于最大值")
    ok()


def test_validation_enum():
    case("校验-枚举约束")
    schema = _schema([{"name": "color", "type": "string", "required": True,
                       "enum": ["red", "green", "blue"]}])
    assert_raises(lambda: validate_input_variables(schema, {"color": "yellow"}),
                  match="取值不在允许范围")
    ok()


def test_validation_pattern():
    case("校验-正则格式约束")
    schema = _schema([{"name": "email", "type": "string", "required": True,
                       "pattern": r".+@.+\..+"}])
    assert_raises(lambda: validate_input_variables(schema, {"email": "not-email"}),
                  match="不匹配格式约束")
    out = validate_input_variables(schema, {"email": "a@b.c"})
    assert_eq(out["email"], "a@b.c")
    ok()


def test_validation_default_fill():
    case("校验-默认值填充")
    schema = _schema([{"name": "tone", "type": "string", "required": False,
                       "default": "neutral",
                       "enum": ["formal", "friendly", "neutral"]}])
    out = validate_input_variables(schema, {})
    assert_eq(out["tone"], "neutral")
    out2 = validate_input_variables(schema, {"tone": "formal"})
    assert_eq(out2["tone"], "formal")
    ok()


def test_validation_boolean_type():
    case("校验-boolean 类型（排除 bool 被当作 int）")
    schema = _schema([{"name": "flag", "type": "boolean", "required": True}])
    assert_raises(lambda: validate_input_variables(schema, {"flag": 1}),
                  match="类型应为 boolean")
    out = validate_input_variables(schema, {"flag": True})
    assert_eq(out["flag"], True)
    ok()


def test_validation_array_length():
    case("校验-array 元素数限制")
    schema = _schema([{"name": "tags", "type": "array", "required": True,
                       "min_length": 1, "max_length": 5}])
    assert_raises(lambda: validate_input_variables(schema, {"tags": []}),
                  match="小于最小限制")
    assert_raises(lambda: validate_input_variables(
        schema, {"tags": [1, 2, 3, 4, 5, 6]}),
        match="超过最大限制")
    ok()


def test_validation_error_detail():
    case("校验-错误信息包含具体变量名")
    schema = _schema([
        {"name": "name", "type": "string", "required": True, "min_length": 2},
        {"name": "age", "type": "integer", "required": True, "max_value": 120},
    ])
    try:
        validate_input_variables(schema, {"name": "x", "age": 200})
        fail("应抛出异常")
    except TemplateError as e:
        if "name" in str(e) and "age" in str(e):
            ok("错误信息同时包含两个变量名")
        else:
            fail(f"错误信息不全: {e}")


# ============================================================
# 4. 版本管理
# ============================================================

def _make_bundle(name, version, status=BundleStatus.DRAFT,
                 template="hello {{x}}"):
    return PromptBundle(
        name=name, version=version, status=status, template=template,
        input_schema=[InputVariableSchema(name="x", type="string")],
    )


def test_manager_load_and_names():
    case("版本管理-加载与枚举")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    mgr.save(_make_bundle("greet", "1.0.0"))
    mgr.save(_make_bundle("greet", "1.1.0"))
    mgr.save(_make_bundle("farewell", "1.0.0"))
    mgr.load()
    assert_eq(set(mgr.names()), {"greet", "farewell"})
    vers = mgr.versions("greet")
    assert_eq(len(vers), 2)
    ok()


def test_manager_auto_select_production():
    case("版本管理-自动选择优先级 production > test > draft")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    mgr.save(_make_bundle("t", "1.0.0", BundleStatus.DRAFT))
    mgr.save(_make_bundle("t", "2.0.0", BundleStatus.TEST))
    mgr.save(_make_bundle("t", "3.0.0", BundleStatus.PRODUCTION))
    b = mgr.get("t")
    assert_eq(b.version, "3.0.0")
    ok()


def test_manager_specific_version():
    case("版本管理-指定版本获取")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    mgr.save(_make_bundle("t", "1.0.0", BundleStatus.PRODUCTION))
    mgr.save(_make_bundle("t", "2.0.0", BundleStatus.DRAFT))
    b = mgr.get("t", "1.0.0")
    assert_eq(b.version, "1.0.0")
    ok()


def test_manager_deprecated_version_rejected():
    case("版本管理-废弃版本禁止使用")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    mgr.save(_make_bundle("t", "1.0.0", BundleStatus.DEPRECATED))
    mgr.save(_make_bundle("t", "2.0.0", BundleStatus.PRODUCTION))
    assert_raises(lambda: mgr.get("t", "1.0.0"), match="已废弃")
    ok()


def test_manager_version_not_found():
    case("版本管理-不存在的版本 404")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    mgr.save(_make_bundle("t", "1.0.0"))
    assert_raises(lambda: mgr.get("t", "9.9.9"), match="不存在版本")
    ok()


def test_manager_bundle_not_found():
    case("版本管理-不存在的 Bundle 404")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    assert_raises(lambda: mgr.get("nope"), match="不存在")
    ok()


# ============================================================
# 5. 差异对比
# ============================================================

def test_diff_field_level():
    case("版本差异-字段级 before/after")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    b1 = _make_bundle("d", "1.0.0", BundleStatus.TEST, "old {{x}}")
    b1.description = "旧版"
    b2 = _make_bundle("d", "2.0.0", BundleStatus.PRODUCTION, "new {{x}}")
    b2.description = "新版"
    mgr.save(b1)
    mgr.save(b2)
    diffs = mgr.diff("d", "1.0.0", "2.0.0")
    fields = {d["field"] for d in diffs}
    assert "version" in fields
    assert "template" in fields
    assert "description" in fields
    assert "status" in fields
    ok(f"差异字段数: {len(diffs)}")


# ============================================================
# 6. 回滚 / 激活
# ============================================================

def test_activate_version():
    case("回滚-指定版本提升为生产，原生产降级为测试")
    tmp = _tmp_dir()
    mgr = PromptBundleManager(tmp)
    mgr.save(_make_bundle("r", "1.0.0", BundleStatus.PRODUCTION))
    mgr.save(_make_bundle("r", "2.0.0", BundleStatus.TEST))
    # 回滚到 1.0.0 — 但 1.0.0 已经是 production，所以应该没变化
    # 改为：激活 2.0.0 为 production
    mgr.activate("r", "2.0.0")
    latest = mgr.get("r")
    assert_eq(latest.version, "2.0.0")
    # 原生产 1.0.0 应降级为 test
    v1 = mgr.get("r", "1.0.0")
    # 注意 get 不允许 deprecated，但 test 可以
    mgr2 = PromptBundleManager(tmp).load()
    v1_reloaded = mgr2.get("r", "1.0.0")
    assert_eq(v1_reloaded.status.value, "test")
    ok()


# ============================================================
# 7. 调用元数据持久化
# ============================================================

def test_store_save_and_list():
    case("调用存储-保存与列表查询")
    tmp = _tmp_dir()
    store = PromptCallStore(tmp / "calls.db")

    async def _t():
        await store.init()
        cid = await store.save("support", "1.1.0",
                               "abc123", "def456",
                               {"question": "hi"})
        assert cid > 0
        rows = await store.list()
        assert len(rows) == 1
        assert rows[0]["name"] == "support"
        assert rows[0]["content_hash"] == "abc123"
        assert rows[0]["rendered_hash"] == "def456"
        assert rows[0]["params"]["question"] == "hi"
        await store.close()

    run_async(_t())
    ok()


def test_store_get_single():
    case("调用存储-单条回放")
    tmp = _tmp_dir()
    store = PromptCallStore(tmp / "calls.db")

    async def _t():
        await store.init()
        cid = await store.save("x", "1.0", "h1", "h2", {"k": "v"})
        rec = await store.get(cid)
        assert rec is not None
        assert rec["id"] == cid
        assert rec["params"]["k"] == "v"
        await store.close()

    run_async(_t())
    ok()


def test_store_filter_by_name():
    case("调用存储-按名称筛选")
    tmp = _tmp_dir()
    store = PromptCallStore(tmp / "calls.db")

    async def _t():
        await store.init()
        await store.save("a", "1", "h", "h", {})
        await store.save("b", "1", "h", "h", {})
        await store.save("a", "2", "h", "h", {})
        rows_a = await store.list(name="a")
        rows_b = await store.list(name="b")
        assert len(rows_a) == 2
        assert len(rows_b) == 1
        await store.close()

    run_async(_t())
    ok()


def test_store_retention():
    case("调用存储-超过保留期自动清理")
    tmp = _tmp_dir()
    store = PromptCallStore(tmp / "calls.db", retention_days=90)

    async def _t():
        await store.init()
        # 插入一条超期记录（通过 SQL 直接插入老日期）
        await store._conn.execute(
            "INSERT INTO prompt_calls (name, version, content_hash, "
            "rendered_hash, ts, params) VALUES (?,?,?,?,?,?)",
            ("old", "1.0", "h", "h", "2020-01-01 00:00:00", "{}"))
        await store._conn.commit()
        # 再插入一条新记录触发 purge
        await store.save("new", "1.0", "h", "h", {})
        rows = await store.list()
        names = [r["name"] for r in rows]
        assert "new" in names
        assert "old" not in names
        await store.close()

    run_async(_t())
    ok("超期记录被自动清理")


# ============================================================
# 8. 完整渲染流程（校验 + 渲染 + 持久化）
# ============================================================

def test_full_render_flow():
    case("完整流程-校验->渲染->持久化元数据")
    tmp = _tmp_dir()
    store = PromptCallStore(tmp / "calls.db")
    run_async(store.init())
    mgr = PromptBundleManager(tmp / "bundles", store=store)
    b = PromptBundle(
        name="demo", version="1.0.0", status=BundleStatus.PRODUCTION,
        template="Q: {{question}}\nTone: {{tone}}",
        input_schema=[
            InputVariableSchema(name="question", type="string",
                                required=True, min_length=2),
            InputVariableSchema(name="tone", type="string", required=False,
                                default="neutral",
                                enum=["formal", "friendly", "neutral"]),
        ],
    )
    mgr.save(b)

    bundle, rendered, meta = mgr.render("demo", None,
                                        {"question": "你好吗"})
    assert_eq(bundle.version, "1.0.0")
    assert "Q: 你好吗" in rendered
    assert "Tone: neutral" in rendered  # 默认值填充
    assert meta["name"] == "demo"
    assert meta["version"] == "1.0.0"
    assert len(meta["content_hash"]) == 16

    # 持久化
    run_async(mgr.persist_call(meta, rendered))

    # 查询调用记录
    calls = run_async(mgr.calls(name="demo"))
    assert_eq(len(calls), 1)
    assert calls[0]["rendered_hash"] is not None

    run_async(store.close())
    ok()


def test_render_validation_hard_reject():
    case("完整流程-校验失败硬拒绝，不渲染不持久化")
    tmp = _tmp_dir()
    store = PromptCallStore(tmp / "calls.db")
    run_async(store.init())
    mgr = PromptBundleManager(tmp / "bundles", store=store)
    b = PromptBundle(
        name="hr", version="1.0.0", status=BundleStatus.PRODUCTION,
        template="{{x}}",
        input_schema=[InputVariableSchema(name="x", type="string",
                                          required=True, min_length=5)],
    )
    mgr.save(b)
    try:
        mgr.render("hr", None, {"x": "ab"})
        fail("应抛出校验异常")
    except TemplateError as e:
        assert "x" in str(e) and "最小限制" in str(e)
    # 确保没有调用记录（未进入持久化）
    calls = run_async(mgr.calls())
    assert_eq(len(calls), 0)
    run_async(store.close())
    ok("校验失败未产生调用记录")


# ============================================================
# 9. HTTP API 集成测试
# ============================================================

def _setup_app(tmp: Path):
    """复制 bundles 到临时目录，配置 app 使用临时目录"""
    bundles_dir = tmp / "bundles"
    bundles_dir.mkdir()
    src = app_config.BASE_DIR / "config" / "bundles"
    if src.exists():
        for f in src.glob("*.json"):
            shutil.copy(f, bundles_dir / f.name)
    app_config.Settings.bundle_dir = bundles_dir
    app_config.Settings.db_path = tmp / "traces.db"


def test_api_list_bundles():
    case("API-列出全部 Bundle 版本 GET /v1/prompts/bundles")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    # 重新加载 app 状态需要用 TestClient 触发 lifespan
    with TestClient(app) as client:
        # 用 httpx 直接调用
        resp = client.get("/v1/prompts/bundles")
        assert_eq(resp.status_code, 200)
        data = resp.json()
        assert isinstance(data, list)
        # 至少有 support 这个 bundle
        names = {item["name"] for item in data}
        assert "support" in names
    ok()


def test_api_get_bundle_latest():
    case("API-最新版本详情 GET /v1/prompts/bundles/{name}")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        resp = client.get("/v1/prompts/bundles/support")
        assert_eq(resp.status_code, 200)
        data = resp.json()
        assert_eq(data["name"], "support")
        assert "template" in data
        assert "input_schema" in data
    ok()


def test_api_get_bundle_version():
    case("API-指定版本详情 GET /v1/prompts/bundles/{name}/{version}")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        resp = client.get("/v1/prompts/bundles/support/1.1.0")
        assert_eq(resp.status_code, 200)
        assert_eq(resp.json()["version"], "1.1.0")
    ok()


def test_api_bundle_not_found():
    case("API-不存在的 Bundle 返回 404")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        resp = client.get("/v1/prompts/bundles/nonexistent")
        assert_eq(resp.status_code, 404)
    ok()


def test_api_diff():
    case("API-版本差异对比 GET /v1/prompts/bundles/{name}/diff")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        resp = client.get(
            "/v1/prompts/bundles/support/diff?v1=1.0.0&v2=1.1.0")
        assert_eq(resp.status_code, 200)
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) > 0
        # 至少包含 template / status 等差异字段
        fields = {d["field"] for d in data}
        assert "version" in fields
    ok()


def test_api_activate():
    case("API-激活/回滚 POST /v1/prompts/bundles/{name}/{version}/activate")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        # support 1.0.0 是 draft，1.1.0 是 production
        # 激活 1.0.0 为 production
        resp = client.post("/v1/prompts/bundles/support/1.0.0/activate")
        assert_eq(resp.status_code, 200)
        data = resp.json()
        assert_eq(data["status"], "production")
        # 再获取最新版本，应该是 1.0.0 或新的生产版
        resp2 = client.get("/v1/prompts/bundles/support")
        assert_eq(resp2.json()["version"], "1.0.0")
        # 原生产 1.1.0 应降级为 test
        resp3 = client.get("/v1/prompts/bundles/support/1.1.0")
        assert_eq(resp3.json()["status"], "test")
    ok()


def test_api_create_bundle():
    case("API-新增 Bundle POST /v1/prompts/bundles")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        new_bundle = {
            "name": "test-api",
            "version": "0.1.0",
            "description": "API 创建测试",
            "status": "draft",
            "template": "你好 {{name}}",
            "input_schema": [
                {"name": "name", "type": "string", "required": True}
            ],
            "few_shot": [],
            "output_json_schema": None,
            "tool_version": None,
            "default_model": None,
            "generation_params": {},
            "context_budget": {
                "total_tokens": 4096,
                "history_ratio": 0.4,
                "tool_result_ratio": 0.2,
                "output_ratio": 0.2,
                "reserved_ratio": 0.2,
            },
            "eval_set": [],
            "eval_thresholds": {},
            "changes": [],
        }
        resp = client.post("/v1/prompts/bundles", json=new_bundle)
        assert_eq(resp.status_code, 200)
        assert resp.json().get("ok") is True
        assert_eq(resp.json()["name"], "test-api")
        assert_eq(resp.json()["version"], "0.1.0")
        # 验证已创建
        resp2 = client.get("/v1/prompts/bundles/test-api/0.1.0")
        assert_eq(resp2.status_code, 200)
        assert_eq(resp2.json()["name"], "test-api")
    ok()


def test_api_calls_endpoint():
    case("API-调用记录列表 GET /v1/prompts/calls")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        resp = client.get("/v1/prompts/calls")
        assert_eq(resp.status_code, 200)
        assert isinstance(resp.json(), list)
    ok()


def test_api_chat_with_prompt_bundle_validation_failure():
    case("API-聊天使用 prompt_bundle 校验失败硬拒绝（422）")
    from main import app
    tmp = _tmp_dir()
    _setup_app(tmp)
    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json={
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "prompt_bundle": {
                "name": "support",
                "variables": {}  # 缺少必填变量 question
            }
        })
        assert_eq(resp.status_code, 422)
        err = resp.json()
        assert "question" in json.dumps(err, ensure_ascii=False) or \
            "必填" in json.dumps(err, ensure_ascii=False)
    ok("校验失败直接返回 422，不调用上游")


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("Prompt Bundle 管理系统专项测试")
    print("=" * 60)

    # 1. 受限模板引擎
    print("\n--- 1. 受限模板引擎 ---")
    test_engine_variable_basic()
    test_engine_variable_nested_path()
    test_engine_variable_missing_is_empty()
    test_engine_if_basic()
    test_engine_if_elif_else()
    test_engine_logical_operators()
    test_engine_comparison_operators()
    test_engine_in_operator()
    test_engine_nested_if()
    test_engine_string_literals()
    test_engine_boolean_none_literals()
    test_engine_parentheses()

    # 2. 安全沙箱
    print("\n--- 2. 安全沙箱 ---")
    test_engine_reject_code_execution()
    test_engine_reject_function_call_in_condition()
    test_engine_reject_arithmetic()
    test_engine_reject_unknown_tag()
    test_engine_reject_unclosed_var()
    test_engine_reject_unclosed_if()
    test_engine_elif_without_if()

    # 3. 输入变量校验
    print("\n--- 3. 输入变量校验 ---")
    test_validation_required_missing()
    test_validation_type_mismatch()
    test_validation_length_limits()
    test_validation_number_range()
    test_validation_enum()
    test_validation_pattern()
    test_validation_default_fill()
    test_validation_boolean_type()
    test_validation_array_length()
    test_validation_error_detail()

    # 4. 版本管理
    print("\n--- 4. 版本管理 ---")
    test_manager_load_and_names()
    test_manager_auto_select_production()
    test_manager_specific_version()
    test_manager_deprecated_version_rejected()
    test_manager_version_not_found()
    test_manager_bundle_not_found()

    # 5. 差异对比
    print("\n--- 5. 差异对比 ---")
    test_diff_field_level()

    # 6. 回滚/激活
    print("\n--- 6. 回滚/激活 ---")
    test_activate_version()

    # 7. 调用元数据
    print("\n--- 7. 调用元数据持久化 ---")
    test_store_save_and_list()
    test_store_get_single()
    test_store_filter_by_name()
    test_store_retention()

    # 8. 完整渲染流程
    print("\n--- 8. 完整渲染流程 ---")
    test_full_render_flow()
    test_render_validation_hard_reject()

    # 9. HTTP API
    print("\n--- 9. HTTP API 集成 ---")
    test_api_list_bundles()
    test_api_get_bundle_latest()
    test_api_get_bundle_version()
    test_api_bundle_not_found()
    test_api_diff()
    test_api_activate()
    test_api_create_bundle()
    test_api_calls_endpoint()
    test_api_chat_with_prompt_bundle_validation_failure()

    print("\n" + "=" * 60)
    total = _passed + _failed
    print(f"总计: {total} 个用例 | ✅ 通过: {_passed} | ❌ 失败: {_failed}")
    print("=" * 60)
    return _failed == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
