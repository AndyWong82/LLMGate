"""统一 普通输出 / Streaming / Structured Output 规范测试

覆盖:
  - 统一流式事件模型: delta / tool_call / usage / done 类型推断
  - 内部事件序列管理 + 单一终态原则（禁止切换终态 / 终态后禁止追加）
  - SSE 封装: tool_call 增量、终态标记 + [DONE]
  - 普通调用执行器 NormalExecutor（作为 fallback/重试基准）
  - Structured Output 双层验证:
      第一层 请求阶段 Schema 完整性（缺失/非法 -> 拒绝）
      第二层 应用层 Pydantic 独立严格校验（供应商 Schema 通过但 Pydantic 拦截）
  - 流式 JSON 增量解析（不完整片段不校验，流结束才最终校验）
  - JSON 有限修复（max_repair_attempts 阈值 + 明确错误）
"""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, field_validator

from app import config as app_config
from app.call_control import CallControlResult
from app.enums import CallStatus
from app.errors import StructuredOutputError
from app.executors import NormalExecutor
from app.model_config import ModelConfig
from app.providers.base import (ProviderRequest, StreamEvent, StreamEventType,
                                ToolCallEvent)
from app.providers.registry import ProviderRegistry
from app.schemas import UsageInfo
from app.streaming import StreamSession, StreamTerminalState
from app.structured_output import (JsonRepair, PydanticModelResolver,
                                   StreamingJsonParser, StructuredOutputHandler)
from main import app


# ---------- 应用层 Pydantic 模型（第二层独立校验用） ----------

class AnswerModel(BaseModel):
    """简单整数答案模型"""
    answer: int


class LuckyAnswerModel(BaseModel):
    """带自定义校验器的模型：JSON Schema 无法表达，仅 Pydantic 能拦截"""
    answer: int

    @field_validator("answer")
    @classmethod
    def no_unlucky(cls, v):
        if v == 13:
            raise ValueError("13 不吉利，被应用层拒绝")
        return v


# ---------- 准备 ----------
_tmp = Path(tempfile.mkdtemp(prefix="unified_test_"))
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


# ---------- 测试用例 ----------

def test_stream_event_types(client=None):
    assert StreamEvent(delta="hi").type == StreamEventType.DELTA
    assert StreamEvent(usage=UsageInfo()).type == StreamEventType.USAGE
    assert StreamEvent(tool_calls=[ToolCallEvent()]).type == StreamEventType.TOOL_CALL
    assert StreamEvent(type=StreamEventType.DONE).type == StreamEventType.DONE
    print("  => 统一流式事件类型推断正确")


def test_stream_session_single_terminal(client=None):
    s = StreamSession()
    s.add_event(StreamEvent(delta="a"))
    t = s.mark_terminal(StreamTerminalState.NORMAL)
    assert t.state == StreamTerminalState.NORMAL
    # 重复标记相同终态 -> 幂等
    assert s.mark_terminal(StreamTerminalState.NORMAL).state == StreamTerminalState.NORMAL
    # 切换终态类型 -> 拒绝（单一终态原则）
    try:
        s.mark_terminal(StreamTerminalState.ERROR)
        raise AssertionError("应拒绝切换终态")
    except RuntimeError as e:
        assert "终态冲突" in str(e)
    # 终态后禁止追加事件
    try:
        s.add_event(StreamEvent(delta="b"))
        raise AssertionError("终态后应禁止追加事件")
    except RuntimeError as e:
        assert "禁止追加" in str(e)
    print("  => 单一终态管理正确")


class _ToolCallProvider:
    """流式返回 tool_call 事件的 Provider"""

    async def stream(self, req):
        yield StreamEvent(tool_calls=[
            ToolCallEvent(index=0, id="call_1", function={
                "name": "get_weather", "arguments": "{\"city\": \"北京\"}"})])
        yield StreamEvent(usage=UsageInfo(input_tokens=2, output_tokens=1, total_tokens=3))


def test_tool_call_sse(client):
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "hi"}],
               "stream": True}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _ToolCallProvider()):
        resp = http(client, "post", "/v1/chat/completions", payload)
    text = resp.text
    assert "tool_calls" in text and "get_weather" in text
    assert '"state": "normal"' in text
    assert text.count("stream_terminal") == 1
    assert "data: [DONE]" in text
    print(f"  输出: {text}")


class _NormalProvider:
    """流式返回文本的 Provider"""

    async def stream(self, req):
        for ch in ["正常", "完成"]:
            yield StreamEvent(delta=ch)
        yield StreamEvent(usage=UsageInfo(input_tokens=3, output_tokens=2, total_tokens=5))


class _FailProvider:
    """流式在首 Token 前失败的 Provider"""

    async def stream(self, req):
        raise StructuredOutputError("上游流式中断", status_code=500)


def test_stream_terminal_normal(client):
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _NormalProvider()):
        resp = http(client, "post", "/v1/chat/completions",
                    {"model": "deepseek-chat",
                     "messages": [{"role": "user", "content": "hi"}],
                     "stream": True})
    text = resp.text
    assert '"state": "normal"' in text
    assert '"state": "error"' not in text
    assert text.count("stream_terminal") == 1
    assert "data: [DONE]" in text


def test_stream_terminal_error(client):
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _FailProvider()):
        resp = http(client, "post", "/v1/chat/completions",
                    {"model": "deepseek-chat",
                     "messages": [{"role": "user", "content": "hi"}],
                     "stream": True})
    text = resp.text
    assert '"state": "error"' in text
    assert '"state": "normal"' not in text
    assert '"error"' in text
    assert "data: [DONE]" in text


class _JsonProvider:
    """同步返回 JSON 文本的 Provider"""

    def __init__(self, content):
        self.content = content

    async def chat(self, req):
        return CallControlResult(content=self.content, model_used=req.model_name,
                                 usage=UsageInfo(input_tokens=2, output_tokens=2),
                                 status=CallStatus.SUCCESS)

    async def stream(self, req):
        for ch in self.content:   # 逐字符增量（非重叠片段）
            yield StreamEvent(delta=ch)


def test_structured_layer1_schema_required(client):
    # 第一层：json_schema 模式未携带完整 Schema -> 拒绝
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "hi"}],
               "structured_output": {"format": "json_schema"}}
    resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 422
    assert body["error"]["code"] == "schema_required"
    assert body["error"]["type"] == "invalid_request_error"


def test_structured_layer2_pydantic_pass(client):
    # 第二层：pydantic_model 推导 Schema + 独立校验，输出匹配 -> 200
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "1+1=?"}],
               "structured_output": {"format": "json_schema",
                                     "pydantic_model": "answer_model"}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _JsonProvider('{"answer": 2}')):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["structured_output"] == {"answer": 2}


def test_structured_layer2_pydantic_independent(client):
    # 供应商 Schema 通过（无自定义校验约束）但 Pydantic 应用层校验拦截 13
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "hi"}],
               "structured_output": {"format": "json_schema",
                                     "pydantic_model": "lucky_model"}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _JsonProvider('{"answer": 13}')):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 502
    assert body["error"]["code"] == "structured_output_error"
    assert "Pydantic" in body["error"]["message"]


def test_structured_repair_bounded(client=None):
    # 有限修复：markdown 围栏包裹的 JSON 可修复
    r = JsonRepair(max_attempts=3).parse("```json\n{\"a\": 1}\n```")
    assert r == {"a": 1}
    # 不可修复内容：达到阈值后返回明确错误（含原因与建议）
    try:
        JsonRepair(max_attempts=2).parse("这不是 JSON 内容，完全无法修复")
        raise AssertionError("应抛出修复失败错误")
    except StructuredOutputError as e:
        assert e.code == "json_repair_failed"
        assert "修复" in e.message and "请检查" in e.message
    print("  => JSON 有限修复与明确错误正确")


def test_structured_repair_via_http(client):
    # 同步调用：模型输出带 markdown 围栏 -> 修复后解析成功
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "hi"}],
               "structured_output": {"format": "json_schema",
                                     "json_schema": {"type": "object",
                                                     "properties": {"a": {"type": "integer"}},
                                                     "required": ["a"]}}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _JsonProvider('```json\n{"a": 1}\n```')):
        resp = http(client, "post", "/v1/chat/completions", payload)
    body = resp.json()
    assert resp.status_code == 200
    assert body["structured_output"] == {"a": 1}


def test_streaming_incremental_parse(client=None):
    p = StreamingJsonParser()
    p.feed('{"a":')          # 不完整片段
    assert p.complete is False
    assert p.preview is None
    p.feed(" 1}")            # 完整 JSON
    assert p.complete is True
    assert p.preview == {"a": 1}
    # 不完整片段不校验：以上过程不抛异常、不校验 schema
    print("  => 流式增量解析（不完整片段不校验）正确")


def test_structured_stream_end_validation(client):
    # 流式结构化：增量传输，仅流结束后做最终完整校验
    content = '{"answer": 2}'
    payload = {"model": "deepseek-chat",
               "messages": [{"role": "user", "content": "hi"}],
               "stream": True,
               "structured_output": {"format": "json_schema",
                                     "pydantic_model": "answer_model"}}
    with mock.patch.object(ProviderRegistry, "create",
                           new=lambda self, cfg: _JsonProvider(content)):
        resp = http(client, "post", "/v1/chat/completions", payload)
    text = resp.text
    assert "structured_output" in text and '"answer": 2' in text
    assert '"state": "normal"' in text
    assert "data: [DONE]" in text


class _FakeController:
    """模拟带 fallback 的 CallController（作为基准执行器的依赖）"""
    def __init__(self):
        self.calls = 0

    async def call(self, cfg, req, retry_cfg=None):
        self.calls += 1
        return CallControlResult(content='{"answer": 2}', model_used=req.model_name,
                                 usage=UsageInfo(input_tokens=1, output_tokens=1),
                                 latency_ms=3.0, status=CallStatus.SUCCESS)


def test_normal_executor_baseline(client=None):
    resolver = PydanticModelResolver()
    resolver.register("answer_model", AnswerModel)
    handler = StructuredOutputHandler(resolver)
    controller = _FakeController()
    executor = NormalExecutor(controller, handler)
    cfg = ModelConfig(name="m", provider="openai_compatible",
                      model_name="m", base_url="http://x")

    async def run():
        return await executor.execute(
            cfg, ProviderRequest(model_name="m", messages=[]),
            schema=AnswerModel.model_json_schema(), model_ref="answer_model")

    ex = run_async(run())
    assert ex.result.content == '{"answer": 2}'
    assert ex.structured == {"answer": 2}
    assert ex.validated == {"answer": 2}
    assert controller.calls == 1
    print("  => 普通调用执行器（基准链路）输出统一")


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
        ("统一流式事件类型", test_stream_event_types),
        ("单一终态管理", test_stream_session_single_terminal),
        ("tool_call 事件 SSE 封装", test_tool_call_sse),
        ("流式终态: 正常完成", test_stream_terminal_normal),
        ("流式终态: 错误终止", test_stream_terminal_error),
        ("结构化第一层: Schema 必须完整", test_structured_layer1_schema_required),
        ("结构化第二层: Pydantic 校验通过", test_structured_layer2_pydantic_pass),
        ("结构化第二层: Pydantic 独立拦截", test_structured_layer2_pydantic_independent),
        ("JSON 有限修复（阈值+明确错误）", test_structured_repair_bounded),
        ("JSON 修复经 HTTP 生效", test_structured_repair_via_http),
        ("流式增量解析", test_streaming_incremental_parse),
        ("流式结构化: 流结束才最终校验", test_structured_stream_end_validation),
        ("普通调用执行器基准链路", test_normal_executor_baseline),
    ]
    with TestClient(app) as client:
        _set_settings(rate_limit_enabled=False)
        res = app.state.gateway.structured.resolver
        res.register("answer_model", AnswerModel)
        res.register("lucky_model", LuckyAnswerModel)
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
