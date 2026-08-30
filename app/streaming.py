"""统一流式输出规范：内部事件序列管理、单一终态原则与 SSE 封装。

- 内部事件序列：delta / tool_call / usage / done（见 providers.base.StreamEvent）
- 单一终态原则：流的结束仅允许 正常完成 / 错误终止 / 用户取消 三种原因，
  且在整个传输过程中终态只能被标记一次，禁止中间切换终态类型。
"""
import json
from enum import Enum

from pydantic import BaseModel


class StreamTerminalState(str, Enum):
    """流式响应终态：正常完成 / 错误终止 / 用户取消"""
    NORMAL = "normal"
    ERROR = "error"
    CANCELLED = "cancelled"


class TerminalEvent(BaseModel):
    """终态事件：流结束前唯一发出的终态标记，客户端据此可靠识别最终状态"""
    type: str = "stream_terminal"
    state: StreamTerminalState
    reason: str = ""


class StreamSession:
    """管理一次流式调用的内部事件序列与单一终态。

    约束：
    - 终态只能被标记一次；重复标记相同终态幂等，切换终态类型则报错。
    - 进入终态后禁止再追加事件。
    """

    def __init__(self):
        self.events: list = []                       # 内部事件序列
        self.terminal: TerminalEvent | None = None

    def add_event(self, evt) -> None:
        if self.terminal is not None:
            raise RuntimeError(f"流已进入终态({self.terminal.state.value})，禁止追加事件")
        self.events.append(evt)

    def mark_terminal(self, state: StreamTerminalState,
                      reason: str = "") -> TerminalEvent:
        if self.terminal is not None:
            if self.terminal.state != state:
                raise RuntimeError(
                    f"终态冲突: 已标记为 {self.terminal.state.value}，"
                    f"不能切换为 {state.value}")
            return self.terminal
        self.terminal = TerminalEvent(state=state, reason=reason)
        return self.terminal

    @property
    def is_terminal(self) -> bool:
        return self.terminal is not None


def to_sse(obj: dict) -> str:
    """将对象封装为标准 SSE data 帧"""
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def terminal_sse(session: StreamSession) -> str:
    """终态事件的 SSE 帧（在 data: [DONE] 前发出）"""
    if session.terminal is None:
        raise RuntimeError("终态未标记，无法生成终态 SSE")
    return to_sse(session.terminal.model_dump())


SSE_DONE = "data: [DONE]\n\n"
