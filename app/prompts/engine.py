"""受限模板渲染引擎：仅支持 {{variable}} 变量替换与 {% if condition %} 条件分支。

安全约束（严格）：
- 禁止任何代码执行：不使用 eval / exec，不调用任意 Python 表达式
- 条件表达式由受限文法解释器手工求值，仅允许：
    变量路径查找、字符串/数字/布尔/None/列表字面量、
    or / and / not、== != < <= > >=、in / not in
- 拒绝函数调用、算术运算、属性访问等任何超出白名单的语法
- 不完整/非法标签直接抛错，不静默降级
"""
import json
import re
from dataclasses import dataclass, field

from ..errors import TemplateError

_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


# ---- 词法 Token ----

@dataclass
class TextToken:
    text: str


@dataclass
class VarToken:
    path: str


@dataclass
class IfStartToken:
    expr: str


@dataclass
class ElifToken:
    expr: str


@dataclass
class ElseToken:
    pass


@dataclass
class EndIfToken:
    pass


# ---- 语法树节点 ----

@dataclass
class TextNode:
    text: str


@dataclass
class VarNode:
    path: str


@dataclass
class IfNode:
    branches: list = field(default_factory=list)   # [(条件或None, [子节点])]


def _stringify(value) -> str:
    if value is None:
        return ""
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _resolve_path(ctx: dict, path: str):
    """仅允许字典键路径查找；缺失返回 None（不抛错，条件中视为假）"""
    cur = ctx
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


# ---- 词法分析 ----

def tokenize(template: str) -> list:
    tokens = []
    i, n = 0, len(template)
    buf = []
    while i < n:
        if template.startswith("{{", i):
            if buf:
                tokens.append(TextToken("".join(buf)))
                buf = []
            end = template.find("}}", i + 2)
            if end == -1:
                raise TemplateError("模板语法错误: {{ 缺少闭合 }}", status_code=422)
            expr = template[i + 2:end].strip()
            if not _PATH_RE.match(expr):
                raise TemplateError(
                    f"模板语法错误: 非法变量表达式 '{{{{ {expr} }}}}'，"
                    f"仅支持变量名/点路径，禁止表达式", status_code=422)
            tokens.append(VarToken(expr))
            i = end + 2
        elif template.startswith("{%", i):
            if buf:
                tokens.append(TextToken("".join(buf)))
                buf = []
            end = template.find("%}", i + 2)
            if end == -1:
                raise TemplateError("模板语法错误: {% 缺少闭合 %}", status_code=422)
            tag = template[i + 2:end].strip()
            tokens.append(_parse_tag(tag))
            i = end + 2
        else:
            buf.append(template[i])
            i += 1
    if buf:
        tokens.append(TextToken("".join(buf)))
    return tokens


def _parse_tag(tag: str):
    if tag == "endif":
        return EndIfToken()
    if tag == "else":
        return ElseToken()
    if tag.startswith("if "):
        expr = tag[3:].strip()
        if not expr:
            raise TemplateError("模板语法错误: {% if %} 缺少条件", status_code=422)
        _validate_condition_syntax(expr)   # 语法预检（不依赖上下文，不求值）
        return IfStartToken(expr)
    if tag.startswith("elif "):
        expr = tag[5:].strip()
        if not expr:
            raise TemplateError("模板语法错误: {% elif %} 缺少条件", status_code=422)
        _validate_condition_syntax(expr)
        return ElifToken(expr)
    raise TemplateError(
        f"模板语法错误: 不支持的标签 '{{% {tag} %}}'，仅支持 if/elif/else/endif",
        status_code=422)


# ---- 受限条件文法解释器（沙箱，无代码执行） ----

def _validate_condition_syntax(expr: str) -> None:
    """纯语法预检：只验证表达式文法合法，不求值，不依赖上下文。

    通过走读 token 序列确保结构完整（所有操作数/运算符匹配，
    括号闭合，无多余内容），避免预检时因变量缺失导致比较运算报错。
    """
    ev = _ConditionEvaluator(expr, {})

    def walk_or():
        walk_and()
        while ev._peek() == "or":
            ev.pos += 1
            walk_and()

    def walk_and():
        walk_not()
        while ev._peek() == "and":
            ev.pos += 1
            walk_not()

    def walk_not():
        if ev._peek() == "not":
            ev.pos += 1
            walk_not()
            return
        walk_comparison()

    def walk_comparison():
        walk_operand()
        op = ev._peek()
        if (op == "not" and ev.pos + 1 < len(ev.tokens)
                and ev.tokens[ev.pos + 1] == "in"):
            ev.pos += 2
            walk_operand()
        elif op in ("==", "!=", "<", "<=", ">", ">=", "in"):
            ev.pos += 1
            walk_operand()

    def walk_operand():
        t = ev._peek()
        if t is None:
            raise TemplateError("条件表达式缺少操作数", status_code=422)
        if isinstance(t, tuple) and t[0] in ("str", "num", "lit"):
            ev.pos += 1
        elif t == "(":
            ev.pos += 1
            walk_or()
            if ev._peek() != ")":
                raise TemplateError("条件表达式括号未闭合", status_code=422)
            ev.pos += 1
        elif t == "[":
            ev.pos += 1
            while ev._peek() != "]":
                walk_operand()
                if ev._peek() == ",":
                    ev.pos += 1
                elif ev._peek() != "]":
                    raise TemplateError("列表字面量语法错误", status_code=422)
            ev.pos += 1
        elif isinstance(t, tuple) and t[0] == "path":
            ev.pos += 1
        else:
            raise TemplateError(
                f"条件表达式非法操作数: {t!r}", status_code=422)

    walk_or()
    if ev.pos != len(ev.tokens):
        raise TemplateError("条件表达式包含多余内容", status_code=422)


class _ConditionEvaluator:
    """受限条件求值器：or/and/not/比较/in/字面量/变量路径"""

    def __init__(self, expr: str, ctx: dict):
        self.ctx = ctx
        self.tokens = self._lex(expr)
        self.pos = 0

    def _lex(self, s: str) -> list:
        toks = []
        i, n = 0, len(s)
        while i < n:
            c = s[i]
            if c.isspace():
                i += 1
            elif s[i:i + 2] in ("==", "!=", "<=", ">="):
                toks.append(s[i:i + 2])
                i += 2
            elif c in "<>()[],":
                toks.append(c)
                i += 1
            elif c in "\"'":
                j = i + 1
                while j < n and s[j] != c:
                    j += 1
                if j >= n:
                    raise TemplateError("条件表达式字符串未闭合", status_code=422)
                toks.append(("str", s[i + 1:j]))
                i = j + 1
            elif c.isdigit() or (c == "-" and i + 1 < n and s[i + 1].isdigit()):
                j = i + 1
                while j < n and (s[j].isdigit() or s[j] == "."):
                    j += 1
                toks.append(("num", s[i:j]))
                i = j
            elif c.isalpha() or c == "_":
                j = i + 1
                while j < n and (s[j].isalnum() or s[j] == "_"):
                    j += 1
                word = s[i:j]
                if word == "and":
                    toks.append("and")
                elif word == "or":
                    toks.append("or")
                elif word == "not":
                    toks.append("not")
                elif word == "in":
                    toks.append("in")
                elif word == "true":
                    toks.append(("lit", True))
                elif word == "false":
                    toks.append(("lit", False))
                elif word == "none":
                    toks.append(("lit", None))
                else:
                    # 尝试识别点路径（如 user.name），逐段拼接
                    # 但只有当下一段是合法标识符才继续，
                    # 遇到关键字（and/or/not/in/true/false/none）停止
                    path_word = word
                    pos_j = j
                    while pos_j < n and s[pos_j] == ".":
                        next_start = pos_j + 1
                        if next_start >= n or not (s[next_start].isalpha()
                                                   or s[next_start] == "_"):
                            break
                        k = next_start + 1
                        while k < n and (s[k].isalnum() or s[k] == "_"):
                            k += 1
                        seg = s[next_start:k]
                        # 关键字不能作为路径的一部分
                        if seg in ("and", "or", "not", "in",
                                   "true", "false", "none"):
                            break
                        path_word += "." + seg
                        pos_j = k
                    toks.append(("path", path_word))
                    j = pos_j
                i = j
            else:
                raise TemplateError(f"条件表达式包含非法字符: {c!r}", status_code=422)
        return toks

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def parse(self):
        v = self._or()
        if self.pos != len(self.tokens):
            raise TemplateError("条件表达式包含多余内容", status_code=422)
        return v

    def _or(self):
        v = self._and()
        while self._peek() == "or":
            self.pos += 1
            right = self._and()
            v = v or right
        return v

    def _and(self):
        v = self._not()
        while self._peek() == "and":
            self.pos += 1
            right = self._not()
            v = v and right
        return v

    def _not(self):
        if self._peek() == "not":
            self.pos += 1
            return not self._not()
        return self._comparison()

    def _comparison(self):
        left = self._operand()
        op = self._peek()
        if op == "not" and self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1] == "in":
            self.pos += 2
            right = self._operand()
            return left not in right
        if op in ("==", "!=", "<", "<=", ">", ">=", "in"):
            self.pos += 1
            right = self._operand()
            return _apply(op, left, right)
        return bool(left)

    def _operand(self):
        t = self._peek()
        if t is None:
            raise TemplateError("条件表达式缺少操作数", status_code=422)
        if isinstance(t, tuple) and t[0] in ("str", "num", "lit"):
            self.pos += 1
            if t[0] == "num":
                return float(t[1]) if "." in t[1] else int(t[1])
            return t[1]
        if t == "(":
            self.pos += 1
            v = self._or()
            if self._peek() != ")":
                raise TemplateError("条件表达式括号未闭合", status_code=422)
            self.pos += 1
            return v
        if t == "[":
            self.pos += 1
            items = []
            while self._peek() != "]":
                items.append(self._operand())
                if self._peek() == ",":
                    self.pos += 1
                elif self._peek() != "]":
                    raise TemplateError("列表字面量语法错误", status_code=422)
            self.pos += 1
            return items
        if isinstance(t, tuple) and t[0] == "path":
            self.pos += 1
            return _resolve_path(self.ctx, t[1])
        raise TemplateError(f"条件表达式非法操作数: {t!r}", status_code=422)


def _apply(op: str, left, right) -> bool:
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "in":
        return left in right
    raise TemplateError(f"不支持的比较运算符: {op}", status_code=422)


# ---- 语法树构建 ----

def _parse_blocks(tokens: list) -> list:
    """构建模板语法树。

    栈设计：每次进入 if 分支时压入 IfNode，再压入当前分支 body 列表。
    因此 stack[-1] 永远是当前节点列表（body），stack[-2] 是对应的 IfNode。
    """
    root = []
    stack = [root]
    for t in tokens:
        if isinstance(t, TextToken):
            stack[-1].append(TextNode(t.text))
        elif isinstance(t, VarToken):
            stack[-1].append(VarNode(t.path))
        elif isinstance(t, IfStartToken):
            node = IfNode([(t.expr, [])])
            stack[-1].append(node)
            stack.append(node)          # 压入 IfNode 本身
            stack.append(node.branches[-1][1])  # 压入首个分支 body
        elif isinstance(t, ElifToken):
            if len(stack) < 3 or not isinstance(stack[-2], IfNode):
                raise TemplateError("模板语法错误: elif 无对应 if", status_code=422)
            if_node = stack[-2]
            stack.pop()  # 弹出旧分支 body
            if_node.branches.append((t.expr, []))
            stack.append(if_node.branches[-1][1])  # 压入新分支 body
        elif isinstance(t, ElseToken):
            if len(stack) < 3 or not isinstance(stack[-2], IfNode):
                raise TemplateError("模板语法错误: else 无对应 if", status_code=422)
            if_node = stack[-2]
            stack.pop()  # 弹出旧分支 body
            if_node.branches.append((None, []))
            stack.append(if_node.branches[-1][1])
        elif isinstance(t, EndIfToken):
            if len(stack) < 3 or not isinstance(stack[-2], IfNode):
                raise TemplateError("模板语法错误: endif 无对应 if", status_code=422)
            stack.pop()  # 弹出当前分支 body
            stack.pop()  # 弹出 IfNode
    if len(stack) != 1:
        raise TemplateError("模板语法错误: if 缺少 endif", status_code=422)
    return root


def _render_nodes(nodes: list, ctx: dict) -> str:
    out = []
    for node in nodes:
        if isinstance(node, TextNode):
            out.append(node.text)
        elif isinstance(node, VarNode):
            out.append(_stringify(_resolve_path(ctx, node.path)))
        elif isinstance(node, IfNode):
            for cond, body in node.branches:
                if cond is None or _ConditionEvaluator(cond, ctx).parse():
                    out.append(_render_nodes(body, ctx))
                    break
    return "".join(out)


class SafeTemplateEngine:
    """受限模板引擎：在隔离的受限环境中渲染，无代码执行能力"""

    @staticmethod
    def render(template: str, variables: dict) -> str:
        tokens = tokenize(template)
        nodes = _parse_blocks(tokens)
        return _render_nodes(nodes, variables)
