"""Prompt Bundle 管理系统：加载、选择、渲染、版本管理、回滚、差异对比、调用追踪。

- 版本可追溯：每次渲染记录 名称/版本/内容hash/时间戳（90 天保留，可回放）
- 版本管理：历史版本查询、回滚（激活指定版本为生产）、差异对比
- 渲染流程：输入变量校验（硬拒绝）-> 受限模板引擎渲染 -> 记录调用元数据
"""
import hashlib
import json
import time
from pathlib import Path

from ..errors import TemplateError
from .engine import SafeTemplateEngine
from .models import BundleStatus, PromptBundle
from .store import PromptCallStore
from .validation import validate_input_variables

_EXCLUDE_CTX = {"template", "changes", "eval_set"}


def _version_key(bundle: PromptBundle):
    parts = []
    for seg in bundle.version.replace("-", ".").split("."):
        parts.append(int(seg) if seg.isdigit() else seg)
    return parts


class PromptBundleManager:
    """Prompt Bundle 管理器"""

    def __init__(self, directory: Path, store: PromptCallStore | None = None):
        self.directory = Path(directory)
        self.store = store
        self._bundles: dict[str, list[PromptBundle]] = {}

    # ---- 加载与枚举 ----

    def load(self) -> "PromptBundleManager":
        self._bundles.clear()
        if not self.directory.exists():
            return self
        for f in sorted(self.directory.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                bundle = PromptBundle(**data)
                self._bundles.setdefault(bundle.name, []).append(bundle)
            except Exception as e:
                print(f"[prompt-bundle] 跳过文件 {f.name}: {e}")
        for versions in self._bundles.values():
            versions.sort(key=_version_key)
        return self

    def names(self) -> list[str]:
        return list(self._bundles.keys())

    def versions(self, name: str) -> list[dict]:
        versions = self._bundles.get(name)
        if not versions:
            raise TemplateError(f"Prompt Bundle 不存在: {name}",
                                status_code=404, code="bundle_not_found")
        return [{"name": b.name, "version": b.version, "status": b.status.value,
                 "description": b.description, "created_at": b.created_at,
                 "content_hash": self._content_hash(b)}
                for b in versions]

    def get(self, name: str, version: str | None = None) -> PromptBundle:
        """获取 Bundle；version 为空时自动选择生产/测试中的最新版本。

        显式指定已废弃版本 -> 拒绝渲染。
        """
        versions = self._bundles.get(name)
        if not versions:
            raise TemplateError(f"Prompt Bundle 不存在: {name}",
                                status_code=404, code="bundle_not_found")
        if version is not None:
            for b in versions:
                if b.version == version:
                    if b.status == BundleStatus.DEPRECATED:
                        raise TemplateError(
                            f"Bundle {name}@{version} 已废弃，禁止使用",
                            status_code=422, code="bundle_deprecated")
                    return b
            raise TemplateError(f"Bundle {name} 不存在版本 {version}",
                                status_code=404, code="bundle_version_not_found")
        return self._select_latest(versions)

    @staticmethod
    def _select_latest(versions: list[PromptBundle]) -> PromptBundle:
        """优先 production，其次 test，最后 draft（排除已废弃）"""
        for status in (BundleStatus.PRODUCTION, BundleStatus.TEST,
                       BundleStatus.DRAFT):
            cand = [b for b in versions if b.status == status]
            if cand:
                return cand[-1]
        raise TemplateError("该 Bundle 所有版本均已废弃",
                            status_code=422, code="bundle_all_deprecated")

    # ---- 渲染与调用追踪 ----

    def render(self, name: str, version: str | None,
               variables: dict | None = None) -> tuple[PromptBundle, str, dict]:
        """严格渲染：变量校验（硬拒绝）-> 受限模板引擎 -> 返回 (bundle, 渲染文本, 调用元数据)"""
        bundle = self.get(name, version)
        validated = validate_input_variables(bundle.input_schema, variables or {})
        ctx = self._build_context(bundle, validated)
        rendered = SafeTemplateEngine.render(bundle.template, ctx)
        meta = {
            "name": bundle.name,
            "version": bundle.version,
            "content_hash": self._content_hash(bundle),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "params": validated,
        }
        return bundle, rendered, meta

    async def persist_call(self, meta: dict, rendered: str) -> None:
        """异步持久化调用元数据（内容hash + 渲染hash + 时间戳）"""
        if self.store is None:
            return
        rendered_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]
        await self.store.save(meta["name"], meta["version"],
                              meta["content_hash"], rendered_hash, meta["params"])

    def _build_context(self, bundle: PromptBundle, variables: dict) -> dict:
        ctx = dict(variables)
        ctx["bundle"] = bundle.model_dump(mode="json", exclude=_EXCLUDE_CTX)
        ctx["few_shot"] = [e.model_dump(mode="json") for e in bundle.few_shot]
        ctx["few_shot_text"] = "\n".join(
            f"示例: {json.dumps(e.input, ensure_ascii=False)}\n输出: {e.output}"
            for e in bundle.few_shot)
        ctx["output_schema"] = bundle.output_json_schema
        ctx["context_budget"] = bundle.context_budget.model_dump(mode="json")
        return ctx

    @staticmethod
    def _content_hash(bundle: PromptBundle) -> str:
        payload = bundle.model_dump(mode="json", exclude={"changes", "created_at"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                         ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    # ---- 版本管理：保存 / 回滚 / 差异对比 ----

    def save(self, bundle: PromptBundle) -> None:
        """新增/更新 Bundle（写入 {name}__{version}.json 并重载）"""
        if not self.directory.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
        f = self.directory / f"{bundle.name}__{bundle.version}.json"
        f.write_text(json.dumps(bundle.model_dump(mode="json"),
                                ensure_ascii=False, indent=2),
                     encoding="utf-8")
        self.load()

    def activate(self, name: str, version: str) -> PromptBundle:
        """回滚/提升：将指定版本设为生产，原生产版本降级为测试。"""
        versions = self._bundles.get(name)
        if not versions:
            raise TemplateError(f"Prompt Bundle 不存在: {name}",
                                status_code=404, code="bundle_not_found")
        target = next((b for b in versions if b.version == version), None)
        if target is None:
            raise TemplateError(f"Bundle {name} 不存在版本 {version}",
                                status_code=404, code="bundle_version_not_found")
        changed = False
        for b in versions:
            new_status = BundleStatus.PRODUCTION if b is target \
                else (BundleStatus.TEST if b.status == BundleStatus.PRODUCTION
                      else b.status)
            if b.status != new_status:
                b.status = new_status
                changed = True
        if changed:
            self._persist_versions(name, versions)
        return target

    def _persist_versions(self, name: str, versions: list[PromptBundle]) -> None:
        for b in versions:
            f = self.directory / f"{b.name}__{b.version}.json"
            f.write_text(json.dumps(b.model_dump(mode="json"),
                                    ensure_ascii=False, indent=2),
                         encoding="utf-8")

    def diff(self, name: str, v1: str, v2: str) -> list[dict]:
        """两个版本差异对比（返回变更字段及 before/after）"""
        b1 = self.get(name, v1)
        b2 = self.get(name, v2)
        d1 = b1.model_dump(mode="json")
        d2 = b2.model_dump(mode="json")
        diffs = []
        for key in sorted(set(d1) | set(d2)):
            if d1.get(key) != d2.get(key):
                diffs.append({"field": key,
                              "v1": d1.get(key),
                              "v2": d2.get(key)})
        return diffs

    # ---- 调用记录查询（回放） ----

    async def calls(self, name: str | None = None, limit: int = 100) -> list[dict]:
        if self.store is None:
            return []
        return await self.store.list(name=name, limit=limit)

    async def get_call(self, call_id: int) -> dict | None:
        if self.store is None:
            return None
        return await self.store.get(call_id)
