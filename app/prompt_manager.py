"""Prompt 模板管理系统：基于名称+版本的加载、渲染、版本控制"""
import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from .errors import TemplateError


class PromptTemplate(BaseModel):
    """一条 Prompt 模板"""
    name: str
    version: str = "1.0.0"
    description: str = ""
    template: str                                   # 支持 {变量名} 占位符
    created_at: str = Field(
        default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def __hash__(self):
        return hash((self.name, self.version))


class PromptManager:
    """从模板目录加载/管理模板；同一名称下维护多版本，默认取最新版本"""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._templates: dict[str, list[PromptTemplate]] = {}

    def load(self) -> "PromptManager":
        """扫描目录下的 *.json 模板文件，按名称分组并按版本排序"""
        self._templates.clear()
        if not self.directory.exists():
            return self
        for f in sorted(self.directory.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                tpl = PromptTemplate(**data)
                self._templates.setdefault(tpl.name, []).append(tpl)
            except Exception as e:  # 单个文件损坏不影响整体加载
                print(f"[prompt] 跳过文件 {f.name}: {e}")
        for versions in self._templates.values():
            versions.sort(key=self._version_key)
        return self

    @staticmethod
    def _version_key(tpl: PromptTemplate):
        """将版本号字符串转为可排序的元组（支持 1.2.3 / 1.0.0-beta）"""
        parts = []
        for seg in tpl.version.replace("-", ".").split("."):
            parts.append(int(seg) if seg.isdigit() else seg)
        return parts

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """获取模板；version 为空时返回最新版本"""
        versions = self._templates.get(name)
        if not versions:
            raise TemplateError(f"Prompt 模板不存在: {name}",
                                status_code=404, code="template_not_found")
        if version is None:
            return versions[-1]
        for tpl in versions:
            if tpl.version == version:
                return tpl
        raise TemplateError(f"模板 {name} 不存在版本 {version}",
                            status_code=404, code="template_version_not_found")

    def render(self, name: str, version: str | None,
               variables: dict | None = None) -> tuple[str, PromptTemplate]:
        """渲染模板，返回 (渲染后文本, 模板对象)"""
        tpl = self.get(name, version)
        variables = variables or {}
        try:
            content = tpl.template.format_map(
                {str(k): str(v) for k, v in variables.items()})
        except KeyError as e:
            raise TemplateError(f"模板 {name} 渲染缺少变量: {e}",
                                status_code=422, code="template_render_error")
        return content, tpl

    def list_templates(self) -> list[dict]:
        """列出所有模板名称及其版本列表"""
        return [
            {"name": name, "versions": [v.version for v in versions],
             "description": versions[-1].description}
            for name, versions in self._templates.items()
        ]

    def list_versions(self, name: str) -> list[str]:
        try:
            return [v.version for v in self._templates[name]]
        except KeyError:
            raise TemplateError(f"Prompt 模板不存在: {name}",
                                status_code=404, code="template_not_found")

    def save(self, tpl: PromptTemplate) -> None:
        """持久化新模板（写入 {name}__{version}.json）并重新加载"""
        if not self.directory.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
        f = self.directory / f"{tpl.name}__{tpl.version}.json"
        f.write_text(json.dumps(tpl.model_dump(), ensure_ascii=False, indent=2),
                     encoding="utf-8")
        self.load()
