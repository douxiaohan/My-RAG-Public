"""Loader：BaseLoader + Pdf/Word/Excel/Ppt/Html 多格式解析。

- PDF 走 MinerU（无 OCR），其余格式各自解析，保留标题/章节/条款/表格/层级。
- 所有 Loader 统一输出 ``Document``；``doc_id`` 内容寻址（原始文件字节 SHA256）。
- 重依赖（docx/openpyxl/pptx）在方法内懒加载，保持包可轻量导入。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Document
from legal_rag.ingestion.dedup import FileDeduper

# parse_fn 约定：输入文件路径（str），返回 (文本, 元数据 dict)。
ParseFn = Callable[[str], tuple[str, dict[str, Any]]]


def _derive_doc_id(path: Path) -> str:
    """内容寻址 doc_id：原始文件字节 SHA256，稳定且与 C2 去重摘要一致。"""
    return FileDeduper.hash_file(path)


def _rows_to_markdown(rows: list[list[Any]]) -> str:
    """二维单元格 → markdown 表格（首行作表头）。"""
    if not rows:
        return ""

    def norm(cell: Any) -> str:
        if cell is None:
            return ""
        return str(cell).strip().replace("|", "\\|").replace("\n", " ")

    rows = [[norm(c) for c in row] for row in rows]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines.extend("| " + " | ".join(r) + " |" for r in rows[1:])
    return "\n".join(lines)


class BaseLoader(ABC):
    """文档解析器抽象基类。

    统一输出 ``Document``：``content`` 为保留结构的文本/标记，``metadata`` 携带来源、解析器等。
    """

    @abstractmethod
    def load(self, path: str | Path) -> Document:
        """解析单个文件为 ``Document``。"""

    @staticmethod
    def _make_document(
        path: Path, file_type: str, content: str, meta: dict[str, Any] | None = None
    ) -> Document:
        metadata: dict[str, Any] = {"source": str(path), "file_type": file_type}
        if meta:
            metadata.update(meta)
        return Document(
            doc_id=_derive_doc_id(path),
            file_type=file_type,
            title=metadata.get("title") or path.stem,
            content=content,
            metadata=metadata,
            page_count=metadata.get("page_count"),
        )


class PdfLoader(BaseLoader):
    """PDF 解析（MinerU，**无 OCR**）。

    - 保留标题/章节/条款/表格/页码：MinerU 产出 markdown，结构进入 ``content``。
    - 构造参数：
        - ``method``：解析方法，目前仅 ``"mineru"``。
        - ``parse_fn``：注入的自定义解析函数（测试/替换后端用），签名见 ``ParseFn``。
    """

    def __init__(
        self,
        method: str = "mineru",
        parse_fn: ParseFn | None = None,
        **kwargs: Any,
    ) -> None:
        self.method = method
        self.parse_fn = parse_fn
        self.options = kwargs

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        if self.method != "mineru":
            raise ConfigError(f"不支持的 PDF 解析方法：{self.method}")
        markdown, meta = self._parse(path)
        return self._make_document(
            path, "pdf", markdown, {"parser": "mineru", **(meta or {})}
        )

    def _parse(self, path: Path) -> tuple[str, dict[str, Any]]:
        if self.parse_fn is not None:
            return self.parse_fn(str(path))
        return self._run_mineru(path)

    @staticmethod
    def _run_mineru(path: Path) -> tuple[str, dict[str, Any]]:
        """真实 MinerU（无 OCR）调用：CLI 解析并收集 markdown 产物。"""
        if shutil.which("mineru") is None:
            raise ConfigError(
                "PDF Loader 需要 MinerU（无 OCR）：`pip install 'mineru[core]'`，"
                "或通过 `parse_fn` 注入自定义解析器"
            )
        with tempfile.TemporaryDirectory() as outdir:
            subprocess.run(
                ["mineru", "-p", str(path), "-o", outdir],
                check=True,
                capture_output=True,
                text=True,
            )
            md_files = sorted(Path(outdir).rglob("*.md"))
            if not md_files:
                raise ConfigError(f"MinerU 未产出 markdown：{path}")
            markdown = "\n\n".join(mf.read_text(encoding="utf-8") for mf in md_files)
        return markdown, {"parser": "mineru"}


class WordLoader(BaseLoader):
    """Word（.docx）解析：段落 + 表格，标题层级转 markdown 标题。"""

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        content, meta = self._parse(path)
        return self._make_document(path, "docx", content, meta)

    def _parse(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            import docx
        except ImportError as e:  # pragma: no cover - 依赖缺失分支
            raise ConfigError("Word Loader 需要 python-docx：`pip install python-docx`") from e

        d = docx.Document(str(path))
        parts: list[str] = []
        for para in d.paragraphs:
            text = (para.text or "").strip()
            if not text:
                continue
            level = _heading_level(getattr(para.style, "name", "") if para.style else "")
            parts.append(f"{'#' * level} {text}" if level else text)
        for table in d.tables:
            parts.append(_rows_to_markdown(
                [[cell.text for cell in row.cells] for row in table.rows]
            ))
        return "\n\n".join(parts), {"parser": "python-docx"}


class ExcelLoader(BaseLoader):
    """Excel（.xlsx）解析：每个 sheet 转 markdown 表格。"""

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        content, meta = self._parse(path)
        return self._make_document(path, "xlsx", content, meta)

    def _parse(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            import openpyxl
        except ImportError as e:  # pragma: no cover - 依赖缺失分支
            raise ConfigError("Excel Loader 需要 openpyxl：`pip install openpyxl`") from e

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        parts: list[str] = []
        first_sheet: str | None = None
        for ws in wb.worksheets:
            if first_sheet is None:
                first_sheet = ws.title
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            parts.append(f"## {ws.title}\n\n{_rows_to_markdown(rows)}")
        return "\n\n".join(parts), {"parser": "openpyxl", "title": first_sheet}


class PptLoader(BaseLoader):
    """PowerPoint（.pptx）解析：逐页提取标题与正文。"""

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        content, meta = self._parse(path)
        return self._make_document(path, "pptx", content, meta)

    def _parse(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            from pptx import Presentation
        except ImportError as e:  # pragma: no cover - 依赖缺失分支
            raise ConfigError("Ppt Loader 需要 python-pptx：`pip install python-pptx`") from e

        prs = Presentation(str(path))
        parts: list[str] = []
        for i, slide in enumerate(prs.slides, 1):
            parts.append(f"# 幻灯片 {i}")
            for shape in slide.shapes:
                if not shape.has_text_frame:
                    continue
                for para in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in para.runs).strip()
                    if text:
                        parts.append(text)
        return "\n\n".join(parts), {"parser": "python-pptx"}


class HtmlLoader(BaseLoader):
    """HTML 解析：stdlib ``html.parser``，提取标题/段落/列表/表格为 markdown。"""

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        extractor = _HtmlTextExtractor()
        extractor.feed(text)
        extractor.close()
        content = "\n\n".join(extractor.lines)
        meta: dict[str, Any] = {"parser": "html.parser"}
        if extractor.title:
            meta["title"] = extractor.title
        return self._make_document(path, "html", content, meta)


def _heading_level(style_name: str) -> int:
    """从样式名（'Heading 1' / '标题 2'）提取标题层级，非标题返回 0。"""
    name = (style_name or "").lower()
    for prefix in ("heading", "标题", "h"):
        if name.startswith(prefix):
            digits = "".join(ch for ch in name[len(prefix):] if ch.isdigit())
            if digits:
                return max(1, min(6, int(digits)))
    return 0


class _HtmlTextExtractor(HTMLParser):
    """轻量 HTML→markdown 提取器（标题/段落/列表/表格）。"""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.lines: list[str] = []
        self._buf: list[str] = []
        self._in_title = False
        self._row: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "title":
            self._in_title = True
            self._buf = []
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._buf = []
        elif tag in ("p", "li", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._buf = []

    def handle_data(self, data: str) -> None:
        self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        text = "".join(self._buf).strip()
        if tag == "title":
            self.title = text
            self._in_title = False
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            if text:
                self.lines.append("#" * int(tag[1]) + " " + text)
        elif tag in ("td", "th"):
            self._row.append(text)
        elif tag == "tr":
            if self._row:
                self.lines.append("| " + " | ".join(self._row) + " |")
            self._row = []
        elif tag == "li":
            if text:
                self.lines.append("- " + text)
        elif tag in ("p", "div", "br"):
            if text:
                self.lines.append(text)
        self._buf = []


# 扩展名 → Loader 实例（供编排层按文件类型分发）。
LOADERS: dict[str, BaseLoader] = {
    "pdf": PdfLoader(),
    "docx": WordLoader(),
    "xlsx": ExcelLoader(),
    "pptx": PptLoader(),
    "html": HtmlLoader(),
}


def get_loader(file_type: str) -> BaseLoader:
    """按文件类型返回对应 Loader。"""
    loader = LOADERS.get(file_type.lower())
    if loader is None:
        raise ConfigError(f"不支持的文档类型：{file_type}")
    return loader
