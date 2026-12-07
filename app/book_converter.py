"""Book format converters (TXT, MD, FB2, EPUB, DOCX) with footnote handling
and a user pronunciation/replacement dictionary helper for TeraTTS-GUI.
"""

from __future__ import annotations

import html
import html.entities
import os
import posixpath
import re
import urllib.parse
import zipfile
from typing import Iterable, Literal

# H6: xml.etree не защищён от XXE и «billion laughs», а книги приходят извне.
# defusedxml отказывается от DOCTYPE, внешних сущностей и сущностного взрыва.
try:  # pragma: no cover - ветка на случай отсутствия пакета
    import defusedxml.ElementTree as ET
    from defusedxml import DefusedXmlException
except ImportError:  # деградация без падения: остаётся stdlib с предупреждением
    import warnings
    import xml.etree.ElementTree as ET  # type: ignore[no-redef]

    class DefusedXmlException(Exception):  # type: ignore[no-redef]
        """Заглушка, если defusedxml не установлен."""

    warnings.warn(
        "defusedxml не установлен: разбор FB2/EPUB/DOCX без защиты от XXE "
        "и XML-бомб (см. requirements.txt)",
        RuntimeWarning,
        stacklevel=2,
    )

FootnoteMode = Literal["ignore", "inline", "keep"]

# H6: пределы на размер входа и распакованного архива. Без них крафт-файл
# (42 КБ zip → 4 ГБ) убивает приложение: GUI просто перестаёт отвечать.
MAX_INPUT_BYTES = 128 * 1024 * 1024          # файл книги/архива на диске
MAX_UNPACKED_BYTES = 512 * 1024 * 1024       # суммарный распакованный объём
MAX_ARCHIVE_MEMBER_BYTES = 64 * 1024 * 1024  # один файл внутри архива
MAX_COMPRESSION_RATIO = 200                  # защита от zip-бомбы

# Исключения, которые может бросить разбор XML (stdlib и defusedxml).
_XML_PARSE_ERRORS = (ET.ParseError, DefusedXmlException)

# Внутренний формат разобранного дерева: подмена ET ради читаемости ниже.

SUPPORTED_BOOK_EXTENSIONS: tuple[str, ...] = (
    ".txt",
    ".md",
    ".log",
    ".fb2",
    ".epub",
    ".docx",
)

_EPUB_OPS_NS = "http://www.idpf.org/2007/ops"
_XLINK_NS = "http://www.w3.org/1999/xlink"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

_EPUB_SINGLE_NOTE_TYPES = {"footnote", "endnote", "rearnote"}
_EPUB_CONTAINER_NOTE_TYPES = {"footnote", "endnote", "rearnote", "footnotes", "endnotes"}
_EPUB_NOTE_ROLES = {"doc-footnote", "doc-endnote", "doc-footnotes", "doc-endnotes"}

_XML_BUILTIN_ENTITIES = {"lt", "gt", "amp", "quot", "apos"}
_NAMED_ENTITY_RE = re.compile(r"&([A-Za-z][A-Za-z0-9]+);")
_HEADING_TERMINAL_CHARS = ".!?…:;»\"')"


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    if ":" in tag:
        return tag.split(":", 1)[1]
    return tag


def _clean_inline_spaces(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+([.,!?;:])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _ensure_heading_period(text: str) -> str:
    """Добавляет точку к заголовку главы, если в конце нет знака завершения."""
    stripped = text.strip()
    if not stripped:
        return stripped
    # Проверяем последний значимый символ (или предпоследний перед закрывающей кавычкой/скобкой)
    if stripped[-1] in ".!?…:;":
        return stripped
    if len(stripped) >= 2 and stripped[-1] in "»\"')" and stripped[-2] in ".!?…:;":
        return stripped
    return stripped + "."


def _unescape_html_entities_for_xml(raw_xml: str) -> str:
    """Заменяет именованные HTML-сущности (&nbsp;, &mdash;, &laquo;...) на символы Unicode,
    оставляя стандартные XML-сущности (&amp;, &lt;, &gt;, &quot;, &apos;) нетронутыми."""
    def _replace(m: re.Match[str]) -> str:
        name = m.group(1)
        if name in _XML_BUILTIN_ENTITIES:
            return m.group(0)
        cp = html.entities.name2codepoint.get(name)
        if cp is not None:
            return " " if cp == 0xA0 else chr(cp)
        return m.group(0)

    return _NAMED_ENTITY_RE.sub(_replace, raw_xml)


def _check_unpacked_size(zf: zipfile.ZipFile, label: str = "архив") -> None:
    """H6: до чтения проверяем заявленный распакованный размер и коэффициент сжатия."""
    total = 0
    biggest = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        size = int(getattr(info, "file_size", 0) or 0)
        total += size
        biggest = max(biggest, size)
        if size > MAX_ARCHIVE_MEMBER_BYTES:
            raise ValueError(
                f"{label}: файл {info.filename!r} внутри архива заявлен как "
                f"{size / 1024 / 1024:.1f} МБ (лимит {MAX_ARCHIVE_MEMBER_BYTES // 1024 // 1024} МБ)"
            )
        packed = int(getattr(info, "compress_size", 0) or 0)
        if packed > 0 and size / packed > MAX_COMPRESSION_RATIO:
            raise ValueError(
                f"{label}: подозрение на zip-бомбу в {info.filename!r} "
                f"({size} Б распаковки из {packed} Б, коэффициент "
                f"{size / packed:.0f} > {MAX_COMPRESSION_RATIO})"
            )
    if total > MAX_UNPACKED_BYTES:
        raise ValueError(
            f"{label}: распакованный объём {total / 1024 / 1024:.0f} МБ "
            f"превышает лимит {MAX_UNPACKED_BYTES // 1024 // 1024} МБ"
        )
    if biggest == 0 and total == 0:
        # архивы с нулевыми размерами в центральном каталоге встречаются,
        # дальше размер контролируется по факту чтения (_read_member)
        return


def _read_member(zf: zipfile.ZipFile, name: str, label: str = "архив") -> bytes:
    """H6: чтение файла из архива с контролем фактического размера."""
    with zf.open(name) as fh:
        data = fh.read(MAX_ARCHIVE_MEMBER_BYTES + 1)
    if len(data) > MAX_ARCHIVE_MEMBER_BYTES:
        raise ValueError(
            f"{label}: файл {name!r} при распаковке превысил лимит "
            f"{MAX_ARCHIVE_MEMBER_BYTES // 1024 // 1024} МБ"
        )
    return data


def _check_input_size(path: str, ext: str) -> None:
    """H6: не открываем книгу, которая сама по себе больше разумного."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if size > MAX_INPUT_BYTES:
        raise ValueError(
            f"Файл {os.path.basename(path)} — {size / 1024 / 1024:.0f} МБ, "
            f"это больше лимита {MAX_INPUT_BYTES // 1024 // 1024} МБ ({ext})"
        )


def decode_text_bytes(raw: bytes) -> str:
    """Decode bytes using UTF-8 with BOM or cp1251 fallback."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1251", errors="replace")


# ---------------------------------------------------------------------------
# FB2
# ---------------------------------------------------------------------------

def _fb2_href(el: ET.Element) -> str:
    return (
        el.attrib.get(f"{{{_XLINK_NS}}}href")
        or el.attrib.get("l:href")
        or el.attrib.get("xlink:href")
        or el.attrib.get("href")
        or ""
    )


def _extract_fb2_notes(root: ET.Element) -> dict[str, str]:
    notes: dict[str, str] = {}
    for body in root.iter():
        if _local_name(body.tag).lower() != "body":
            continue
        bname = (body.attrib.get("name") or "").lower()
        if bname not in {"notes", "comments"}:
            continue
        for el in body.iter():
            el_id = el.attrib.get("id")
            if not el_id:
                continue
            parts: list[str] = []
            for child in el:
                lname = _local_name(child.tag).lower()
                if lname == "title":
                    continue
                if lname in {"p", "v", "subtitle", "text-author"}:
                    t = _clean_inline_spaces("".join(child.itertext()))
                    if t:
                        parts.append(t)
            if not parts:
                for p in el.iter():
                    if _local_name(p.tag).lower() in {"p", "v"}:
                        t = _clean_inline_spaces("".join(p.itertext()))
                        if t:
                            parts.append(t)
            if parts:
                notes[el_id] = " ".join(parts)
    return notes


def _fb2_node_text(
    el: ET.Element,
    mode: FootnoteMode,
    notes: dict[str, str],
) -> str:
    out: list[str] = []

    def walk(node: ET.Element) -> None:
        lname = _local_name(node.tag).lower()
        if mode != "keep" and lname == "a":
            ltype = (node.attrib.get("type") or "").lower()
            if ltype in {"note", "comment"}:
                if mode == "inline":
                    tid = _fb2_href(node).lstrip("#")
                    note_txt = notes.get(tid)
                    if note_txt:
                        out.append(f" ({note_txt})")
                if node.tail:
                    out.append(node.tail)
                return

        if mode != "keep" and lname == "sup" and len(node) == 1 and not (node.text or "").strip():
            child = node[0]
            if _local_name(child.tag).lower() == "a" and (child.attrib.get("type") or "").lower() in {"note", "comment"}:
                if not (child.tail or "").strip():
                    if mode == "inline":
                        tid = _fb2_href(child).lstrip("#")
                        note_txt = notes.get(tid)
                        if note_txt:
                            out.append(f" ({note_txt})")
                    if node.tail:
                        out.append(node.tail)
                    return

        if node.text:
            out.append(node.text)
        for child in node:
            walk(child)
        if node.tail and node is not el:
            out.append(node.tail)

    walk(el)
    raw = "".join(out).strip()
    return _clean_inline_spaces(raw) if mode != "keep" else raw


def convert_fb2_to_txt(fb2_xml: str, footnote_mode: FootnoteMode = "ignore") -> str:
    """Convert FictionBook (.fb2) XML string to plain text."""
    prepared_xml = _unescape_html_entities_for_xml(fb2_xml)
    try:
        root = ET.fromstring(prepared_xml)
    except _XML_PARSE_ERRORS as exc:
        raise ValueError(f"Invalid FB2 XML: {exc}") from exc

    bodies = [el for el in root.iter() if _local_name(el.tag).lower() == "body"]
    if not bodies:
        return ""

    main_body: ET.Element | None = None
    for b in bodies:
        bname = (b.attrib.get("name") or "").lower()
        if not bname or bname == "main":
            main_body = b
            break
    if main_body is None:
        main_body = bodies[0]

    notes = _extract_fb2_notes(root) if footnote_mode == "inline" else {}
    parent_map = {child: parent for parent in main_body.iter() for child in parent}

    paragraphs: list[str] = []
    for el in main_body.iter():
        lname = _local_name(el.tag).lower()
        if lname in {"p", "v", "subtitle", "text-author"}:
            t = _fb2_node_text(el, footnote_mode, notes)
            if t:
                parent = parent_map.get(el)
                parent_name = _local_name(parent.tag).lower() if parent is not None else ""
                if lname == "subtitle" or parent_name == "title":
                    t = _ensure_heading_period(t)
                paragraphs.append(t)

    return "\n\n".join(paragraphs).strip()


# ---------------------------------------------------------------------------
# EPUB
# ---------------------------------------------------------------------------

def _epub_resolve_href(base_dir: str, href: str) -> str:
    without_frag = href.split("#", 1)[0]
    decoded = urllib.parse.unquote(without_frag)
    joined = posixpath.normpath(posixpath.join(base_dir, decoded))
    return joined.lstrip("/")


def _epub_spine_paths(zf: zipfile.ZipFile, name_map: dict[str, str]) -> list[str]:
    container_key = name_map.get("meta-inf/container.xml")
    if not container_key:
        return []
    try:
        c_root = ET.fromstring(decode_text_bytes(_read_member(zf, container_key, "EPUB")))
    except _XML_PARSE_ERRORS:
        return []

    opf_path = ""
    for el in c_root.iter():
        if _local_name(el.tag) == "rootfile":
            opf_path = el.attrib.get("full-path", "")
            if opf_path:
                break
    opf_key = name_map.get(opf_path.replace("\\", "/").lower())
    if not opf_key:
        return []

    try:
        opf_root = ET.fromstring(decode_text_bytes(_read_member(zf, opf_key, "EPUB")))
    except _XML_PARSE_ERRORS:
        return []

    base_dir = posixpath.dirname(opf_path)
    manifest: dict[str, str] = {}
    nav_ids: set[str] = set()
    for el in opf_root.iter():
        if _local_name(el.tag) == "item":
            item_id = el.attrib.get("id", "")
            href = el.attrib.get("href", "")
            if item_id and href:
                manifest[item_id] = href
                if "nav" in el.attrib.get("properties", "").split():
                    nav_ids.add(item_id)

    docs: list[str] = []
    for el in opf_root.iter():
        if _local_name(el.tag) == "itemref":
            idref = el.attrib.get("idref", "")
            if not idref or idref in nav_ids:
                continue
            href = manifest.get(idref)
            if not href:
                continue
            resolved = _epub_resolve_href(base_dir, href).lower()
            if resolved in name_map:
                docs.append(name_map[resolved])
    return docs


def _epub_ncx_paths(zf: zipfile.ZipFile, name_map: dict[str, str]) -> list[str]:
    ncx_key = next((v for k, v in name_map.items() if k.endswith(".ncx")), None)
    if not ncx_key:
        return []
    try:
        ncx_root = ET.fromstring(decode_text_bytes(_read_member(zf, ncx_key, "EPUB")))
    except _XML_PARSE_ERRORS:
        return []
    base_dir = posixpath.dirname(ncx_key)
    docs: list[str] = []
    for el in ncx_root.iter():
        if _local_name(el.tag) == "content":
            src = el.attrib.get("src", "")
            if src:
                resolved = _epub_resolve_href(base_dir, src).lower()
                if resolved in name_map:
                    docs.append(name_map[resolved])
    return docs


def _epub_tokens(el: ET.Element, attr: str) -> set[str]:
    if attr == "type":
        raw = el.attrib.get(f"{{{_EPUB_OPS_NS}}}type") or el.attrib.get("epub:type") or ""
    else:
        raw = el.attrib.get("role") or ""
    return {t.lower() for t in raw.split() if t}


def _clean_epub_note_element(el: ET.Element) -> str:
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        lname = _local_name(node.tag).lower()
        if lname == "a":
            types = _epub_tokens(node, "type")
            roles = _epub_tokens(node, "role")
            txt = "".join(node.itertext()).strip()
            if "backlink" in types or "doc-backlink" in roles or re.fullmatch(r"[↩↑]+", txt):
                if node.tail:
                    parts.append(node.tail)
                return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
        if node.tail and node is not el:
            parts.append(node.tail)

    walk(el)
    cleaned = re.sub(r"[↩↑]+$", "", "".join(parts)).strip()
    return _clean_inline_spaces(cleaned)


def _parse_epub_body(raw_xml: str) -> tuple[Literal["ok", "skip", "fallback"], ET.Element | None]:
    """Разбирает XHTML главы EPUB, различая оглавление (skip) и битый HTML (fallback)."""
    prepared = _unescape_html_entities_for_xml(raw_xml)
    try:
        root = ET.fromstring(prepared)
    except _XML_PARSE_ERRORS:
        return "fallback", None

    body = next((el for el in root.iter() if _local_name(el.tag).lower() == "body"), None)
    if body is None:
        return "skip", None
    for nav in body.iter():
        if _local_name(nav.tag).lower() == "nav" and "toc" in _epub_tokens(nav, "type"):
            return "skip", None
    return "ok", body


def _fallback_html_to_text(raw_html: str) -> str:
    """Безопасное извлечение текста из невалидного HTML без утечки CSS/скриптов/head."""
    cleaned = re.sub(r"(?is)<(head|style|script)\b[^>]*>.*?</\1>", " ", raw_html)
    cleaned = re.sub(
        r"""(?is)<nav\b[^>]*epub:type\s*=\s*["'][^"']*\btoc\b[^"']*["'][^>]*>.*?</nav>""",
        " ",
        cleaned,
    )
    # Заголовки <h1>..<h6> завершаем точкой, если её нет
    def _fix_heading(m: re.Match[str]) -> str:
        inner = _clean_inline_spaces(html.unescape(re.sub(r"<[^>]+>", " ", m.group(2))))
        return f"\n{_ensure_heading_period(inner)}\n" if inner else "\n"

    cleaned = re.sub(r"(?is)<(h[1-6])\b[^>]*>(.*?)</\1>", _fix_heading, cleaned)
    cleaned = re.sub(r"(?i)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?i)</(p|div|li|blockquote|section|article|tr)>", "\n", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [_clean_inline_spaces(line) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def convert_epub_to_txt(epub_path_or_bytes: str | bytes, footnote_mode: FootnoteMode = "ignore") -> str:
    """Convert EPUB archive to plain text with footnote handling and preserved spine order."""
    import io

    src = epub_path_or_bytes if isinstance(epub_path_or_bytes, str) else io.BytesIO(epub_path_or_bytes)
    with zipfile.ZipFile(src, "r") as zf:
        _check_unpacked_size(zf, "EPUB")  # H6: до любого чтения содержимого
        name_map = {
            info.filename.replace("\\", "/").lower(): info.filename
            for info in zf.infolist()
            if not info.is_dir()
        }
        docs = _epub_spine_paths(zf, name_map)
        if not docs:
            docs = _epub_ncx_paths(zf, name_map)
        if not docs:
            docs = [
                v for k, v in sorted(name_map.items()) if k.endswith((".xhtml", ".html", ".htm"))
            ]
        if not docs:
            raise ValueError("No readable content found in EPUB")

        seen: set[str] = set()
        # Сохраняем строгий порядок глав из spine: (doc_name, "xml"|"fallback", body_or_text)
        ordered_docs: list[tuple[str, str, ET.Element | str]] = []
        for doc_name in docs:
            if doc_name in seen:
                continue
            seen.add(doc_name)
            raw_text = decode_text_bytes(_read_member(zf, doc_name, "EPUB"))
            status, body = _parse_epub_body(raw_text)
            if status == "ok" and body is not None:
                ordered_docs.append((doc_name, "xml", body))
            elif status == "fallback":
                fallback_txt = _fallback_html_to_text(raw_text)
                if fallback_txt:
                    ordered_docs.append((doc_name, "fallback", fallback_txt))
            # status == "skip" (TOC или пустой документ) — намеренно пропускаем!

        notes_map: dict[str, str] = {}
        if footnote_mode != "keep":
            for doc_name, kind, payload in ordered_docs:
                if kind != "xml":
                    continue
                body = payload  # type: ignore[assignment]
                doc_lower = doc_name.replace("\\", "/").lower()
                parent_map = {c: p for p in body.iter() for c in p}
                for el in list(body.iter()):
                    types = _epub_tokens(el, "type")
                    roles = _epub_tokens(el, "role")
                    is_single = bool(types & _EPUB_SINGLE_NOTE_TYPES) or "doc-footnote" in roles or "doc-endnote" in roles
                    if is_single:
                        el_id = el.attrib.get("id") or (parent_map.get(el).attrib.get("id") if parent_map.get(el) is not None else None)
                        if el_id:
                            ntext = _clean_epub_note_element(el)
                            if ntext:
                                notes_map[f"{doc_lower}#{el_id}"] = ntext
                                notes_map.setdefault(f"#{el_id}", ntext)

        def extract_epub_body(doc_name: str, body: ET.Element) -> str:
            base_dir = posixpath.dirname(doc_name)
            out: list[str] = []

            def walk(node: ET.Element) -> None:
                lname = _local_name(node.tag).lower()
                if lname in {"style", "script", "head"}:
                    return
                if footnote_mode != "keep":
                    types = _epub_tokens(node, "type")
                    roles = _epub_tokens(node, "role")
                    if (types & _EPUB_CONTAINER_NOTE_TYPES) or (roles & _EPUB_NOTE_ROLES):
                        if node.tail:
                            out.append(node.tail)
                        return

                    if lname == "a":
                        href = node.attrib.get("href", "")
                        frag = href.split("#", 1)[1] if "#" in href else ""
                        resolved_doc = doc_name if href.startswith("#") else _epub_resolve_href(base_dir, href)
                        note_txt = (
                            notes_map.get(f"{resolved_doc.lower()}#{frag}") if frag else None
                        ) or (notes_map.get(f"#{frag}") if frag else None)
                        is_ref = "noteref" in types or "doc-noteref" in roles
                        if is_ref:
                            if footnote_mode == "inline" and note_txt:
                                out.append(f" ({note_txt})")
                            if node.tail:
                                out.append(node.tail)
                            return

                    if lname == "sup" and len(node) == 1 and not (node.text or "").strip():
                        child = node[0]
                        if _local_name(child.tag).lower() == "a":
                            ctypes = _epub_tokens(child, "type")
                            croles = _epub_tokens(child, "role")
                            href = child.attrib.get("href", "")
                            frag = href.split("#", 1)[1] if "#" in href else ""
                            resolved_doc = doc_name if href.startswith("#") else _epub_resolve_href(base_dir, href)
                            note_txt = (
                                notes_map.get(f"{resolved_doc.lower()}#{frag}") if frag else None
                            ) or (notes_map.get(f"#{frag}") if frag else None)
                            if ("noteref" in ctypes or "doc-noteref" in croles or note_txt is not None) and not (child.tail or "").strip():
                                if footnote_mode == "inline" and note_txt:
                                    out.append(f" ({note_txt})")
                                if node.tail:
                                    out.append(node.tail)
                                return

                if lname in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    h_parts: list[str] = []
                    if node.text:
                        h_parts.append(node.text)
                    for child in node:
                        h_parts.append("".join(child.itertext()))
                    h_txt = _clean_inline_spaces("".join(h_parts))
                    if h_txt:
                        out.append(f"\n{_ensure_heading_period(h_txt)}\n")
                    if node.tail and node is not body:
                        out.append(node.tail)
                    return

                if node.text:
                    out.append(node.text)
                for child in node:
                    walk(child)
                if lname in {"p", "div", "li", "blockquote"}:
                    out.append("\n")
                if node.tail and node is not body:
                    out.append(node.tail)

            walk(body)
            lines = [
                _clean_inline_spaces(line) if footnote_mode != "keep" else line.strip()
                for line in "".join(out).splitlines()
            ]
            return "\n".join(line for line in lines if line)

        chapters: list[str] = []
        for doc_name, kind, payload in ordered_docs:
            if kind == "xml":
                txt = extract_epub_body(doc_name, payload)  # type: ignore[arg-type]
            else:
                txt = str(payload)
            if txt:
                chapters.append(txt)

        return "\n\n".join(chapters).strip()


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def _docx_attr(el: ET.Element, name: str) -> str:
    return el.attrib.get(f"{{{_W_NS}}}{name}") or el.attrib.get(f"w:{name}") or el.attrib.get(name) or ""


def _collect_docx_paragraph(
    node: ET.Element,
    out: list[str],
    footnote_mode: FootnoteMode,
    footnotes: dict[str, str],
    endnotes: dict[str, str],
) -> None:
    lname = _local_name(node.tag)
    # Пропускаем удалённый текст, инструкции полей и резервную VML-ветку AlternateContent
    if lname in {"delText", "instrText", "Fallback"}:
        return
    if lname in {"footnoteReference", "endnoteReference"}:
        if footnote_mode == "inline":
            nid = _docx_attr(node, "id")
            src = footnotes if lname == "footnoteReference" else endnotes
            ntext = src.get(nid)
            if ntext:
                out.append(f" ({ntext})")
        return
    if lname == "t":
        if node.text:
            out.append(node.text)
        return
    if lname == "tab":
        out.append("\t")
        return
    if lname in {"br", "cr"}:
        out.append("\n")
        return
    for child in node:
        _collect_docx_paragraph(child, out, footnote_mode, footnotes, endnotes)


def _iter_docx_paragraphs_skip_fallback(root: ET.Element) -> Iterable[ET.Element]:
    """Обходит параграфы <w:p> документа DOCX, не заходя в дублирующие ветки <mc:Fallback>
    и не собирая вложенные <w:p> внутри текстовых рамок повторно на верхнем уровне."""
    def walk(node: ET.Element, inside_p: bool = False) -> Iterable[ET.Element]:
        lname = _local_name(node.tag)
        if lname == "Fallback":
            return
        if lname == "p":
            if not inside_p:
                yield node
            # Всё равно проверим вложенные txbxContent на случай рамок внутри параграфа:
            for child in node:
                if _local_name(child.tag) != "Fallback":
                    yield from _walk_for_txbx(child)
            return
        for child in node:
            yield from walk(child, inside_p=inside_p)

    def _walk_for_txbx(node: ET.Element) -> Iterable[ET.Element]:
        lname = _local_name(node.tag)
        if lname == "Fallback":
            return
        if lname == "txbxContent":
            for child in node:
                yield from walk(child, inside_p=False)
            return
        for child in node:
            yield from _walk_for_txbx(child)

    yield from walk(root, inside_p=False)


def _collect_docx_paragraph_direct(
    p_node: ET.Element,
    out: list[str],
    footnote_mode: FootnoteMode,
    footnotes: dict[str, str],
    endnotes: dict[str, str],
) -> None:
    """Собирает текст самого параграфа <w:p>, не дублируя текст вложенных <w:txbxContent>."""
    def walk(node: ET.Element) -> None:
        lname = _local_name(node.tag)
        if lname in {"delText", "instrText", "Fallback", "txbxContent"}:
            return
        if lname in {"footnoteReference", "endnoteReference"}:
            if footnote_mode == "inline":
                nid = _docx_attr(node, "id")
                src = footnotes if lname == "footnoteReference" else endnotes
                ntext = src.get(nid)
                if ntext:
                    out.append(f" ({ntext})")
            return
        if lname == "t":
            if node.text:
                out.append(node.text)
            return
        if lname == "tab":
            out.append("\t")
            return
        if lname in {"br", "cr"}:
            out.append("\n")
            return
        for child in node:
            walk(child)

    walk(p_node)


def _is_docx_heading(p_node: ET.Element) -> bool:
    for child in p_node:
        if _local_name(child.tag) == "pPr":
            for prop in child:
                if _local_name(prop.tag) == "pStyle":
                    val = _docx_attr(prop, "val").lower()
                    if val.startswith(("heading", "заголовок", "title")):
                        return True
    return False


def _extract_docx_notes(zf: zipfile.ZipFile, name_map: dict[str, str], path: str, tag: str) -> dict[str, str]:
    key = name_map.get(path.lower())
    if not key:
        return {}
    try:
        root = ET.fromstring(decode_text_bytes(_read_member(zf, key, "DOCX")))
    except _XML_PARSE_ERRORS:
        return {}
    notes: dict[str, str] = {}
    for el in root.iter():
        if _local_name(el.tag) != tag:
            continue
        ntype = _docx_attr(el, "type")
        if ntype in {"separator", "continuationSeparator"}:
            continue
        nid = _docx_attr(el, "id")
        if not nid:
            continue
        paras: list[str] = []
        for p in _iter_docx_paragraphs_skip_fallback(el):
            parts: list[str] = []
            _collect_docx_paragraph_direct(p, parts, "ignore", {}, {})
            t = _clean_inline_spaces("".join(parts))
            if t:
                paras.append(t)
        if paras:
            notes[nid] = " ".join(paras)
    return notes


def convert_docx_to_txt(docx_path_or_bytes: str | bytes, footnote_mode: FootnoteMode = "ignore") -> str:
    """Convert DOCX archive to plain text with footnote/endnote handling and no textbox duplication."""
    import io

    src = docx_path_or_bytes if isinstance(docx_path_or_bytes, str) else io.BytesIO(docx_path_or_bytes)
    with zipfile.ZipFile(src, "r") as zf:
        _check_unpacked_size(zf, "DOCX")  # H6
        name_map = {
            info.filename.replace("\\", "/").lower(): info.filename
            for info in zf.infolist()
            if not info.is_dir()
        }
        doc_key = name_map.get("word/document.xml")
        if not doc_key:
            raise ValueError("Invalid DOCX: word/document.xml not found")
        doc_root = ET.fromstring(decode_text_bytes(_read_member(zf, doc_key, "DOCX")))

        footnotes = _extract_docx_notes(zf, name_map, "word/footnotes.xml", "footnote") if footnote_mode == "inline" else {}
        endnotes = _extract_docx_notes(zf, name_map, "word/endnotes.xml", "endnote") if footnote_mode == "inline" else {}

        paragraphs: list[str] = []
        for p in _iter_docx_paragraphs_skip_fallback(doc_root):
            parts: list[str] = []
            _collect_docx_paragraph_direct(p, parts, footnote_mode, footnotes, endnotes)
            raw = "".join(parts).strip()
            text = _clean_inline_spaces(raw) if footnote_mode != "keep" else raw
            if text:
                if _is_docx_heading(p):
                    text = _ensure_heading_period(text)
                paragraphs.append(text)
        return "\n\n".join(paragraphs).strip()


# ---------------------------------------------------------------------------
# Unified reader + User pronunciation dictionary
# ---------------------------------------------------------------------------

def read_book_text(file_path: str, footnote_mode: FootnoteMode = "ignore") -> str:
    """Read text from .txt, .md, .log, .fb2, .epub, or .docx."""
    ext = os.path.splitext(file_path)[1].lower()
    _check_input_size(file_path, ext)  # H6
    if ext == ".fb2":
        with open(file_path, "rb") as f:
            return convert_fb2_to_txt(decode_text_bytes(f.read()), footnote_mode=footnote_mode)
    if ext == ".epub":
        return convert_epub_to_txt(file_path, footnote_mode=footnote_mode)
    if ext == ".docx":
        return convert_docx_to_txt(file_path, footnote_mode=footnote_mode)
    with open(file_path, "rb") as f:
        return decode_text_bytes(f.read())


def parse_user_dictionary_rules(rules: Iterable[str]) -> list[tuple[re.Pattern[str], str]]:
    """Parse user rules (`word=replacement`, `"exact"="replacement"`, or `regex"pat"="rep"`)."""
    compiled: list[tuple[re.Pattern[str], str]] = []
    for raw in rules:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        if line.startswith('regex"') and '"="' in line:
            body = line[len('regex"'):]
            pat, rep = body.split('"="', 1)
            rep = rep[:-1] if rep.endswith('"') else rep
            try:
                compiled.append((re.compile(pat), rep))
            except re.error:
                continue
            continue

        left, right = line.split("=", 1)
        left = left.strip()
        right = right.strip()
        if left.startswith('"') and left.endswith('"') and len(left) >= 2:
            left = left[1:-1]
            flags = 0
        else:
            flags = re.IGNORECASE
        if right.startswith('"') and right.endswith('"') and len(right) >= 2:
            right = right[1:-1]
        if not left:
            continue
        # Экранируем обратные слэши в буквальной замене, чтобы \1 или \n не ломали pattern.sub()
        safe_right = right.replace("\\", "\\\\")
        pattern = re.compile(rf"(?<!\w){re.escape(left)}(?!\w)", flags)
        compiled.append((pattern, safe_right))
    return compiled


def apply_user_dictionary(text: str, rules: Iterable[str]) -> str:
    """Apply user pronunciation/replacement rules to text."""
    compiled = parse_user_dictionary_rules(rules)
    if not compiled or not text:
        return text
    result = text
    for pattern, replacement in compiled:
        try:
            result = pattern.sub(replacement, result)
        except re.error:
            continue
    return result
