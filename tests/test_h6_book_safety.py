"""H6: защита разбора книг (FB2/EPUB/DOCX) от XXE, XML-бомб и zip-бомб.

Тесты проверяют ДВА слоя защиты:
1. `defusedxml` установлен — то есть боевой разбор идёт через защищённый парсер;
2. лимиты объёма (`MAX_INPUT_BYTES`, `MAX_UNPACKED_BYTES`,
   `MAX_ARCHIVE_MEMBER_BYTES`, `MAX_COMPRESSION_RATIO`) срабатывают до того,
   как опасный файл будет прочитан целиком.

Отдельно проверяется, что обычные книги конвертируются как раньше:
защита не должна ломать нормальные FB2/EPUB/DOCX.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / ".." / "app"))

import book_converter as bc  # noqa: E402


# ---------------------------------------------------------------------------
# Вспомогательные генераторы архивов
# ---------------------------------------------------------------------------

def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _stored_zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Архив без сжатия: нужен, чтобы zipfile не «схлопнул» бомбу сам."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


FRAME = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
    "<manifest><item id=\"c1\" href=\"ch1.xhtml\" media-type=\"application/xhtml+xml\"/>"
    "</manifest>"
    "<spine><itemref idref=\"c1\"/></spine>"
    "</package>"
)

CHAPTER = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Гл</title></head>'
    "<body><p>Первая строка.</p><p>Вторая строка.</p></body></html>"
)

DOCUMENT_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body><w:p><w:r><w:t>Абзац номер один.</w:t></w:r></w:p>"
    "<w:p><w:r><w:t>Абзац номер два.</w:t></w:r></w:p></w:body></w:document>"
)


def _minimal_epub(chapter_xml: str = CHAPTER) -> bytes:
    return _zip_bytes(
        {
            "mimetype": b"application/epub+zip",
            "META-INF/container.xml": (
                b'<?xml version="1.0"?><container version="1.0" '
                b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                b'<rootfile full-path="OEBPS/content.opf" '
                b'media-type="application/oebps-package+xml"/></rootfiles></container>'
            ),
            "OEBPS/content.opf": FRAME.encode("utf-8"),
            "OEBPS/ch1.xhtml": chapter_xml.encode("utf-8"),
        }
    )


def _minimal_docx(document_xml: str = DOCUMENT_XML) -> bytes:
    return _zip_bytes(
        {
            "[Content_Types].xml": (
                b'<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
                b'package/2006/content-types"/>'
            ),
            "word/document.xml": document_xml.encode("utf-8"),
        }
    )


# ---------------------------------------------------------------------------
# 1. Защищённый парсер действительно подключён
# ---------------------------------------------------------------------------

def test_defusedxml_used_for_parsing():
    """H6: разбор идёт через defusedxml, а не через голый ElementTree."""
    assert bc.DefusedXmlException is not None, (
        "defusedxml не установлен — разбор книг уязвим к XXE/бомбам"
    )
    # настоящий модуль defusedxml в sys.modules, а не stub-заглушка
    assert "defusedxml.ElementTree" in sys.modules
    # ET должен быть защищённым парсером
    assert bc.ET.__name__.endswith("defusedxml.ElementTree") or hasattr(
        bc.ET, "DefusedXmlException"
    ) or "defusedxml" in getattr(bc.ET, "__name__", ""), (
        f"book_converter использует незащищённый ET: {bc.ET!r}"
    )


# ---------------------------------------------------------------------------
# 2. XXE — внешняя сущность не должна раскрывать локальные файлы
# ---------------------------------------------------------------------------

XXE_FB2 = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<!DOCTYPE FictionBook SYSTEM "xxe.dtd" ['
    '<!ENTITY xxe SYSTEM "file:///c:/windows/win.ini">'
    ']>'
    "<FictionBook><body><section><p>&xxe;</p></section></body></FictionBook>"
)


def test_fb2_rejects_xxe():
    """Внешняя сущность запрещена: парсер падает EntitiesForbidden, а не читает файл."""
    with pytest.raises(ValueError) as exc:
        bc.convert_fb2_to_txt(XXE_FB2)
    cause = exc.value.__cause__
    assert isinstance(cause, bc.DefusedXmlException), (
        f"ожидался отказ defusedxml, получено: {type(cause).__name__}"
    )
    # имя сущности в тексте ошибки — это описание, а не прочитанное содержимое
    assert "[fonts]" not in str(exc.value)


def test_fb2_xxe_does_not_leak_local_file(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("СЕКРЕТ-НЕ-ДОЛЖЕН-УТЕЧЬ", encoding="utf-8")
    payload = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<!DOCTYPE FictionBook [<!ENTITY xxe SYSTEM "{secret.as_uri()}">]>'
        "<FictionBook><body><section><p>&xxe;</p></section></body></FictionBook>"
    )
    try:
        result = bc.convert_fb2_to_txt(payload)
    except Exception:
        return  # отказ — тоже корректное поведение
    assert "СЕКРЕТ-НЕ-ДОЛЖЕН-УТЕЧЬ" not in result


# ---------------------------------------------------------------------------
# 3. Billion laughs / quadratic blowup
# ---------------------------------------------------------------------------

BILLION_LAUGHS = (
    '<?xml version="1.0" encoding="utf-8"?>'
    "<!DOCTYPE FictionBook ["
    '<!ENTITY a "ха-ха-ха-ха-ха-ха-ха-ха-ха-ха">'
    '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">'
    '<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">'
    '<!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">'
    '<!ENTITY e "&d;&d;&d;&d;&d;&d;&d;&d;&d;&d;">'
    '<!ENTITY f "&e;&e;&e;&e;&e;&e;&e;&e;&e;&e;">'
    ']>'
    "<FictionBook><body><section><p>&f;</p></section></body></FictionBook>"
)


def test_fb2_rejects_billion_laughs():
    with pytest.raises((ValueError, bc.DefusedXmlException)):
        bc.convert_fb2_to_txt(BILLION_LAUGHS)


def test_epub_chapter_with_entity_bomb_is_contained():
    """Взорвавшийся XHTML-чанк не должен ронять конвертацию всей книги."""
    bomb = (
        '<?xml version="1.0" encoding="utf-8"?>'
        "<!DOCTYPE html ["
        '<!ENTITY a "0123456789">'
        '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">'
        '<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">'
        ']>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&c;</p></body></html>'
    )
    # не должно зависнуть/упасть с неконтролируемым исключением
    result = bc.convert_epub_to_txt(_minimal_epub(bomb))
    assert isinstance(result, str)
    assert len(result) < 1_000_000


# ---------------------------------------------------------------------------
# 4. Zip-бомба: лимиты на член архива, суммарный объём и коэффициент сжатия
# ---------------------------------------------------------------------------

def test_epub_member_size_limit():
    """Файл внутри архива больше MAX_ARCHIVE_MEMBER_BYTES — отказ до чтения."""
    big = b"\0" * (bc.MAX_ARCHIVE_MEMBER_BYTES + 1024)
    data = _stored_zip_bytes(
        {
            "mimetype": b"application/epub+zip",
            "OEBPS/content.opf": FRAME.encode("utf-8"),
            "OEBPS/ch1.xhtml": big,
        }
    )
    with pytest.raises(ValueError) as exc:
        bc.convert_epub_to_txt(data)
    assert "лимит" in str(exc.value).lower() or "МБ" in str(exc.value)


def test_compression_ratio_limit():
    """Классическая zip-бомба (много нулей) — отказ по коэффициенту сжатия."""
    entries = {"mimetype": b"application/epub+zip", "OEBPS/content.opf": FRAME.encode("utf-8")}
    # ~8 МБ нулей сжимаются в единицы килобайт — коэффициент сильно выше 200
    entries["OEBPS/bomb.xhtml"] = b"\0" * (8 * 1024 * 1024)
    data = _zip_bytes(entries)
    with pytest.raises(ValueError) as exc:
        bc.convert_epub_to_txt(data)
    message = str(exc.value).lower()
    assert "бомб" in message or "коэффициент" in message


def test_total_unpacked_limit(monkeypatch):
    """Суммарный распакованный объём больше MAX_UNPACKED_BYTES — отказ.

    Лимиты уменьшены, чтобы тест не выделял сотни мегабайт: логика та же,
    проверяется именно суммарный порог, а не поштучный.
    """
    monkeypatch.setattr(bc, "MAX_ARCHIVE_MEMBER_BYTES", 4096)
    monkeypatch.setattr(bc, "MAX_UNPACKED_BYTES", 32 * 1024)
    monkeypatch.setattr(bc, "MAX_COMPRESSION_RATIO", 10_000)
    entries = {"mimetype": b"application/epub+zip", "OEBPS/content.opf": FRAME.encode("utf-8")}
    for i in range(20):  # 20 * 4 КБ = 80 КБ > 32 КБ
        entries[f"OEBPS/p{i}.xhtml"] = b"x" * 4096
    with pytest.raises(ValueError) as exc:
        bc.convert_epub_to_txt(_stored_zip_bytes(entries))
    assert "объ" in str(exc.value).lower() or "МБ" in str(exc.value)


def test_docx_zip_bomb_rejected():
    entries = {
        "[Content_Types].xml": b"<Types/>",
        "word/document.xml": DOCUMENT_XML.encode("utf-8"),
        "word/media/bomb.bin": b"\0" * (8 * 1024 * 1024),
    }
    with pytest.raises(ValueError):
        bc.convert_docx_to_txt(_zip_bytes(entries))


def test_read_member_caps_actual_read(monkeypatch):
    """_read_member режет чтение по факту, даже если каталог архива врёт."""
    monkeypatch.setattr(bc, "MAX_ARCHIVE_MEMBER_BYTES", 1024)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.bin", b"\0" * 8192)
    buf.seek(0)
    with zipfile.ZipFile(buf) as zf:
        with pytest.raises(ValueError):
            bc._read_member(zf, "big.bin", "тест")


# ---------------------------------------------------------------------------
# 5. Лимит размера входного файла
# ---------------------------------------------------------------------------

def test_input_size_limit(tmp_path, monkeypatch):
    """read_book_text отказывается открывать файл больше MAX_INPUT_BYTES."""
    monkeypatch.setattr(bc, "MAX_INPUT_BYTES", 1024)
    fat = tmp_path / "big.txt"
    fat.write_bytes(b"a" * 2048)
    with pytest.raises(ValueError) as exc:
        bc.read_book_text(str(fat))
    assert "лимит" in str(exc.value).lower() or "МБ" in str(exc.value)


def test_input_size_limit_allows_normal_file(tmp_path):
    normal = tmp_path / "ok.txt"
    normal.write_text("Обычный текст книги.", encoding="utf-8")
    assert bc.read_book_text(str(normal)) == "Обычный текст книги."


# ---------------------------------------------------------------------------
# 6. Обычные книги конвертируются как раньше (регресс)
# ---------------------------------------------------------------------------

FB2_OK = """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <body>
    <section>
      <title><p>Глава первая</p></title>
      <p>Первый абзац.</p>
      <p>Второй абзац.</p>
    </section>
  </body>
</FictionBook>"""


def test_normal_fb2_still_converts():
    text = bc.convert_fb2_to_txt(FB2_OK)
    assert "Первый абзац." in text
    assert "Второй абзац." in text


def test_normal_epub_still_converts():
    text = bc.convert_epub_to_txt(_minimal_epub())
    assert "Первая строка." in text
    assert "Вторая строка." in text


def test_normal_docx_still_converts():
    text = bc.convert_docx_to_txt(_minimal_docx())
    assert "Абзац номер один." in text
    assert "Абзац номер два." in text


def test_normal_files_convert_from_disk(tmp_path):
    """read_book_text с реальными файлами всех трёх форматов."""
    fb2 = tmp_path / "book.fb2"
    fb2.write_text(FB2_OK, encoding="utf-8")
    epub = tmp_path / "book.epub"
    epub.write_bytes(_minimal_epub())
    docx = tmp_path / "book.docx"
    docx.write_bytes(_minimal_docx())

    assert "Первый абзац." in bc.read_book_text(str(fb2))
    assert "Первая строка." in bc.read_book_text(str(epub))
    assert "Абзац номер один." in bc.read_book_text(str(docx))


# ---------------------------------------------------------------------------
# 7. Битый XML не должен приводить к необработанному ParseError
# ---------------------------------------------------------------------------

def test_broken_fb2_raises_valueerror_not_parseerror():
    with pytest.raises(ValueError):
        bc.convert_fb2_to_txt("<FictionBook><body><p>не закрыт</body>")


def test_broken_docx_notes_do_not_crash():
    """Битый word/footnotes.xml не должен ломать конвертацию (ветка _extract_docx_notes)."""
    entries = {
        "[Content_Types].xml": b"<Types/>",
        "word/document.xml": DOCUMENT_XML.encode("utf-8"),
        "word/footnotes.xml": b"<w:footnotes><broken",
    }
    text = bc.convert_docx_to_txt(_zip_bytes(entries), footnote_mode="inline")
    assert "Абзац номер один." in text


def test_no_bare_et_parseerror_in_source():
    """H6: в коде не должно остаться `except ET.ParseError` — только _XML_PARSE_ERRORS."""
    source = open(bc.__file__, encoding="utf-8").read()
    assert "except ET.ParseError" not in source
