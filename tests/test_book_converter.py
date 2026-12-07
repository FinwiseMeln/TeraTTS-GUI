import io
import os
import sys
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from book_converter import (
    apply_user_dictionary,
    convert_docx_to_txt,
    convert_epub_to_txt,
    convert_fb2_to_txt,
    read_book_text,
)


def _make_epub_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "OEBPS/toc.ncx",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ncx><navMap><navPoint><content src="ch1.xhtml"/></navPoint></navMap></ncx>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<body>'
            '<p>Текст со сноской<sup><a epub:type="noteref" href="#fn1">1</a></sup> здесь.</p>'
            '<aside epub:type="footnote" id="fn1"><p>Пояснение. <a epub:type="backlink" href="#r1">↩</a></p></aside>'
            '</body></html>',
        )
    return buf.getvalue()


def _make_docx_bytes() -> bytes:
    buf = io.BytesIO()
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<w:document xmlns:w="{ns}"><w:body>'
            f'<w:p><w:r><w:t>Слово</w:t></w:r>'
            f'<w:r><w:footnoteReference w:id="1"/></w:r>'
            f'<w:r><w:t> и конец</w:t></w:r>'
            f'<w:r><w:endnoteReference w:id="2"/></w:r>'
            f'<w:r><w:t>.</w:t></w:r></w:p>'
            f'</w:body></w:document>',
        )
        zf.writestr(
            "word/footnotes.xml",
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<w:footnotes xmlns:w="{ns}">'
            f'<w:footnote w:type="separator" w:id="-1"><w:p/></w:footnote>'
            f'<w:footnote w:id="1"><w:p><w:r><w:t>Нижняя сноска.</w:t></w:r></w:p></w:footnote>'
            f'</w:footnotes>',
        )
        zf.writestr(
            "word/endnotes.xml",
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<w:endnotes xmlns:w="{ns}">'
            f'<w:endnote w:id="2"><w:p><w:r><w:t>Концевая.</w:t></w:r></w:p></w:endnote>'
            f'</w:endnotes>',
        )
    return buf.getvalue()


def test_fb2_footnotes():
    fb2 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<FictionBook xmlns:l="http://www.w3.org/1999/xlink">'
        '<body><section><p>Он вошёл<sup><a l:href="#n1" type="note">[1]</a></sup> в дом.</p></section></body>'
        '<body name="notes"><section id="n1"><title><p>1</p></title><p>Старый дом.</p></section></body>'
        '</FictionBook>'
    )
    assert convert_fb2_to_txt(fb2, "ignore") == "Он вошёл в дом."
    assert convert_fb2_to_txt(fb2, "inline") == "Он вошёл (Старый дом.) в дом."
    assert convert_fb2_to_txt(fb2, "keep") == "Он вошёл[1] в дом."


def test_epub_footnotes():
    epub = _make_epub_bytes()
    assert convert_epub_to_txt(epub, "ignore") == "Текст со сноской здесь."
    assert convert_epub_to_txt(epub, "inline") == "Текст со сноской (Пояснение.) здесь."
    keep_res = convert_epub_to_txt(epub, "keep")
    assert "Пояснение." in keep_res


def test_docx_footnotes():
    docx = _make_docx_bytes()
    assert convert_docx_to_txt(docx, "ignore") == "Слово и конец."
    assert convert_docx_to_txt(docx, "inline") == "Слово (Нижняя сноска.) и конец (Концевая.)."


def test_read_book_text_tmp(tmp_path):
    fb2_file = tmp_path / "book.fb2"
    fb2_file.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><FictionBook><body><p>Привет!</p></body></FictionBook>',
        encoding="utf-8",
    )
    assert read_book_text(str(fb2_file)) == "Привет!"


def test_user_dictionary_rules():
    text = "ГГ вошёл в замок и увидел Замок. Тест123."
    rules = [
        "# comment",
        "ГГ=главный герой",
        '"Замок"="За+мок"',
        "замок=замо+к",
    ]
    out = apply_user_dictionary(text, rules)
    assert out == "главный герой вошёл в замо+к и увидел За+мок. Тест123."
