import io, os, sys, threading, zipfile
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app'))
from book_converter import convert_epub_to_txt
from text_normalizer import expand_russian_constructs, strip_stress_for_cloud
import fish_tts, reformboss_tts

def test_epub_spine_entities_and_no_toc():
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w') as z:
        z.writestr('META-INF/container.xml','<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>')
        z.writestr('OEBPS/book.opf','<package xmlns="http://www.idpf.org/2007/opf"><manifest><item id="a" href="a.xhtml" media-type="application/xhtml+xml"/><item id="b" href="b.xhtml" media-type="application/xhtml+xml"/><item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="b"/><itemref idref="nav"/><itemref idref="a"/></spine></package>')
        z.writestr('OEBPS/a.xhtml','<html><body><p>Вторая&nbsp;глава</p></body></html>')
        z.writestr('OEBPS/b.xhtml','<html><body><p>Первая &mdash; глава</p></body></html>')
        z.writestr('OEBPS/nav.xhtml','<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><p>ОГЛАВЛЕНИЕ</p></nav></body></html>')
    result=convert_epub_to_txt(f.getvalue())
    assert result.index('Первая')<result.index('Вторая')
    assert 'ОГЛАВЛЕНИЕ' not in result and 'mdash' not in result and 'nbsp' not in result

def test_russian_dates_and_manual_stress():
    s=expand_russian_constructs('В 2026 году, 27.11.2026, в 14:30.')
    assert 'двадцать шестом году' in s and 'ноября' in s and 'четырнадцать тридцать' in s
    assert strip_stress_for_cloud('з+амок и 2+2')=='замок и 2+2'

def test_cancel_before_concurrency_slot():
    event=threading.Event();event.set()
    with pytest.raises(RuntimeError):
        with fish_tts.ConcurrencyLimiter(1).slot(event):
            pass
    with pytest.raises(RuntimeError):
        reformboss_tts.ConcurrencyLimiter(1).acquire(event)
