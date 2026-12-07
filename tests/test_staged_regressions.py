import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app'))
from text_normalizer import normalize_stress_marks, strip_stress_for_cloud
from teratts_gui import chunk_text_cloud_merged

def test_manual_stress_unicode_and_cloud():
    assert normalize_stress_marks('за\u0301мок') == 'з+амок'
    assert strip_stress_for_cloud('з+амок') == 'замок'

def test_long_paragraph_boundary_flags():
    chunks = chunk_text_cloud_merged(' '.join(['Слово'] * 100), 80)
    assert len(chunks) > 1
    assert all(len(x['text']) <= 80 for x in chunks)
    assert all(not x['is_last'] for x in chunks[:-1])
    assert chunks[-1]['is_last']
