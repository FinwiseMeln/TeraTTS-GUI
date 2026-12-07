import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app'))
from text_normalizer import normalize_stress_marks, strip_stress_for_cloud
from book_converter import apply_user_dictionary

def test_manual_stress_unicode_and_cloud():
    assert normalize_stress_marks('за\u0301мок') == 'з+амок'
    assert strip_stress_for_cloud('з+амок') == 'замок'

def test_literal_dictionary_backslash():
    assert apply_user_dictionary('слово', [r'слово=путь\1']) == r'путь\1'
