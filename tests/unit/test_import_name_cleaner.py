"""กฎทำความสะอาดชื่อสินค้าตอนนำเข้า ที่ตกลงกับเจ้าของเมื่อ 2026-12-10

เครื่องหมายบางตัวเป็นส่วนหนึ่งของตัวตนสินค้า (ขนาด อัตราส่วน รหัสรุ่น) ตัวทำความสะอาดเดิม
ลบทิ้งหมด เช่น `25*17CM` → `25 17cm` และ `1:16` → `1 16` ทำให้คนดูขั้นทำความสะอาดแล้วอ่านไม่ออก
ตัวที่ต้องเก็บ/ทิ้งตามรายการด้านล่าง วัดแล้วไม่ทำ accuracy จัดหมวดหรือการตรวจของซ้ำแย่ลง
(`.scratch/import-classify-path/agreed_cleaner_result.json`)
"""
from __future__ import annotations

import pytest

from src.core.fresh_implementations import ThaiTextProcessor, create_import_name_cleaner


@pytest.fixture(scope="module")
def clean():
    return create_import_name_cleaner().process


# --- เก็บไว้ -----------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("กระจกด้ามจับ 25*17CM", "กระจกด้ามจับ 25x17cm"),
    ("ถุงยูนิค12×20", "ถุงยูนิค12x20"),
    ("ไม้ 2X4", "ไม้ 2x4"),
    ("ไม้ 2 x 4", "ไม้ 2x4"),
])
def test_times_between_digits_is_unified_to_x(clean, raw, expected):
    assert clean(raw) == expected


def test_decimal_point_is_kept(clean):
    assert clean("กรรไกร 6.5 นิ้ว") == "กรรไกร 6.5 นิ้ว"


@pytest.mark.parametrize("raw, expected", [
    ("แชมพู 200 มล.", "แชมพู 200 มล."),
    ("น.ส. 2 สี SP", "น.ส. 2 สี sp"),
])
def test_dot_after_thai_char_is_kept(clean, raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("ยางยืดขาว 5/8 นิ้ว", "ยางยืดขาว 5/8 นิ้ว"),
    ("กะละมัง 9899/2", "กะละมัง 9899/2"),
    ("ลูกบิด B-7040/0", "ลูกบิด b-7040/0"),
    ("ท่อ 1/2", "ท่อ 1/2"),
])
def test_slash_between_digits_is_kept(clean, raw, expected):
    assert clean(raw) == expected


def test_colon_between_digits_is_kept(clean):
    assert clean("รถเก๋งบังคับวิทยุ 1:16") == "รถเก๋งบังคับวิทยุ 1:16"


@pytest.mark.parametrize("raw, expected", [
    ('ทีวี 32"', 'ทีวี 32"'),
    ('กรรไกร 6.5""', 'กรรไกร 6.5"'),
])
def test_inch_mark_after_digit_is_kept_and_doubled_quote_collapsed(clean, raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("กรรไกร DS-15111", "กรรไกร ds-15111"),
    ("รถบังคับ 27-1985 MTY", "รถบังคับ 27-1985 mty"),
])
def test_hyphen_inside_a_code_is_kept(clean, raw, expected):
    assert clean(raw) == expected


# --- ทิ้ง --------------------------------------------------------------------

def test_hash_is_dropped(clean):
    assert clean("กระจก #5114 IMM") == "กระจก 5114 imm"


def test_spaced_hyphen_is_dropped(clean):
    assert clean("ถาดเหล็ก - ใหญ่") == "ถาดเหล็ก ใหญ่"


def test_parentheses_are_dropped(clean):
    assert clean("ถาด (ใหญ่)") == "ถาด ใหญ่"


def test_slash_between_words_is_dropped(clean):
    assert clean("กล่อง/ที่เก็บของ") == "กล่อง ที่เก็บของ"


@pytest.mark.parametrize("raw, expected", [
    ("ถาด+ตะแกรง", "ถาด ตะแกรง"),
    ("แปรง, ไม้กวาด", "แปรง ไม้กวาด"),
    ("มีด&เขียง", "มีด เขียง"),
    ("ของเล่น…", "ของเล่น"),
    ("ลดราคา!", "ลดราคา"),
])
def test_plus_comma_ampersand_ellipsis_bang_are_dropped(clean, raw, expected):
    assert clean(raw) == expected


def test_quotes_wrapping_the_whole_name_are_dropped(clean):
    raw = '"กรรไกรด้าม 2 สี 6.5"" #DS-9006, DS605 #00"'
    assert clean(raw) == 'กรรไกรด้าม 2 สี 6.5" ds-9006 ds605 00'


# --- คุณสมบัติของตัวทำความสะอาด -----------------------------------------------

SAMPLES = [
    "กระจกด้ามจับ 25*17CM #5114 IMM",
    "ยางยืดขาว 5/8 นิ้ว 1",
    "รถเก๋งบังคับวิทยุกล่อง 1:16 27-1985 MTY",
    "น.ส. 2 สี SP",
    '"กรรไกรด้าม 2 สี 6.5"" #DS-9006, DS605 #00"',
    "ถาด+ตะแกรง (ใหญ่)",
    "ถุงยูนิค12×20",
]


@pytest.mark.parametrize("raw", SAMPLES)
def test_cleaning_twice_changes_nothing(clean, raw):
    """ชื่อที่ผ่าน /clean แล้วถูกล้างซ้ำในขั้นตรวจของซ้ำ ผลต้องเท่าเดิม"""
    once = clean(raw)
    assert clean(once) == once


def test_default_processor_is_unchanged():
    """ผู้เรียกอื่นอีกหลายสิบที่ (keyword rules, synonym, training) ต้องได้ผลเดิม"""
    assert ThaiTextProcessor(remove_all_spaces=False).process("กระจกด้ามจับ 25*17CM #5114 IMM") == "กระจกด้ามจับ 25 17cm 5114 imm"
    assert ThaiTextProcessor(remove_all_spaces=False).process("น.ส. 1:16") == "น ส 1 16"
