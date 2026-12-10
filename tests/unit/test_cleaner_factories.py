"""ตัวล้างชื่อสินค้ามี 3 แบบ และต้องสร้างผ่าน factory ใน fresh_implementations.py เท่านั้น

เดิม `ThaiTextProcessor(...)` ถูกสร้างเองกระจายอยู่ ~25 จุด ด้วยค่าตั้งที่ต่างกัน จนดูไม่ออกว่าตรงไหนใช้แบบไหน
และสองฝั่งของการเทียบใช้คนละแบบได้โดยไม่มีใครเห็น — factory ตั้งชื่อตามหน้าที่ให้เห็นชัด:
  create_standard_name_cleaner()     ค่าตั้งต้น: keyword, คำพ้อง, สแกนของซ้ำ, ฟีเจอร์ ML, re-embed
  create_import_name_cleaner()       import wizard: เก็บ x / : . - ที่เป็นขนาด/รหัส
  create_space_insensitive_cleaner() ลบช่องว่างทั้งหมด: กันชื่อชุดทดสอบหลุดไปเทรน + ข้อมูล fine-tune
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.core.fresh_implementations import (
    ThaiTextProcessor,
    create_import_name_cleaner,
    create_space_insensitive_cleaner,
    create_standard_name_cleaner,
)

ROOT = Path(__file__).resolve().parents[2]

SAMPLES = [
    "กระจกด้ามจับ 25*17CM #5114 IMM",
    "ยางยืดขาว 5/8 นิ้ว 1",
    "รถเก๋งบังคับวิทยุกล่อง 1:16 27-1985 MTY",
    "น.ส. 2 สี SP",
    '"กรรไกรด้าม 2 สี 6.5"" #DS-9006, DS605 #00"',
    "ถาด+ตะแกรง (ใหญ่)",
    "ถุงยูนิค๑๒×๒๐ 50%",
    "นํ้ายาล้างจาน  เก้าอี้ เตี้ย",
]


@pytest.mark.parametrize("raw", SAMPLES)
def test_standard_cleaner_matches_the_old_default(raw):
    assert create_standard_name_cleaner().process(raw) == ThaiTextProcessor(remove_all_spaces=False).process(raw)


@pytest.mark.parametrize("raw", SAMPLES)
def test_space_insensitive_cleaner_matches_the_old_no_space_setting(raw):
    assert create_space_insensitive_cleaner().process(raw) == ThaiTextProcessor(remove_all_spaces=True).process(raw)


def test_space_insensitive_cleaner_treats_spaced_and_unspaced_names_as_one():
    clean = create_space_insensitive_cleaner().process
    assert clean("ถาด 32cm") == clean("ถาด32cm")


@pytest.mark.parametrize("raw", SAMPLES)
def test_import_cleaner_keeps_its_agreed_setting(raw):
    expected = ThaiTextProcessor(remove_all_spaces=False, keep_identity_marks=True).process(raw)
    assert create_import_name_cleaner().process(raw) == expected


_DIRECT = re.compile(r"\bThaiTextProcessor\(|\bremove_all_spaces\s*=|\bkeep_identity_marks\s*=")


def test_no_code_builds_a_cleaner_by_hand():
    """ใช้ factory เท่านั้น — สร้างเองที่ไหนก็จะหลุดจากสามแบบที่ตั้งชื่อไว้"""
    offenders = []
    for folder in ("src", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.name == "fresh_implementations.py":
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if _DIRECT.search(code):
                    offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert offenders == [], "สร้าง ThaiTextProcessor เอง แทนที่จะใช้ factory:\n" + "\n".join(offenders)
