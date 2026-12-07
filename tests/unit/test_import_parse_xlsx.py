"""TDD tests for POST /api/v1/import/parse-spreadsheet (.xlsx parser)."""
from __future__ import annotations

import io
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openpyxl import Workbook

from src.api.routers import import_parse


def _make_xlsx_bytes(rows: list[list[object]], sheet_title: str = "Products") -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_title
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(import_parse.router)
    return TestClient(app)


def test_parse_valid_xlsx_returns_parsed_spreadsheet_shape():
    content = _make_xlsx_bytes(
        [
            ["รายการ", "ราคาขาย", "cost", "Barcode", "หน่วยนับ"],
            ["ถังปูน 15 สี BP", 139.0, 83.5, 8859411901435, "โหล"],
            ["กะละมัง 549 สี", 49, 28, None, "ชิ้น"],
            [None, None, None, None, None],  # blank row should be skipped
        ],
        sheet_title="สินค้าใหม่",
    )
    client = _client()
    res = client.post(
        "/api/v1/import/parse-spreadsheet",
        files={"file": ("products.xlsx", content, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["headers"] == ["รายการ", "ราคาขาย", "cost", "Barcode", "หน่วยนับ"]
    assert body["sheet_name"] == "สินค้าใหม่"
    assert body["total_rows"] == 2
    assert len(body["rows"]) == 2
    assert body["rows"][0] == {
        "รายการ": "ถังปูน 15 สี BP",
        "ราคาขาย": "139",
        "cost": "83.5",
        "Barcode": "8859411901435",
        "หน่วยนับ": "โหล",
    }
    assert body["rows"][1]["Barcode"] == ""


def test_rejects_non_xlsx_extension():
    client = _client()
    res = client.post(
        "/api/v1/import/parse-spreadsheet",
        files={"file": ("products.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert res.status_code == 400


def test_rejects_invalid_magic_bytes_even_with_xlsx_extension():
    client = _client()
    res = client.post(
        "/api/v1/import/parse-spreadsheet",
        files={"file": ("fake.xlsx", b"not-a-zip-file", "application/octet-stream")},
    )
    assert res.status_code == 400


def test_rejects_file_exceeding_10mb_limit():
    client = _client()
    oversized = b"PK\x03\x04" + (b"\x00" * (10 * 1024 * 1024 + 10))
    res = client.post(
        "/api/v1/import/parse-spreadsheet",
        files={"file": ("huge.xlsx", oversized, "application/octet-stream")},
    )
    assert res.status_code == 400


def test_rejects_empty_xlsx_sheet():
    content = _make_xlsx_bytes([], sheet_title="Empty")
    client = _client()
    res = client.post(
        "/api/v1/import/parse-spreadsheet",
        files={"file": ("empty.xlsx", content, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert res.status_code == 400
