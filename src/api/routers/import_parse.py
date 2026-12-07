"""FastAPI router for parsing uploaded .xlsx spreadsheets safely."""
from __future__ import annotations

import io
import logging
from typing import Any, Dict, List
from zipfile import BadZipFile

from fastapi import APIRouter, File, HTTPException, UploadFile
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/import", tags=["Import"])

MAX_XLSX_BYTES = 10 * 1024 * 1024  # 10 MB
ZIP_MAGIC_HEADER = b"PK\x03\x04"


class SpreadsheetParseResponse(BaseModel):
    """Parsed spreadsheet payload matching frontend ParsedCSV structure."""

    headers: List[str]
    rows: List[Dict[str, str]]
    total_rows: int
    sheet_name: str


def _stringify_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value).strip()
    return str(value).strip()


def _normalize_headers(raw_header_row: tuple[Any, ...]) -> List[str]:
    cells = [_stringify_cell(cell) for cell in raw_header_row]
    while cells and cells[-1] == "":
        cells.pop()
    if not cells or all(c == "" for c in cells):
        return []

    seen: Dict[str, int] = {}
    headers: List[str] = []
    for idx, name in enumerate(cells):
        base = name or f"column_{idx + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        headers.append(base if count == 1 else f"{base}_{count}")
    return headers


def parse_xlsx_bytes(raw: bytes) -> SpreadsheetParseResponse:
    """Parse the first worksheet of an .xlsx file using openpyxl read_only mode."""
    wb = None
    try:
        wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        if not wb.sheetnames:
            raise HTTPException(status_code=400, detail="Spreadsheet contains no worksheets")

        sheet_name = wb.sheetnames[0]
        ws = wb[sheet_name]
        row_iter = ws.iter_rows(values_only=True)

        header_tuple = None
        for candidate in row_iter:
            if any(_stringify_cell(cell) != "" for cell in candidate):
                header_tuple = candidate
                break

        if header_tuple is None:
            raise HTTPException(status_code=400, detail="Spreadsheet has no header row")

        headers = _normalize_headers(header_tuple)
        if not headers:
            raise HTTPException(status_code=400, detail="Spreadsheet has no valid header columns")

        rows: List[Dict[str, str]] = []
        width = len(headers)
        for values in row_iter:
            row_cells = [_stringify_cell(values[i] if i < len(values) else None) for i in range(width)]
            if not any(row_cells):
                continue
            rows.append(dict(zip(headers, row_cells)))

        return SpreadsheetParseResponse(
            headers=headers,
            rows=rows,
            total_rows=len(rows),
            sheet_name=sheet_name,
        )
    except HTTPException:
        raise
    except (BadZipFile, InvalidFileException, EOFError, KeyError, ValueError) as exc:
        logger.warning("Invalid .xlsx upload rejected: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid or unreadable .xlsx workbook")
    finally:
        if wb is not None:
            wb.close()


@router.post("/parse-spreadsheet", response_model=SpreadsheetParseResponse)
async def parse_spreadsheet(file: UploadFile = File(...)):
    """Parse an uploaded .xlsx file (<= 10 MB) and return headers/rows from its first sheet."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Only .xlsx files are supported")

    try:
        raw = await file.read(MAX_XLSX_BYTES + 1)
    except Exception:
        logger.exception("Failed reading uploaded spreadsheet")
        raise HTTPException(status_code=500, detail="Failed to read uploaded file")
    finally:
        await file.close()

    if len(raw) > MAX_XLSX_BYTES:
        raise HTTPException(status_code=400, detail="File size exceeds 10 MB limit")

    if not raw.startswith(ZIP_MAGIC_HEADER):
        raise HTTPException(status_code=400, detail="Invalid .xlsx file header")

    try:
        return parse_xlsx_bytes(raw)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected error parsing uploaded .xlsx spreadsheet")
        raise HTTPException(status_code=500, detail="Failed to parse spreadsheet")
