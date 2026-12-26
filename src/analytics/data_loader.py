"""Safe CSV and Excel file loader with validation, encoding detection, and sheet inspection."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


@dataclass
class LoadedDataset:
    df: pd.DataFrame
    name: str
    filename: str
    file_size_bytes: int
    sheet_name: str | None = None
    available_sheets: list[str] | None = None
    encoding_used: str = "utf-8"


def is_text_series(series: pd.Series) -> bool:
    """Pandas 2.x & 3.x safe helper to identify string/object text columns."""
    dtype = series.dtype
    return bool(
        pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


def get_excel_sheets(source: bytes | io.BytesIO | str | Path) -> list[str]:
    if isinstance(source, bytes):
        buf = io.BytesIO(source)
        xl = pd.ExcelFile(buf)
        return list(xl.sheet_names)
    xl = pd.ExcelFile(source)
    return list(xl.sheet_names)


def validate_upload(filename: str, size_bytes: int, max_mb: int = 50) -> tuple[bool, str]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return False, f"Unsupported file type '{ext}'. Upload CSV, XLSX, or XLS."
    max_bytes = max_mb * 1024 * 1024
    if size_bytes <= 0:
        return False, "Uploaded file appears to be empty."
    if size_bytes > max_bytes:
        return False, f"File exceeds the {max_mb} MB limit ({size_bytes / (1024 * 1024):.1f} MB)."
    return True, "OK"


def load_csv_bytes(data: bytes, delimiter: str | None = None) -> tuple[pd.DataFrame, str]:
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            kwargs: dict[str, object] = {"encoding": enc, "low_memory": False}
            if delimiter:
                kwargs["sep"] = delimiter
            df = pd.read_csv(io.BytesIO(data), **kwargs)
            return df, enc
        except Exception as exc:
            last_err = exc
    raise ValueError(f"Could not parse CSV file: {last_err}")


def _post_load_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Drop completely empty unnamed columns/rows and trim column whitespace."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    out = out.dropna(how="all")
    empty_unnamed = [
        c for c in out.columns if c.lower().startswith("unnamed:") and out[c].isna().all()
    ]
    if empty_unnamed:
        out = out.drop(columns=empty_unnamed)
    # Try safe numeric & datetime inference for text columns only when strongly typed
    for col in out.columns:
        if is_text_series(out[col]) and not isinstance(out[col].dtype, pd.CategoricalDtype):
            non_null = out[col].dropna()
            if len(non_null) == 0:
                continue
            sample = non_null.astype(str).str.strip()
            # Detect clear date strings (avoid converting numeric IDs into timestamps)
            if any(k in col.lower() for k in ("date", "time", "month", "timestamp", "created", "order_dt")):
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.8:
                    out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
    return out.reset_index(drop=True)


def load_dataset_from_bytes(
    data: bytes,
    filename: str,
    sheet_name: str | None = None,
    max_mb: int = 50,
) -> LoadedDataset:
    ok, msg = validate_upload(filename, len(data), max_mb=max_mb)
    if not ok:
        raise ValueError(msg)

    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").title()

    if ext == ".csv":
        df, enc = load_csv_bytes(data)
        return LoadedDataset(
            df=_post_load_normalize(df),
            name=stem,
            filename=filename,
            file_size_bytes=len(data),
            encoding_used=enc,
        )

    sheets = get_excel_sheets(data)
    chosen = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
    df = pd.read_excel(io.BytesIO(data), sheet_name=chosen)
    return LoadedDataset(
        df=_post_load_normalize(df),
        name=f"{stem} ({chosen})" if len(sheets) > 1 else stem,
        filename=filename,
        file_size_bytes=len(data),
        sheet_name=chosen,
        available_sheets=sheets,
    )


def load_dataset_from_path(path: str | Path, sheet_name: str | None = None) -> LoadedDataset:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    return load_dataset_from_bytes(p.read_bytes(), p.name, sheet_name=sheet_name)
