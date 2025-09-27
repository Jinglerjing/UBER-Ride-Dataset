# eda_suite.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union
import io
import numpy as np
import pandas as pd

# ---------- loaders ----------

def _read_any(source: Union[str, "Path", pd.DataFrame],
              read_kwargs: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Read a tabular file into a DataFrame. Supports CSV, Parquet, and Excel by extension.
    If `source` is already a DataFrame, return a copy.
    """
    read_kwargs = dict(read_kwargs or {})

    # Be defensive about dtype_backend
    db = read_kwargs.get("dtype_backend")
    if db:
        if db == "numpy":
            read_kwargs["dtype_backend"] = "numpy_nullable"
        elif db not in ("numpy_nullable", "pyarrow"):
            read_kwargs["dtype_backend"] = "numpy_nullable"
        elif db == "pyarrow":
            try:
                import pyarrow  # noqa: F401
            except Exception:
                read_kwargs["dtype_backend"] = "numpy_nullable"

    if isinstance(source, pd.DataFrame):
        return source.copy()

    p = Path(str(source))
    ext = p.suffix.lower()
    if ext in {".csv", ".txt"}:
        return pd.read_csv(p, **read_kwargs)
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(p, **read_kwargs)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(p, **read_kwargs)

    # Fallback: try CSV
    return pd.read_csv(p, **read_kwargs)

# ---------- printers ----------

def print_general_info(df: pd.DataFrame) -> Dict[str, Any]:
    """Print shape, df.info(), and df.describe(); return them for reuse."""
    print("--- General Information ---")
    print(f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns.\n")

    buf = io.StringIO()
    df.info(buf=buf)
    info_str = buf.getvalue()
    print("DataFrame Info:")
    print(info_str)

    print("\n--- Descriptive Statistics for Numerical Columns ---")
    desc = df.describe()
    print(desc)

    return {"shape": df.shape, "info": info_str, "describe": desc}

def print_value_counts(df: pd.DataFrame, top_n: int = 10) -> Dict[str, pd.Series]:
    """Print top-N value counts per column; return dict of column->Series."""
    print(f"\n--- Value Counts for Top {top_n} Most Frequent Values in Each Column ---")
    out: Dict[str, pd.Series] = {}
    for col in df.columns:
        print(f"\n--- {col} ---")
        vc = df[col].value_counts(dropna=False).head(top_n)
        print(vc)
        out[col] = vc
    return out

def print_missing_data(df: pd.DataFrame,
                       head_n: int = 10,
                       nearly_empty_allow_non_null: Optional[int] = None,
                       drop_all_missing: bool = False) -> Dict[str, Any]:
    """
    Normalize empty strings -> NaN; report fully-missing rows and (optionally) nearly-empty rows.
    Optionally drop fully-missing rows before returning df.
    """
    print("\n--- Normalise empty strings to NaN (so 'all-missing' detection is accurate) ---")
    df2 = df.replace(r"^\s*$", np.nan, regex=True)

    print("\n--- Identify rows that are completely missing across ALL columns ---")
    all_missing_mask = df2.isna().all(axis=1)
    n_all_missing = int(all_missing_mask.sum())
    pct_all_missing = (n_all_missing / max(1, len(df2))) * 100.0
    print(f"Rows with all values missing: {n_all_missing} ({pct_all_missing:.2f}%)")

    if n_all_missing > 0:
        print("\nIndices of first few fully-missing rows:")
        idx_list = df2.index[all_missing_mask].to_series().head(head_n).to_list()
        print(idx_list)
        print("\nPreview (expect all NaN):")
        print(df2.loc[all_missing_mask].head(head_n))

    nearly_empty_mask = None
    nearly_empty_df = None
    if nearly_empty_allow_non_null is not None:
        non_null_counts = df2.notna().sum(axis=1)
        nearly_empty_mask = non_null_counts <= nearly_empty_allow_non_null
        n_nearly = int(nearly_empty_mask.sum())
        pct_nearly = (n_nearly / max(1, len(df2))) * 100.0
        print(f"\nRows with ≤ {nearly_empty_allow_non_null} non-null values: {n_nearly} ({pct_nearly:.2f}%)")
        if n_nearly > 0:
            print(f"First {min(head_n, n_nearly)} nearly-empty rows (preview):")
            nearly_empty_df = df2.loc[nearly_empty_mask].head(head_n)
            print(nearly_empty_df)
        else:
            nearly_empty_df = df2.loc[[]]

    df_out = df2
    if drop_all_missing and n_all_missing > 0:
        df_out = df2.loc[~all_missing_mask].copy()
        print(f"\nAfter dropping fully-missing rows: {df_out.shape[0]} rows, {df_out.shape[1]} columns")

    return {
        "df": df_out,
        "all_missing_mask": all_missing_mask,
        "nearly_empty_mask": nearly_empty_mask,
        "nearly_empty_df": nearly_empty_df,
        "summary": {
            "total_rows": len(df2),
            "fully_missing_rows": n_all_missing,
            "fully_missing_pct": pct_all_missing,
            "nearly_empty_allow_non_null": nearly_empty_allow_non_null,
        },
    }

# ---------- one-shot wrapper ----------

def run_basic_eda(
    source: Union[str, "Path", pd.DataFrame],
    top_n: int = 10,
    head_n: int = 10,
    nearly_empty_allow_non_null: Optional[int] = None,
    drop_all_missing: bool = False,
    read_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Load (or accept) a DataFrame and print:
      1) General Info
      2) Value Counts (top N)
      3) Missing Data (fully-missing & optional nearly-empty)
    Returns key outputs for programmatic use.
    """
    df = _read_any(source, read_kwargs=read_kwargs)

    general = print_general_info(df)
    value_counts = print_value_counts(df, top_n=top_n)
    missing = print_missing_data(
        df,
        head_n=head_n,
        nearly_empty_allow_non_null=nearly_empty_allow_non_null,
        drop_all_missing=drop_all_missing,
    )

    return {
        "df": missing["df"],  # normalized (and possibly cleaned) df
        "general": general,
        "value_counts": value_counts,
        "missing": missing["summary"],
        "all_missing_mask": missing["all_missing_mask"],
        "nearly_empty_mask": missing["nearly_empty_mask"],
        "nearly_empty_df": missing["nearly_empty_df"],
    }
