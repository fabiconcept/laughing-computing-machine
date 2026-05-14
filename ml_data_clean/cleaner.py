from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def report(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates": df.duplicated().sum(),
        "memory_mb": df.memory_usage(deep=True).sum() / 1024**2,
        "numeric_stats": df.describe(include=[np.number]).to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {},
    }


def drop_missing(df: pd.DataFrame, axis: int = 0, thresh: int | None = None) -> pd.DataFrame:
    return df.dropna(axis=axis, thresh=thresh)


def fill_missing(
    df: pd.DataFrame,
    strategy: str = "auto",
    fill_value: float | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.columns.tolist()

    for col in columns:
        if df[col].isnull().sum() == 0:
            continue

        numeric = pd.api.types.is_numeric_dtype(df[col])

        if fill_value is not None:
            df[col] = df[col].fillna(fill_value)
        elif strategy == "auto":
            if numeric and pd.api.types.is_any_real_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "")
        elif strategy in ("mean", "median") and numeric:
            fill_val = df[col].mean() if strategy == "mean" else df[col].median()
            df[col] = df[col].fillna(fill_val)
        elif strategy == "mode":
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "")
        elif strategy == "ffill":
            df[col] = df[col].ffill()
        elif strategy == "bfill":
            df[col] = df[col].bfill()
        elif strategy == "zero" and numeric:
            df[col] = df[col].fillna(0)
        else:
            if not numeric:
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "")
            else:
                raise ValueError(f"Cannot apply strategy '{strategy}' to column '{col}'")
    return df


def remove_duplicates(df: pd.DataFrame, subset: list[str] | None = None, keep: str = "first") -> pd.DataFrame:
    return df.drop_duplicates(subset=subset, keep=keep)


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    multiplier: float = 1.5,
) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    mask = pd.Series(True, index=df.index)
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        mask &= df[col].between(lower, upper)
    return df[mask]


def remove_outliers_zscore(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    threshold: float = 3.0,
) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    mask = pd.Series(True, index=df.index)
    for col in columns:
        col_z = np.abs(stats.zscore(df[col].dropna()))
        mask &= df[col].notna()
        valid_idx = df[col].dropna().index
        mask.loc[valid_idx] &= col_z < threshold
    return df[mask]


def infer_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            try:
                inferred = pd.to_datetime(df[col], infer_datetime_format=True)
                if inferred.notna().sum() > len(df) * 0.5:
                    df[col] = inferred
                    continue
            except (ValueError, TypeError):
                pass
            try:
                numeric = pd.to_numeric(df[col], errors="coerce")
                if numeric.notna().sum() > len(df) * 0.5:
                    df[col] = numeric
                    continue
            except (ValueError, TypeError):
                pass
    for col in df.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_float_dtype(df[col]):
            if (df[col].dropna() % 1 == 0).all():
                df[col] = df[col].astype("Int64")
    return df


def strip_whitespace(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in columns:
        if df[col].dtype in (object, "string"):
            df[col] = df[col].astype(str).str.strip().replace("nan", np.nan)
    return df


def standardize_dates(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    format: str | None = None,
) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include=["datetime64[ns]"]).columns.tolist()
    for col in columns:
        df[col] = pd.to_datetime(df[col], format=format)
    return df
