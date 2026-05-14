from pathlib import Path
import pandas as pd


SUPPORTED_FORMATS = {".csv", ".tsv", ".json", ".parquet", ".feather", ".xlsx", ".dta"}


def read_data(path: str, **kwargs) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path, **kwargs)
    elif ext == ".tsv":
        return pd.read_csv(path, sep="\t", **kwargs)
    elif ext == ".json":
        return pd.read_json(path, **kwargs)
    elif ext == ".parquet":
        return pd.read_parquet(path, **kwargs)
    elif ext == ".feather":
        return pd.read_feather(path, **kwargs)
    elif ext == ".xlsx":
        return pd.read_excel(path, **kwargs)
    elif ext == ".dta":
        return pd.read_stata(path, **kwargs)
    else:
        raise ValueError(
            f"Unsupported format '{ext}'. Supported: {SUPPORTED_FORMATS}"
        )


def write_data(df: pd.DataFrame, path: str, **kwargs) -> None:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        df.to_csv(path, index=False, **kwargs)
    elif ext == ".tsv":
        df.to_csv(path, sep="\t", index=False, **kwargs)
    elif ext == ".json":
        df.to_json(path, orient="records", **kwargs)
    elif ext == ".parquet":
        df.to_parquet(path, index=False, **kwargs)
    elif ext == ".feather":
        df.to_feather(path, **kwargs)
    elif ext == ".xlsx":
        df.to_excel(path, index=False, **kwargs)
    elif ext == ".dta":
        df.to_stata(path, **kwargs)
    else:
        raise ValueError(f"Unsupported format '{ext}'")
