from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from ml_data_clean import cleaner
from ml_data_clean.io import read_data, write_data

console = Console()


def _print_report(df, name="Dataset"):
    r = cleaner.report(df)
    console.print(f"\n[bold]{name} Report[/bold]")
    console.print(f"  Shape: {r['shape'][0]} rows x {r['shape'][1]} columns")
    console.print(f"  Duplicates: {r['duplicates']}")
    console.print(f"  Memory: {r['memory_mb']:.2f} MB")

    table = Table(title="Missing Values")
    table.add_column("Column", style="cyan")
    table.add_column("Missing", style="red")
    table.add_column("Missing %", style="yellow")

    has_missing = False
    for col, count in r["missing"].items():
        if count > 0:
            has_missing = True
            table.add_row(str(col), str(count), f"{r['missing_pct'][col]:.1f}%")
    if has_missing:
        console.print(table)
    else:
        console.print("  [green]No missing values[/green]")

    if r["numeric_stats"]:
        num_cols = list(r["numeric_stats"].keys())
        if len(num_cols) <= 5:
            console.print(f"  Numeric columns: {', '.join(num_cols)}")
        else:
            console.print(f"  Numeric columns: {', '.join(num_cols[:5])}, ... ({len(num_cols)} total)")
    return r


@click.group()
def cli():
    """ML Data Clean - A general-purpose data cleaning CLI."""


@cli.command()
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output file path")
@click.option("--drop-missing", is_flag=True, help="Drop rows with any missing values")
@click.option("--fill-strategy", type=click.Choice(["auto", "mean", "median", "mode", "ffill", "bfill", "zero"]), help="Missing value fill strategy")
@click.option("--fill-value", type=float, help="Custom fill value (overrides --fill-strategy)")
@click.option("--drop-duplicates", is_flag=True, help="Remove duplicate rows")
@click.option("--outlier-method", type=click.Choice(["iqr", "zscore"]), help="Outlier removal method")
@click.option("--outlier-multiplier", type=float, default=1.5, help="IQR multiplier (default: 1.5)")
@click.option("--outlier-threshold", type=float, default=3.0, help="Z-score threshold (default: 3.0)")
@click.option("--infer-types", is_flag=True, help="Auto-infer column data types")
@click.option("--strip-whitespace", is_flag=True, help="Strip whitespace from string columns")
@click.option("--report-only", is_flag=True, help="Just report stats, don't clean")
def clean(
    input,
    output,
    drop_missing,
    fill_strategy,
    fill_value,
    drop_duplicates,
    outlier_method,
    outlier_multiplier,
    outlier_threshold,
    infer_types,
    strip_whitespace,
    report_only,
):
    """Clean a dataset."""
    df = read_data(input)
    _print_report(df, "Original")

    if report_only:
        return

    steps = []

    if drop_missing:
        prev = df.shape[0]
        df = df.dropna()
        steps.append(f"Dropped {prev - df.shape[0]} rows with missing values")
        console.print(f"  [green]✓[/green] {steps[-1]}")

    if fill_strategy or fill_value is not None:
        prev_missing = df.isnull().sum().sum()
        strategy = fill_strategy or "auto"
        fill_desc = f"filled with custom value {fill_value}" if fill_value is not None else f"filled using '{strategy}'"
        df = cleaner.fill_missing(df, strategy=strategy, fill_value=fill_value)
        still_missing = df.isnull().sum().sum()
        filled = prev_missing - still_missing
        steps.append(f"Missing values: {filled} {fill_desc}")
        console.print(f"  [green]✓[/green] {steps[-1]}")

    if drop_duplicates:
        prev = df.shape[0]
        df = cleaner.remove_duplicates(df)
        steps.append(f"Removed {prev - df.shape[0]} duplicate rows")
        console.print(f"  [green]✓[/green] {steps[-1]}")

    if outlier_method == "iqr":
        prev = df.shape[0]
        df = cleaner.remove_outliers_iqr(df, multiplier=outlier_multiplier)
        steps.append(f"Removed {prev - df.shape[0]} outlier rows (IQR, multiplier={outlier_multiplier})")
        console.print(f"  [green]✓[/green] {steps[-1]}")
    elif outlier_method == "zscore":
        prev = df.shape[0]
        df = cleaner.remove_outliers_zscore(df, threshold=outlier_threshold)
        steps.append(f"Removed {prev - df.shape[0]} outlier rows (Z-score, threshold={outlier_threshold})")
        console.print(f"  [green]✓[/green] {steps[-1]}")

    if infer_types:
        df = cleaner.infer_types(df)
        steps.append("Inferred column data types")
        console.print(f"  [green]✓[/green] {steps[-1]}")

    if strip_whitespace:
        df = cleaner.strip_whitespace(df)
        steps.append("Stripped whitespace from string columns")
        console.print(f"  [green]✓[/green] {steps[-1]}")

    _print_report(df, "Cleaned")

    if output:
        write_data(df, output)
        console.print(f"\n[bold green]Saved to:[/bold green] {output}")
    else:
        out_path = Path(input)
        output_path = out_path.parent / f"{out_path.stem}_cleaned{out_path.suffix}"
        write_data(df, str(output_path))
        console.print(f"\n[bold green]Saved to:[/bold green] {output_path}")


@cli.command()
@click.argument("input", type=click.Path(exists=True))
@click.argument("columns", nargs=-1, required=True)
@click.option("--strategy", type=click.Choice(["mean", "median", "mode", "ffill", "bfill", "zero"]), default="median")
@click.option("--output", "-o", type=click.Path())
def fill(input, columns, strategy, output):
    """Fill missing values in specific columns."""
    df = read_data(input)
    col_list = list(columns)
    console.print(f"Filling [cyan]{', '.join(col_list)}[/cyan] with [yellow]{strategy}[/yellow]")
    before = df[col_list].isnull().sum().sum()
    df = cleaner.fill_missing(df, strategy=strategy, columns=col_list)
    after = df[col_list].isnull().sum().sum()
    console.print(f"  [green]Filled {before - after} missing values[/green]")
    out = output or str(Path(input).parent / f"{Path(input).stem}_filled{Path(input).suffix}")
    write_data(df, out)
    console.print(f"  Saved to: {out}")


@cli.command()
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path())
@click.option("--method", type=click.Choice(["iqr", "zscore"]), default="iqr")
@click.option("--multiplier", type=float, default=1.5)
@click.option("--threshold", type=float, default=3.0)
def outliers(input, output, method, multiplier, threshold):
    """Remove outliers from numeric columns."""
    df = read_data(input)
    prev = df.shape[0]
    if method == "iqr":
        df = cleaner.remove_outliers_iqr(df, multiplier=multiplier)
    else:
        df = cleaner.remove_outliers_zscore(df, threshold=threshold)
    removed = prev - df.shape[0]
    console.print(f"[green]Removed {removed} outlier rows ({method})[/green]")
    out = output or str(Path(input).parent / f"{Path(input).stem}_no_outliers{Path(input).suffix}")
    write_data(df, out)
    console.print(f"  Saved to: {out}")


@cli.command()
@click.argument("input", type=click.Path(exists=True))
def info(input):
    """Display dataset summary report."""
    df = read_data(input)
    _print_report(df, Path(input).name)


def main():
    cli()


if __name__ == "__main__":
    main()
