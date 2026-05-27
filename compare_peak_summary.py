#!/usr/bin/env python3
"""Compare peak_summary CSVs: diff rows present in both files; same values -> 0."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY_COL_COUNT = 3
JOIN_KEYS = ("cmd_path", "cmd_sweep_0")
DIFF_COLS = ("fit_x", "fit_y", "dac_y_at_max_cross", "dac_x_at_max_cross")
DIFF_DECIMALS = 1


def _valid_keys(df: pd.DataFrame, key_cols: list[str]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col in key_cols:
        s = df[col]
        mask &= s.notna()
        mask &= s.astype(str).str.strip().ne("")
        mask &= s.astype(str).str.lower().ne("nan")
    return mask


def peak_diff(file_a: Path, file_b: Path) -> pd.DataFrame:
    df_a = pd.read_csv(file_a)
    df_b = pd.read_csv(file_b)

    if list(df_a.columns) != list(df_b.columns):
        raise ValueError("Column names differ between the two files.")

    out_key_cols = list(df_a.columns[:KEY_COL_COUNT])
    join_keys = list(JOIN_KEYS)
    missing = [c for c in DIFF_COLS if c not in df_a.columns]
    if missing:
        raise ValueError(f"Missing diff columns: {missing}")

    valid_a = _valid_keys(df_a, join_keys)
    valid_b = _valid_keys(df_b, join_keys)
    if (~valid_a).any():
        print(f"Skipped {(~valid_a).sum()} rows in file_a with incomplete join keys")
    if (~valid_b).any():
        print(f"Skipped {(~valid_b).sum()} rows in file_b with incomplete join keys")
    df_a = df_a.loc[valid_a].copy()
    df_b = df_b.loc[valid_b].copy()

    dup_a = df_a.duplicated(subset=join_keys, keep=False)
    dup_b = df_b.duplicated(subset=join_keys, keep=False)
    if dup_a.any() or dup_b.any():
        raise ValueError(
            "Duplicate join keys found; resolve duplicates before diffing. "
            f"file_a={dup_a.sum()}, file_b={dup_b.sum()}"
        )

    merged = df_a.merge(df_b, on=join_keys, how="inner", suffixes=("_a", "_b"))
    only_a = len(df_a) - len(merged)
    only_b = len(df_b) - len(merged)

    out = merged[[f"{c}_a" if c not in join_keys else c for c in out_key_cols]].copy()
    out.columns = out_key_cols

    diff = pd.DataFrame(
        {
            col: (merged[f"{col}_a"].astype(float) - merged[f"{col}_b"].astype(float)).abs()
            for col in DIFF_COLS
        }
    ).round(DIFF_DECIMALS)
    diff = diff.fillna(0.0)

    same3 = (merged["cmd_sweep_1_a"] == merged["cmd_sweep_1_b"]).sum()
    print(f"Matched ({' + '.join(join_keys)}): {len(out)} rows")
    print(f"  of which all 3 instruction columns identical: {same3}")
    print(f"Only in file_a: {only_a} rows (excluded)")
    print(f"Only in file_b: {only_b} rows (excluded)")

    return pd.concat([out, diff], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Peak summary diff: |file_a - file_b|.")
    parser.add_argument("file_a", type=Path)
    parser.add_argument("file_b", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()

    result = peak_diff(args.file_a, args.file_b)

    out_path = args.output
    if out_path is None:
        stem_a = args.file_a.stem.replace("_peak_summary", "")
        stem_b = args.file_b.stem.replace("_peak_summary", "")
        out_path = args.file_a.parent / f"{stem_a}_vs_{stem_b}_peak_diff.csv"

    result.to_csv(out_path, index=False, float_format=f"%.{DIFF_DECIMALS}f")
    print(f"Wrote -> {out_path}")


if __name__ == "__main__":
    main()
