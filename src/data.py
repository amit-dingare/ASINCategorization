"""Data loading and train/val/test splitting."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from config import resolve


def load_data(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    path = resolve(d["path"])
    if d["format"] == "csv":
        df = pd.read_csv(path)
    elif d["format"] == "parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"unsupported format {d['format']}")
    ts = d.get("timestamp_col")
    if ts:
        df[ts] = pd.to_datetime(df[ts])
    for c in (d["title_col"], d["desc_col"]):
        df[c] = df[c].fillna("").astype(str)
    return df


def duplicate_groups(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Group id per row: rows sharing a description (relistings) share a group.

    Used so that one product can never sit in both train and test.
    """
    desc_col = cfg["data"].get("desc_col")
    if desc_col and desc_col in df:
        return df.groupby(desc_col, sort=False).ngroup()
    return pd.Series(range(len(df)), index=df.index)


def make_splits(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Time split if a timestamp exists (spam trends drift), else stratified random split.

    Splits whole duplicate groups (see `duplicate_groups`); a group's date is its earliest row.
    Returns a Series of 'train' / 'val' / 'test' aligned with df.index, and saves it.
    """
    d, s = cfg["data"], cfg["split"]
    ts = d.get("timestamp_col")
    groups = duplicate_groups(df, cfg)
    split = pd.Series("train", index=df.index)
    if ts and ts in df:
        g_date = df[ts].groupby(groups).min().sort_values(kind="mergesort")
        g_size = groups.value_counts().reindex(g_date.index)
        cum = g_size.cumsum()
        n = len(df)
        test_g = cum.index[cum > n * (1 - s["test_frac"])]
        val_g = cum.index[(cum > n * (1 - s["test_frac"] - s["val_frac"])) & ~cum.index.isin(test_g)]
        split[groups.isin(val_g)] = "val"
        split[groups.isin(test_g)] = "test"
    else:
        g_label = df[d["label_col"]].groupby(groups).first()
        rest, test = train_test_split(
            g_label.index, test_size=s["test_frac"], stratify=g_label, random_state=cfg["seed"]
        )
        val_rel = s["val_frac"] / (1 - s["test_frac"])
        _, val = train_test_split(
            rest, test_size=val_rel, stratify=g_label.loc[rest], random_state=cfg["seed"]
        )
        split[groups.isin(val)] = "val"
        split[groups.isin(test)] = "test"
    out = pd.DataFrame({d["id_col"]: df[d["id_col"]], "split": split})
    out.to_csv(resolve(s["splits_path"]), index=False)
    return split


def load_split(df: pd.DataFrame, cfg: dict, which: tuple[str, ...]) -> pd.DataFrame:
    """Return only the requested splits. The test split must only be requested at final eval."""
    d = cfg["data"]
    path = resolve(cfg["split"]["splits_path"])
    if path.exists():
        sp = pd.read_csv(path).set_index(d["id_col"])["split"]
        split = df[d["id_col"]].map(sp)
        if split.isna().any():
            split = make_splits(df, cfg)
    else:
        split = make_splits(df, cfg)
    return df.loc[split.isin(which)].assign(split=split[split.isin(which)])
