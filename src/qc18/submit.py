"""Ranking CSVs: one per dataset, one column `file`, ROI by ROI, best first."""
import pandas as pd


def write_ranking(df, score, path):
    ranked = df.sort_values(["roi", score], ascending=[True, False])
    ranked[["file"]].to_csv(path, index=False)
    check_ranking(path, df)
    return ranked


def check_ranking(path, candidates):
    got = pd.read_csv(path)
    assert list(got.columns) == ["file"], "CSV must have exactly one column, 'file'"
    assert got["file"].is_unique, "a candidate appears more than once"
    missing = set(candidates["file"]) - set(got["file"])
    extra = set(got["file"]) - set(candidates["file"])
    assert not missing and not extra, f"missing {len(missing)}, unexpected {len(extra)}"
    print(f"{path}: {len(got)} candidates, {candidates['roi'].nunique()} ROIs, OK")
