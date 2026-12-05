"""Step 0: cross-school grouping (on trainval only). Outputs the grouping table and stores school -> group -> fold in data/split_groups.csv.

    python3 src/experiments/cross_school/make_xschool_groups.py
Stop-loss (rules in the "Protocol" section of README.md): if after merging the largest group exceeds 40% of the trainval rows, or there are fewer than 5 groups -> print the reason and exit without writing a file.
If data/split_groups.csv already exists it is not regenerated: it is only recomputed and confirmed to be exactly identical to the file content.
Outputs (results/01_preprocessing/, aggregates only): xschool_groups.csv, xschool_folds.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from xschool import (GROUPS_PATH, MAX_GROUP_SHARE, MIN_GROUPS, assign_group_folds, build_groups,  # noqa: E402
                     load_trainval_with_org)


def main() -> None:
    tv = load_trainval_with_org()
    s2g = build_groups(tv)
    tv["grp"] = tv["school_id"].map(s2g)
    g = tv.groupby("grp").agg(schools=("school_id", "nunique"), students=("user_id", "nunique"), rows=("correct", "size"))
    n_stu, n_rows = tv["user_id"].nunique(), len(tv)
    big = g.sort_values("rows", ascending=False).iloc[0]
    share = big["rows"] / n_rows
    print(f"originally {tv['school_id'].nunique()} schools -> {len(g)} groups after merging ({int((g.schools > 1).sum())} groups contain several schools)")
    print(f"largest group: rows {big['rows']:,} ({100 * share:.1f}%), students {big['students']} ({100 * big['students'] / n_stu:.1f}%)")
    if share > MAX_GROUP_SHARE or len(g) < MIN_GROUPS:
        print(f"[stop-loss] share of the largest group {share:.1%} (limit {MAX_GROUP_SHARE:.0%}) or number of groups {len(g)} (lower limit {MIN_GROUPS}) -> stop and report, do not continue")
        sys.exit(1)

    gfold = assign_group_folds(tv, s2g)
    table = pd.DataFrame({"school_id": s2g.index, "group_id": s2g.to_numpy()})
    table["fold"] = table["group_id"].map(gfold).astype(int)
    if os.path.exists(GROUPS_PATH):
        old = pd.read_csv(GROUPS_PATH)
        assert old.equals(table), f"{GROUPS_PATH} already exists and differs from the recomputed result (not overwritten)"
        print(f"[ok] {GROUPS_PATH} already exists; its content is exactly identical to the recomputed one; not overwritten")
    else:
        table.to_csv(GROUPS_PATH, index=False)
        print(f"[ok] wrote {GROUPS_PATH} ({len(table)} schools -> {len(g)} groups -> 5 folds)")

    # ---- summary outputs
    def q(s):
        return dict(min=s.min(), p25=s.quantile(.25), median=s.median(), p75=s.quantile(.75), max=s.max())
    rows = [dict(item="schools (original)", value=tv["school_id"].nunique()), dict(item="groups (after merging)", value=len(g)),
            dict(item="groups containing several schools", value=int((g.schools > 1).sum())),
            dict(item="share of trainval rows in the largest group", value=share), dict(item="share of trainval students in the largest group", value=big["students"] / n_stu),
            dict(item="schools in the largest group", value=big["schools"])]
    rows += [dict(item=f"students_per_group_{k}", value=v) for k, v in q(g["students"]).items()]
    rows += [dict(item=f"rows_per_group_{k}", value=v) for k, v in q(g["rows"]).items()]
    pd.DataFrame(rows).to_csv("results/01_preprocessing/xschool_groups.csv", index=False)

    tv["xfold"] = tv["grp"].map(gfold)
    folds = tv.groupby("xfold").agg(groups=("grp", "nunique"), students=("user_id", "nunique"), rows=("correct", "size"),
                                    wrong_rate=("correct", lambda x: 1 - x.mean())).reset_index().rename(columns={"xfold": "fold"})
    folds["contains_largest_group"] = folds["fold"] == gfold[g["rows"].idxmax()]
    folds.to_csv("results/01_preprocessing/xschool_folds.csv", index=False)

    pd.set_option("display.width", 200)
    print("\ndistribution of students and rows per group (35 groups)")
    print(pd.DataFrame({"students": q(g["students"]), "rows": q(g["rows"])}).round(1).T.to_string())
    print("\neach fold (cross-school)")
    print(folds.round(3).to_string(index=False))
    print(f"ratio of rows of the largest fold / the smallest fold = {folds['rows'].max() / folds['rows'].min():.2f}")


if __name__ == "__main__":
    main()
