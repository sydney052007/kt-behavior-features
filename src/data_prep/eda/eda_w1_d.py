"""W1 EDA (D): duplicated rows of the original version, original vs corrected comparison, source of the opportunity gap, scaffolding order (clean version). Aggregates only."""
import pandas as pd, numpy as np
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
o_all = pd.read_csv("data/raw/original.csv", low_memory=False)
print("== 0. Whole original file ==", o_all.shape)
print("order_id missing:", o_all.order_id.isna().sum(), "| user_id missing:", o_all.user_id.isna().sum(),
      "| completely blank rows:", o_all.isna().all(axis=1).sum())
print("order_id duplicate rows (counting from the 2nd occurrence):", o_all.order_id.duplicated().sum(), "| fully identical rows:", o_all.duplicated().sum())
print("unique order_id values:", o_all.order_id.nunique(), "(unique order_id count on the official page = 346,860)")
print("does the order_id of the last row duplicate other rows:", bool(o_all.order_id.duplicated(keep=False).iloc[-1]),
      "| row 1:", bool(o_all.order_id.duplicated(keep=False).iloc[0]))

o = pd.read_csv("data/interim/original_s47_311.csv", low_memory=False)
c = pd.read_csv("data/interim/corrected_s47_311.csv", low_memory=False)
c["skill_id"] = c["skill_id"].astype(str)
o["skill_id"] = o["skill_id"].astype(int).astype(str)
print("\n== 1. Duplicates of 47+311 in the original version ==")
for k in ("47", "311"):
    s = o[o.skill_id == k]
    sz = s.groupby("order_id").size()
    print(f"skill {k}: original {len(s):,} rows, unique order_id {s.order_id.nunique():,}, extra duplicated rows {len(s)-s.order_id.nunique():,}, "
          f"duplicate group size distribution {sz.value_counts().sort_index().to_dict()}; fully identical rows {s.duplicated().sum():,}")
oo = o[o.original == 1]
for k in ("47", "311"):
    s = oo[oo.skill_id == k]
    print(f"  original==1: {k}: {len(s):,} rows, unique order_id {s.order_id.nunique():,}")
# which columns differ within the duplicate groups
dup_ids = o[o.duplicated("order_id", keep=False)]
print("rows involved in duplicate groups:", len(dup_ids), "(share of the 47+311 original version", round(len(dup_ids) / len(o), 3), "), students involved", dup_ids.user_id.nunique())
diffcols = {}
for col in o.columns:
    if col in ("order_id",): continue
    diffcols[col] = int((dup_ids.groupby("order_id")[col].nunique(dropna=False) > 1).sum())
print("number of duplicate groups where \"the value of the column is inconsistent\" (non-zero only):", {k: v for k, v in diffcols.items() if v})
print("number of duplicate groups:", dup_ids.order_id.nunique())

print("\n== 2. Original vs corrected comparison (by order_id) ==")
for k in ("47", "311"):
    so = set(o[o.skill_id == k].order_id); sc = set(c[c.skill_id.str.split("_").map(lambda t: k in t)].order_id)
    print(f"skill {k}: original order_id {len(so):,} | corrected {len(sc):,} | intersection {len(so & sc):,} | only in original {len(so - sc):,} | only in corrected {len(sc - so):,}")
ob = o.drop_duplicates("order_id").set_index("order_id"); cb = c.set_index("order_id")
com = ob.index.intersection(cb.index)
print("common order_id:", len(com))
for col in ["correct", "attempt_count", "hint_count", "first_action", "ms_first_response", "original", "user_id", "problem_id", "opportunity", "opportunity_original"]:
    a, b = ob.loc[com, col], cb.loc[com, col]
    print(f"  {col}: inconsistent {int(((a != b) & ~(a.isna() & b.isna())).sum())}")

print("\n== 3. Sequence level: how many more rows the original has than the corrected vs the opportunity gap ==")
cs = c[(c.original == 1) & (~c.skill_id.str.contains("_"))]
cs_n = cs.groupby(["user_id", "skill_id"]).size().rename("n_corr")
os_n = oo.groupby(["user_id", "skill_id"]).size().rename("n_orig")
m = pd.concat([cs_n, os_n], axis=1).fillna(0)
m["extra"] = m.n_orig - m.n_corr
print("sequences where the original has more rows than the corrected:", int((m.extra > 0).sum()), "/", len(m), "| total number of extra rows", int(m.extra.sum()),
      "| corrected has more than original:", int((m.extra < 0).sum()))
print("quantiles of the number of extra rows (sequences with >0):", m[m.extra > 0].extra.describe().round(1).to_dict())
cs2 = cs.sort_values(["user_id", "skill_id", "order_id"]).copy()
cs2["pos"] = cs2.groupby(["user_id", "skill_id"]).cumcount() + 1
cs2["gap"] = cs2.opportunity_original - cs2.pos
gs = cs2.groupby(["user_id", "skill_id"]).gap.max().rename("max_gap")
mm = m.join(gs, how="inner")
bad = mm[mm.max_gap > 0]
print("sequences with opportunity gap >0:", len(bad), "| of these, sequences where max_gap equals extra:", int((bad.max_gap == bad.extra).sum()),
      "| the rest (extra<max_gap):", int((bad.extra < bad.max_gap).sum()), "| extra=0:", int((bad.extra == 0).sum()))

print("\n== 4. Order of scaffolding rows and main question (only where the student has exactly 1 main question for that assistment_id) ==")
S = c[c.original == 0][["user_id", "assistment_id", "order_id"]].rename(columns={"order_id": "o_sc"})
Mn = c[c.original == 1][["user_id", "assistment_id", "order_id"]].rename(columns={"order_id": "o_main"})
cnt = Mn.groupby(["user_id", "assistment_id"]).size().rename("n_main").reset_index()
j = S.merge(Mn, on=["user_id", "assistment_id"]).merge(cnt, on=["user_id", "assistment_id"])
j1 = j[j.n_main == 1]
print("scaffolding rows", len(S), "-> pairs matched to the unique main question", len(j1), "| main question first:", (j1.o_main < j1.o_sc).mean().round(3), "| main question after:", (j1.o_main > j1.o_sc).mean().round(3))
