"""W1: select skills 47 and 311 from the corrected version and from the original version. Prints aggregate statistics only.

Outputs (all in data/interim/, not in git):
  corrected_s47_311.csv  "all rows" of the corrected version whose skill_id contains 47 or 311 (including scaffolding and multi-skill questions)
                         -> the feature pipeline needed scaffolding questions as history, so original==0 is not filtered out first
  original_s47_311.csv   all rows of the original version whose skill_id is 47 or 311 (including repeated order_id) -> for the leakage audit
"""
import pandas as pd

SKILLS = {"47", "311"}

def tokens(s):
    return set(str(s).split("_")) if pd.notna(s) else set()

# ---- corrected version (skill_id is a string; multiple skills are joined with '_') ----
c = pd.read_csv("data/raw/corrected_collapsed.csv", low_memory=False)
c["skill_id"] = c["skill_id"].astype("string")
hit = c["skill_id"].map(lambda s: bool(tokens(s) & SKILLS))
cs = c[hit].copy()
cs.to_csv("data/interim/corrected_s47_311.csv", index=False)
print(f"[corrected version] all {len(c):,} rows -> rows containing 47/311: {len(cs):,}")
print("  skill_id values (top 10):")
print(cs["skill_id"].value_counts().head(10).to_string())

# ---- original version (skill_id is a number, one row per skill) ----
o = pd.read_csv("data/raw/original.csv", low_memory=False)
o["skill_id_num"] = pd.to_numeric(o["skill_id"], errors="coerce")
os_ = o[o["skill_id_num"].isin([47, 311])].copy()
os_["skill_id"] = os_["skill_id_num"].astype(int)  # in the original version skill_id is a single integer
os_ = os_.drop(columns="skill_id_num")
os_.to_csv("data/interim/original_s47_311.csv", index=False)
print(f"\n[original version] all {len(o):,} rows -> rows with skill_id 47/311: {len(os_):,}")
print(os_["skill_id"].value_counts().to_string())

# ---- W1 decision (11/3): drop multi-skill rows and scaffolding rows; keep only main questions with "a single skill, original==1" ----
# Writes data/interim/main_s47_311.csv: the input of the feature pipeline (both targets and history use this file)
cs = pd.read_csv("data/interim/corrected_s47_311.csv", low_memory=False)
cs["skill_id"] = cs["skill_id"].astype(str)
multi = cs["skill_id"].str.contains("_")
scaf = (cs["original"] == 0) & ~multi
main = cs[(cs["original"] == 1) & ~multi].copy()
assert set(main["skill_id"]) == {"47", "311"}
main.to_csv("data/interim/main_s47_311.csv", index=False)
print(f"\n[W1 decision] corrected 47/311 {len(cs):,} rows -> dropped multi-skill {int(multi.sum())} rows, scaffolding {int(scaf.sum()):,} rows -> main questions {len(main):,} rows")
print("  rows per skill:", main["skill_id"].value_counts().to_dict(), "| students:", main["user_id"].nunique())
# how much history information dropping the scaffolding rows "loses"
ks = ["user_id", "skill_id"]
allr = cs[~multi].sort_values(ks + ["order_id"]).copy()
allr["n_scaf_before"] = allr.groupby(ks)["original"].transform(lambda s: (s == 0).cumsum())
tgt = allr[allr["original"] == 1]
print(f"  target rows whose history contains scaffolding rows: {(tgt['n_scaf_before'] > 0).sum():,} ({(tgt['n_scaf_before'] > 0).mean():.1%});"
      f"student x skill sequences with scaffolding rows: {allr[allr['original']==0].groupby(ks).ngroups} / {main.groupby(ks).ngroups}")
print("  - of which skill 311:", f"{(tgt[tgt.skill_id=='311']['n_scaf_before'] > 0).mean():.1%} of the target rows have scaffolding in their history")
