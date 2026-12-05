"""Convert an ASSISTments xlsx to csv (python-calamine, much faster than openpyxl).

Note: in the original skill_builder_data.xlsx the header row is placed on the "last row" (the first row is already data),
so it is read with header=None, the official column names are applied, and the row whose content is the column names is dropped
(otherwise there is 1 extra row and whole columns become text type). The corrected version has an extra unnamed row-number column 'Unnamed: 0', which is dropped.
Usage: python src/data_prep/xlsx_to_csv.py <in.xlsx> <out.csv> [--no-header]
"""
import sys, time
import pandas as pd

ORIG_COLS = ['order_id','assignment_id','user_id','assistment_id','problem_id','original',
             'correct','attempt_count','ms_first_response','tutor_mode','answer_type',
             'sequence_id','student_class_id','position','type','base_sequence_id',
             'skill_id','skill_name','teacher_id','school_id','hint_count','hint_total',
             'overlap_time','template_id','answer_id','answer_text','first_action',
             'bottom_hint','opportunity','opportunity_original']

src, dst = sys.argv[1], sys.argv[2]
no_header = "--no-header" in sys.argv
t = time.time()
if no_header:
    df = pd.read_excel(src, engine="calamine", header=None)
    assert df.shape[1] == len(ORIG_COLS), df.shape
    df.columns = ORIG_COLS
    is_header = df["order_id"].astype(str) == "order_id"
    print("Number of header rows (found in the middle or at the end of the data):", int(is_header.sum()), "position:", df.index[is_header].tolist(), flush=True)
    df = df[~is_header].reset_index(drop=True)
else:
    df = pd.read_excel(src, engine="calamine")
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
print("shape:", df.shape, f"{time.time()-t:.0f}s", flush=True)
print("columns:", list(df.columns), flush=True)
df.to_csv(dst, index=False, encoding="utf-8")
print("saved", dst, flush=True)
