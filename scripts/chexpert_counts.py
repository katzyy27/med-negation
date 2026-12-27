"""Aggregate counts for CheXpert-small. Prints counts only: no rows, no report text, no images."""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root", help="folder containing train.csv and valid.csv")
args = ap.parse_args()
root = Path(args.root).expanduser()

tr = pd.read_csv(root / "train.csv")
va = pd.read_csv(root / "valid.csv")
for d in (tr, va):
    d["patient"] = d["Path"].str.extract(r"(patient\d+)", expand=False)
    d["study"] = d["Path"].str.extract(r"(patient\d+/study\d+)", expand=False)

print(f"train: images {len(tr)}, studies {tr.study.nunique()}, patients {tr.patient.nunique()}")
print(f"valid: images {len(va)}, studies {va.study.nunique()}, patients {va.patient.nunique()}")
print("patients in both train and valid:", len(set(tr.patient) & set(va.patient)))

findings = ["Pneumonia", "Pleural Effusion", "Cardiomegaly", "Pneumothorax",
            "Atelectasis", "Edema", "Consolidation"]
findings = [f for f in findings if f in tr.columns]
for name, d in (("train", tr), ("valid", va)):
    d = d[d["Frontal/Lateral"] == "Frontal"]
    print(f"\n{name}, frontal only, {len(d)} images")
    rows = []
    for f in findings:
        c = d[f]
        rows.append({"finding": f,
                     "positive(1)": int((c == 1).sum()),
                     "negative(0)": int((c == 0).sum()),
                     "uncertain(-1)": int((c == -1).sum()),
                     "blank": int(c.isna().sum())})
    print(pd.DataFrame(rows).to_string(index=False))
