import pandas as pd

valid_path = "/home/ktz/data/chexpert/CheXpert-v1.0-small/valid.csv"
df = pd.read_csv(valid_path)
frontal = df[df["Frontal/Lateral"] == "Frontal"]

findings = ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema", "Pneumonia", "Pneumothorax", "Consolidation"]

print("=== FINDING COUNTS (FRONTAL, 202 images) ===")
for f in findings:
    vals = frontal[f].value_counts().sort_index()
    print(f + ":")
    for v, c in vals.items():
        print("  " + str(v) + ": " + str(c))
    pos = (frontal[f] == 1.0).sum()
    neg = (frontal[f] == 0.0).sum()
    unc = (frontal[f] == -1.0).sum()
    print("  Pos: " + str(pos) + ", Neg: " + str(neg) + ", Unc: " + str(unc) + ", Sum: " + str(pos+neg+unc))
    print()
