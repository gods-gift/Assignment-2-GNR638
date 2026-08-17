import json
import pandas as pd

# input / output files
json_file = "/data1/souradeepd/DL_Vikings/Assignment2_Representation_Transfer_Learning/SD_3_4/results/4_3/fewshot_results.json"
csv_file = "fewshot_summary.csv"

# load json
with open(json_file, "r") as f:
    data = json.load(f)

rows = []

for model, regimes in data.items():

    acc100 = float(regimes["100%"]["best_val_acc"])
    acc20  = float(regimes[" 20%"]["best_val_acc"])
    acc5   = float(regimes["  5%"]["best_val_acc"])

    gap100 = float(regimes["100%"]["train_val_gap"])
    gap5   = float(regimes["  5%"]["train_val_gap"])

    # relative performance drop
    delta = (acc100 - acc5) / max(acc100, 1e-8)

    rows.append({
        "Model": model,
        "Acc_100": acc100,
        "Acc_20": acc20,
        "Acc_5": acc5,
        "Relative_Drop": delta,
        "Gap_100": gap100,
        "Gap_5": gap5
    })

# convert to dataframe
df = pd.DataFrame(rows)

# save csv
df.to_csv(csv_file, index=False)

print("CSV saved to:", csv_file)
print(df)