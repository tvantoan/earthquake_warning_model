import pandas as pd

df = pd.read_csv("./dataset.csv")

Q1 = df["rms"].quantile(0.25)
Q3 = df["rms"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(df["rms"] < lower_bound) | (df["rms"] > upper_bound)]
num_outliers = len(outliers)

filtered_df = df[(df["rms"] >= lower_bound) & (df["rms"] <= upper_bound)]

print(f"Số lượng giá trị bị loại: {num_outliers}")
print(f"Số lượng giá trị còn lại: {len(filtered_df)}")
print("Outliers bị loại:\n", outliers)
filtered_df.to_csv("dataset_filtered.csv", index=False)
