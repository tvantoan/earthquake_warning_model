import pandas as pd

# Đọc file CSV
df = pd.read_csv("./dataset.csv")  # giả sử file có header 'rms'

# Lọc ngoại lai bằng IQR
Q1 = df["rms"].quantile(0.25)
Q3 = df["rms"].quantile(0.75)
IQR = Q3 - Q1

# Giới hạn: thường 1.5 * IQR
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Xác định ngoại lai
outliers = df[(df["rms"] < lower_bound) | (df["rms"] > upper_bound)]
num_outliers = len(outliers)

# Lọc dữ liệu còn lại
filtered_df = df[(df["rms"] >= lower_bound) & (df["rms"] <= upper_bound)]

print(f"Số lượng giá trị bị loại: {num_outliers}")
print(f"Số lượng giá trị còn lại: {len(filtered_df)}")
print("Outliers bị loại:\n", outliers)
# Nếu muốn lưu kết quả
filtered_df.to_csv("rms_log_filtered.csv", index=False)
