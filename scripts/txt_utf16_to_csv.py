import pandas as pd

# Đọc file TXT, mỗi dòng là một giá trị rms
df = pd.read_csv(
    "dataset.txt", header=None, names=["rms"], encoding="utf-16"
)  # nếu lỗi encoding, thử "utf-16"

# Ghi ra CSV
df.to_csv("dataset.csv", index=False, encoding="utf-8")

print("Đã chuyển log.txt sang dataset.csv thành công!")
