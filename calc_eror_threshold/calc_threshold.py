# calc mean and std of error to set threshold
import pandas as pd

df = pd.read_csv("./dataset.csv")
errors = df["error"]
mean_error = errors.mean()
std_error = errors.std()
threshold = mean_error + 3 * std_error
with open("error_threshold.txt", "w") as f:
    f.write(f"{threshold}\n")
