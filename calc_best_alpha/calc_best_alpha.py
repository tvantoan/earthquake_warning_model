# calculator best alpha value for vibration data
import pandas as pd

df_vib = pd.read_csv("alpha_stats_vib.csv")
mean_vibs = df_vib["mean_alpha"]

df_idle = pd.read_csv("alpha_stats_idle.csv")
mean_idles = df_idle["mean_alpha"]
std_idles = df_idle["std_alpha"]

# Lấy mỗi hàng trong mean_vibs trừ mean_idles tương ứng rồi tất cả chia cho std_idles tương ứng
best_alphas = (mean_vibs - mean_idles) / std_idles
print("Best alphas:\n", best_alphas)
best_alpha = best_alphas.idxmax()
print("Best alpha index:", best_alpha)
print("Best alpha value:", mean_vibs[best_alpha])
