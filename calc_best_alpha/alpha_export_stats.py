import pandas as pd

df = pd.read_csv("alpha_idle.csv", header=None)

stats = []

i = 0
while i < len(df):
    line = str(df.iloc[i, 0]).strip()

    if "ALPHA_GRAV" in line:
        parts = line.split(":")
        alpha_grav = float(parts[1].strip())
        print(f"Processing ALPHA_GRAV: {alpha_grav}")

        alpha_values = df.iloc[i + 1 : i + 30, 0].astype(str).str.strip().astype(float)

        mean_alpha = alpha_values.mean()
        std_alpha = alpha_values.std()

        stats.append((alpha_grav, mean_alpha, std_alpha))
        i += 30
    else:
        i += 1

stats_df = pd.DataFrame(stats, columns=["alpha_grav", "mean_alpha", "std_alpha"])
stats_df.to_csv("alpha_stats_idle.csv", index=False)
