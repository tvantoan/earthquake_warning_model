import numpy as np

scalers = np.load("./rms_scaler.npz")
MEAN_X = scalers["mean_X"]
SCALE_X = scalers["scale_X"]
MEAN_Y = scalers["mean_y"]
SCALE_Y = scalers["scale_y"]

exported_mean_x = ", ".join([f"{v:.6f}f" for v in MEAN_X])
exported_scale_x = ", ".join([f"{v:.6f}f" for v in SCALE_X])
exported_mean_y = f"{MEAN_Y.item():.6f}f"
exported_scale_y = f"{SCALE_Y.item():.6f}f"


print("MEAN_X =", exported_mean_x)
print("SCALE_X =", exported_scale_x)
print("MEAN_Y =", exported_mean_y)
print("SCALE_Y =", exported_scale_y)
