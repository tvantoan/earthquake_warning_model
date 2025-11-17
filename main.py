import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- Cấu hình ----
CSV_PATH = "./dataset_filtered.csv"
WINDOW_SIZE = 10
EPOCHS = 60
BATCH_SIZE = 32
MODEL_PATH = "rms_predictor.h5"
# ------------------

# 1. Đọc dữ liệu
df = pd.read_csv(CSV_PATH)
rms = df["rms"].values.astype(np.float32)

# 2. Tạo dữ liệu dạng [window] -> next_value
X, y = [], []
for i in range(len(rms) - WINDOW_SIZE):
    X.append(rms[i : i + WINDOW_SIZE])
    y.append(rms[i + WINDOW_SIZE])

X = np.array(X)
y = np.array(y).reshape(-1, 1)

# 3. Chia train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 4. Chuẩn hóa
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

# 5. Mô hình MLP nhỏ
model = tf.keras.Sequential(
    [
        tf.keras.layers.Input(shape=(WINDOW_SIZE,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="linear"),
    ]
)

model.compile(optimizer="adam", loss="mse")
model.summary()

# 6. Huấn luyện
model.fit(
    X_train_scaled,
    y_train_scaled,
    validation_data=(X_test_scaled, y_test_scaled),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
)

# 7. Lưu model + scaler
model.save(MODEL_PATH)
np.savez(
    "rms_scaler.npz",
    mean_X=scaler_X.mean_,
    scale_X=scaler_X.scale_,
    mean_y=scaler_y.mean_,
    scale_y=scaler_y.scale_,
)
print("✅ Saved model + scalers.")

# 8. Xác định ngưỡng phát hiện rung động
y_pred_scaled = model.predict(X_train_scaled)
y_pred = y_pred_scaled * scaler_y.scale_ + scaler_y.mean_
errors = np.abs(y_train - y_pred)

threshold = np.mean(errors) + 3 * np.std(errors)
print("Ngưỡng phát hiện rung động:", threshold)

# Lưu ngưỡng
with open("rms_threshold.txt", "w") as f:
    f.write(str(threshold))
print("✅ Saved threshold.")

# 9. Dự đoán trên tập test và đánh giá
y_test_pred_scaled = model.predict(X_test_scaled)
y_test_pred = y_test_pred_scaled * scaler_y.scale_ + scaler_y.mean_
test_errors = np.abs(y_test - y_test_pred)
for i in range(min(50, len(y_test))):
    print(
        f"Mẫu {i+1}: Giá trị thực: {y_test[i][0]:.6f}, Dự đoán: {y_test_pred[i][0]:.6f}, Sai số: {test_errors[i][0]:.6f}, Phát hiện rung động: {'Có' if test_errors[i][0] > threshold else 'Không'}"
    )

# 10. Kết thúc chương trình
print("Đã hoàn tất huấn luyện và lưu mô hình.")
