import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

# ==== Cấu hình ====
MODEL_PATH = "./rms_predictor.h5"
CSV_PATH = "./dataset_filtered.csv"
WINDOW_SIZE = 10
OUTPUT_TFLITE = "rms_model_int8.tflite"
OUTPUT_HEADER = "rms_model_int8.h"
# ==================

# 1️⃣ Load model đã train
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# 2️⃣ Load dữ liệu để làm representative dataset
data = np.loadtxt(
    CSV_PATH, delimiter=",", skiprows=1, usecols=(0,)
)  # giả sử cột RMS nằm cột đầu
data = data.astype(np.float32)

# 3️⃣ Tạo scaler giống lúc train (nếu đã lưu thì load lại)
scalers = np.load("rms_scaler.npz")
mean_X = scalers["mean_X"]
scale_X = scalers["scale_X"]


# 4️⃣ Tạo generator dữ liệu đại diện cho quantization
def representative_data_gen():
    for i in range(200):
        start_idx = np.random.randint(0, len(data) - WINDOW_SIZE)
        window = data[start_idx : start_idx + WINDOW_SIZE]
        # ⚙ Chuẩn hóa giống lúc training
        window_scaled = (window - mean_X) / scale_X
        window_scaled = window_scaled.reshape(1, WINDOW_SIZE).astype(np.float32)
        yield [window_scaled]


# 5️⃣ Tạo converter và cấu hình quantization INT8
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

# 6️⃣ Convert model
tflite_quant = converter.convert()

# 7️⃣ Lưu file .tflite
with open(OUTPUT_TFLITE, "wb") as f:
    f.write(tflite_quant)
print("✅ Saved quantized model:", OUTPUT_TFLITE)

# 8️⃣ Chuyển sang file .h để include trong Arduino
with open(OUTPUT_TFLITE, "rb") as f:
    data_bytes = f.read()

with open(OUTPUT_HEADER, "w") as f:
    f.write("const unsigned char rms_model_int8_tflite[] = {")
    for i, b in enumerate(data_bytes):
        if i % 12 == 0:
            f.write("\n  ")
        f.write(f"0x{b:02x}, ")
    f.write("\n};\n")
    f.write(f"const unsigned int rms_model_int8_tflite_len = {len(data_bytes)};\n")

print("✅ Exported model to header:", OUTPUT_HEADER)
