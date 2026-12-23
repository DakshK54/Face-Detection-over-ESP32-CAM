import glob, json, os, subprocess
# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

IMG_SIZE = 96  # 96x96 input -> 12x12 output grid (stride 8)
GRID_SIZE = IMG_SIZE // 8
NUM_CLASSES = 2  # 0: background, 1: face
FACE_CATEGORY_ID = 1  # From _annotations.coco.json: id 1 = "face"
DATA_DIR = "dataset"  # Unzipped Roboflow COCO face detection dataset
SEED = 42
MODEL_PREFIX = "fomo_face"

# Standard weighted cross-entropy (keeps face peaks sharp for clean INT8 margins).
# ~1.1% of 12x12 cells are faces, so [0.06, 1.0] keeps bg:face weight ~5:1.
CLASS_WEIGHTS = [0.06, 1.0]
EVAL_THRESH = 0.50  # Matches kDetectThreshold in esp32cam_fomo/esp32cam_fomo.ino


def load_coco_split(split, data_dir=DATA_DIR):
  split_dir = os.path.join(data_dir, split)
  ann_path = os.path.join(split_dir, "_annotations.coco.json")
  if not os.path.exists(ann_path):
    return np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), np.empty(
        (0, GRID_SIZE, GRID_SIZE), dtype=np.int32
    )

  with open(ann_path, "r") as f:
    coco = json.load(f)

  # Group annotations by image_id (images with no annotations remain all-zero background grids)
  anns_by_img = {}
  for ann in coco.get("annotations", []):
    if ann.get("category_id") != FACE_CATEGORY_ID:
      continue
    bbox = ann.get("bbox")
    if not bbox or len(bbox) < 4:
      continue
    anns_by_img.setdefault(ann["image_id"], []).append(bbox)

  X, Y = [], []
  missing = 0
  for im in coco.get("images", []):
    img_path = os.path.join(split_dir, im["file_name"])
    img = cv2.imread(img_path)
    if img is None:
      missing += 1
      continue

    h, w = img.shape[:2]
    # Keep full RGB color (face/skin/hair vs. background is a strong feature)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # Initialize grid as all background (class 0)
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    for bx, by, bw, bh in anns_by_img.get(im["id"], []):
      xc = (bx + bw * 0.5) / float(w)
      yc = (by + bh * 0.5) / float(h)
      if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
        continue
      gx = min(max(int(xc * GRID_SIZE), 0), GRID_SIZE - 1)
      gy = min(max(int(yc * GRID_SIZE), 0), GRID_SIZE - 1)
      grid[gy, gx] = 1  # Mark cell center as "face"

    X.append(img.astype(np.float32) / 255.0)
    Y.append(grid)

  X = np.array(X, dtype=np.float32)
  Y = np.array(Y, dtype=np.int32)
  n_bg = int(sum(y.sum() == 0 for y in Y))
  pos_pct = 100.0 * Y.mean() if Y.size else 0.0
  print(
      f"  {split:5s}: {len(X):4d} imgs ({n_bg:3d} bg-only"
      + (f", {missing} missing" if missing else "")
      + f") | pos cells: {int(Y.sum())}/{Y.size} ({pos_pct:.2f}%)"
  )
  return X, Y


print("Loading COCO RGB face dataset:")
X_train, Y_train = load_coco_split("train")
X_val, Y_val = load_coco_split("valid")
X_test, Y_test = load_coco_split("test")


# Online augmentation for training only (keeps X_train clean for INT8 calibration & eval).
# Horizontal flip only (faces are upright on the ESP32-CAM) + mild exposure/color jitter.
def augment_sample(img, grid):
  if tf.random.uniform(()) < 0.5:
    img = tf.image.flip_left_right(img)
    grid = tf.reverse(grid, axis=[1])
  img = tf.image.random_brightness(img, max_delta=0.10)
  img = tf.image.random_contrast(img, lower=0.85, upper=1.20)
  img = tf.image.random_saturation(img, lower=0.85, upper=1.15)
  img = tf.clip_by_value(img, 0.0, 1.0)
  return img, grid


def make_train_dataset(X, Y, batch_size=32):
  ds = tf.data.Dataset.from_tensor_slices((X, Y))
  ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
  ds = ds.map(augment_sample, num_parallel_calls=tf.data.AUTOTUNE)
  return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


train_ds = make_train_dataset(X_train, Y_train, batch_size=32)


# --- 1. Build Compact FOMO Model (MobileNetV2 alpha=0.35 truncated at stride 8) ---
def build_fomo():
  base = tf.keras.applications.MobileNetV2(
      input_shape=(IMG_SIZE, IMG_SIZE, 3),
      alpha=0.35,
      include_top=False,
      weights="imagenet",
  )
  # Cut at block_6_expand_relu -> feature map is 12x12 for 96x96 input
  cut_layer = base.get_layer("block_6_expand_relu").output
  x = layers.Conv2D(
      32,
      (1, 1),
      padding="same",
      activation="relu",
      kernel_regularizer=regularizers.l2(1e-4),
  )(cut_layer)
  x = layers.Dropout(0.3)(x)  # Regularization only; disabled at inference/TFLite
  out = layers.Conv2D(NUM_CLASSES, (1, 1), padding="same", activation="softmax")(
      x
  )
  return models.Model(inputs=base.input, outputs=out), base


model, base = build_fomo()
class_weights = tf.constant(CLASS_WEIGHTS, dtype=tf.float32)


def weighted_scce(y_true, y_pred):
  loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
  weights = tf.gather(class_weights, tf.cast(y_true, tf.int32))
  return tf.reduce_mean(loss * weights)


# Stage 1: Train only the 1x1 FOMO head with backbone (and BN stats) frozen
for layer in base.layers:
  layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=weighted_scce,
    metrics=["accuracy"],
)
print("\n--- Stage 1: Training FOMO head (backbone frozen) ---")
model.fit(
    train_ds,
    validation_data=(X_val, Y_val),
    epochs=10,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )
    ],
)

# Stage 2: Fine-tune conv weights with low LR, keeping BatchNorm layers frozen
# so moving mean/variance stats stay stable for inference and TFLite export.
for layer in base.layers:
  layer.trainable = not isinstance(layer, layers.BatchNormalization)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=weighted_scce,
    metrics=["accuracy"],
)
print("\n--- Stage 2: Fine-tuning backbone (BatchNorm frozen) ---")
model.fit(
    train_ds,
    validation_data=(X_val, Y_val),
    epochs=20,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )
    ],
)

fp32_path = f"{MODEL_PREFIX}_fp32.keras"
tflite_path = f"{MODEL_PREFIX}_int8.tflite"
model.save(fp32_path)
print(f"Saved {fp32_path}")


# --- 2. Full INT8 Post-Training Quantization ---
def representative_dataset():
  rng = np.random.default_rng(SEED)
  indices = rng.choice(
      len(X_train), size=min(200, len(X_train)), replace=False
  )
  for i in indices:
    yield [np.expand_dims(X_train[i], axis=0)]


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_int8 = converter.convert()
with open(tflite_path, "wb") as f:
  f.write(tflite_int8)
print(f"INT8 model size: {len(tflite_int8) / 1024:.1f} KB")

# Export C header for Arduino IDE (plus aligned Flash copy in esp32cam_fomo/)
with open("model_data.h", "w") as f:
  subprocess.run(["xxd", "-i", tflite_path], stdout=f, check=True)
print("Exported model_data.h")

sketch_dir = "esp32cam_fomo"
if os.path.isdir(sketch_dir):
  arr_name = f"{MODEL_PREFIX}_int8_tflite"
  with open("model_data.h", "r") as src:
    header = src.read()
  header = header.replace(
      f"unsigned char {arr_name}",
      f"alignas(16) const unsigned char {arr_name}",
  ).replace(
      f"unsigned int {arr_name}_len",
      f"const unsigned int {arr_name}_len",
  )
  sketch_hdr = os.path.join(sketch_dir, "model_data.h")
  with open(sketch_hdr, "w") as dst:
    dst.write(header)
  print(f"Synced Flash-aligned {sketch_hdr} (symbol: {arr_name})")


# --- 3. Quantization Accuracy Audit (FP32 vs INT8) ---
def eval_f1(preds_prob, y_true, thresh=0.5):
  pred_pos = preds_prob[..., 1] >= thresh
  true_pos = y_true == 1
  tp = np.logical_and(pred_pos, true_pos).sum()
  fp = np.logical_and(pred_pos, ~true_pos).sum()
  fn = np.logical_and(~pred_pos, true_pos).sum()
  prec = tp / (tp + fp + 1e-8)
  rec = tp / (tp + fn + 1e-8)
  f1 = 2 * prec * rec / (prec + rec + 1e-8)
  return prec, rec, f1


def weighted_loss_np(preds_prob, y_true):
  p1 = np.clip(preds_prob[..., 1], 1e-7, 1.0 - 1e-7)
  prob_true = np.where(y_true == 1, p1, 1.0 - p1)
  w = np.array(CLASS_WEIGHTS, dtype=np.float32)[y_true]
  return float((-np.log(prob_true) * w).mean())


def peak_hits(preds_prob, y_true):
  hit_exact = hit_1 = n_pos_imgs = 0
  for i in range(len(y_true)):
    ys, xs = np.where(y_true[i] == 1)
    if len(ys) == 0:
      continue
    n_pos_imgs += 1
    py, px = np.unravel_index(
        np.argmax(preds_prob[i, ..., 1]), (GRID_SIZE, GRID_SIZE)
    )
    d = np.maximum(np.abs(ys - py), np.abs(xs - px)).min()
    hit_exact += int(d == 0)
    hit_1 += int(d <= 1)
  return hit_exact, hit_1, n_pos_imgs


interpreter = tf.lite.Interpreter(model_content=tflite_int8)
interpreter.allocate_tensors()
in_det = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()[0]
in_scale, in_zp = in_det["quantization"]
out_scale, out_zp = out_det["quantization"]
print(f"\nInput  quantization -> scale: {in_scale:.8f}, zero_point: {in_zp}")
print(f"Output quantization -> scale: {out_scale:.8f}, zero_point: {out_zp}")


def predict_int8(X):
  preds = []
  for img in X:
    q_in = np.clip(np.round(img / in_scale + in_zp), -128, 127).astype(np.int8)
    interpreter.set_tensor(in_det["index"], np.expand_dims(q_in, axis=0))
    interpreter.invoke()
    q_out = interpreter.get_tensor(out_det["index"])[0]
    dequant_out = (q_out.astype(np.float32) - out_zp) * out_scale
    preds.append(dequant_out)
  return np.array(preds)


print("\n=== OVERFITTING CHECK (FP32) ===")
for name, X, Y in (
    ("train", X_train, Y_train),
    ("valid", X_val, Y_val),
    ("test", X_test, Y_test),
):
  if len(X) == 0:
    continue
  preds = model.predict(X, verbose=0)
  p, r, f1 = eval_f1(preds, Y, thresh=0.5)
  loss = weighted_loss_np(preds, Y)
  pos_mean = float(preds[..., 1][Y == 1].mean()) if (Y == 1).any() else 0.0
  h0, h1, n_pos = peak_hits(preds, Y)
  print(
      f"{name:5s} -> loss: {loss:.4f} | P: {p:.3f} | R: {r:.3f} | F1: {f1:.3f}"
      f" | pos_mean: {pos_mean:.3f} | max: {preds[..., 1].max():.3f}"
      f" | top-1 exact: {h0}/{n_pos}, ±1 cell: {h1}/{n_pos}"
  )
  bg_mask = Y.sum(axis=(1, 2)) == 0
  if bg_mask.any():
    bg_p1 = preds[bg_mask, ..., 1]
    fp_imgs = int((bg_p1.max(axis=(1, 2)) >= 0.5).sum())
    fp_cells = int((bg_p1 >= 0.5).sum())
    print(
        f"        neg-only ({int(bg_mask.sum()):3d} imgs) ->"
        f" max: {bg_p1.max():.3f}, avg_max: {bg_p1.max(axis=(1, 2)).mean():.3f}"
        f" | imgs>=0.5: {fp_imgs}/{int(bg_mask.sum())}, FP cells: {fp_cells}"
    )

print("\n=== QUANTIZATION COMPARISON (FACE CLASS @ 0.50) ===")
for name, X, Y in (("valid", X_val, Y_val), ("test", X_test, Y_test)):
  if len(X) == 0:
    continue
  fp32_preds = model.predict(X, verbose=0)
  int8_preds = predict_int8(X)
  p32, r32, f1_32 = eval_f1(fp32_preds, Y, thresh=0.5)
  p8, r8, f1_8 = eval_f1(int8_preds, Y, thresh=0.5)
  print(f"[{name}]")
  print(f"  FP32 -> Precision: {p32:.3f} | Recall: {r32:.3f} | F1: {f1_32:.3f}")
  print(f"  INT8 -> Precision: {p8:.3f} | Recall: {r8:.3f} | F1: {f1_8:.3f}")
  print(f"  F1 Drop after INT8 Quantization: {(f1_32 - f1_8)*100:.2f}%")
  p32_d, r32_d, f1_32_d = eval_f1(fp32_preds, Y, thresh=0.4)
  p8_d, r8_d, f1_8_d = eval_f1(int8_preds, Y, thresh=0.4)
  print(
      f"  [@0.40] FP32 P/R/F1: {p32_d:.3f}/{r32_d:.3f}/{f1_32_d:.3f}"
      f" | INT8 P/R/F1: {p8_d:.3f}/{r8_d:.3f}/{f1_8_d:.3f}"
  )
