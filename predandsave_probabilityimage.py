import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# ------------------------------
# Paths and model info
# ------------------------------
model_path = r"/users/hkomijani/trained models/AV_unet_n2.keras"  # change if needed
image_path = r"/users/hkomijani/Datasets/00 final to train/msrcr2 resized 896/val/images/39 Fundus-AVSeg_016_N.png"

IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS = 896, 896, 3
NUM_CLASSES = 4  # background + artery + vein + other

# Colors for blending (same as before)
colors = np.array([
    [0, 0, 0],       # background
    [255, 0, 0],     # artery (red)
    [0, 0, 255],     # vein (blue)
    [0, 255, 0]      # other (green)
], dtype=np.float32)

# ------------------------------
# Load model
# ------------------------------
model = load_model(model_path, compile=False)

# ------------------------------
# Load and preprocess image
# ------------------------------
img = tf.keras.utils.load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
img_array = tf.keras.utils.img_to_array(img) / 255.0
img_input = np.expand_dims(img_array, axis=0)

# ------------------------------
# Predict probabilities
# ------------------------------
pred = model.predict(img_input)[0]   # shape: (H, W, 4)

np.save("pred.npy", pred)
# ------------------------------
# Probability-weighted color blending
# ------------------------------
H, W, C = pred.shape
soft_vis = np.zeros((H, W, 3), dtype=np.float32)

for c in range(C):
    soft_vis += pred[:, :, c:c+1] * colors[c]

# Clip and convert to uint8
soft_vis = np.clip(soft_vis, 0, 255).astype(np.uint8)

# ------------------------------
# Save output
# ------------------------------
img_out = Image.fromarray(soft_vis)
img_out.save("39 Fundus-AVSeg_016_N softtttttt.png")  # change name if needed

print("Soft probability map saved.")