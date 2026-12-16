import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# ------------------------------
# Paths and model info
# ------------------------------
model_path = r"/users/hkomijani/trained models/AV_unet_n2.keras"  

image_path = r"/users/hkomijani/Datasets/00 final to train/msrcr2 resized 896/val/images/39 Fundus-AVSeg_016_N.png" 
#image_path = r"/users/hkomijani/msrcp2/10  REFUGE_g0004.png" 


IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS = 896, 896, 3  # model input size
NUM_CLASSES = 4                                     # background + artery + vein + other

# Colors mapping for predicted mask: 0=black, 1=red, 2=blue, 3=green
pred_colors = [
    [0, 0, 0],       # 0 background
    [255, 0, 0],     # 1 red
    [0, 0, 255],     # 2 blue
    [0, 255, 0]      # 3 green
]

# ------------------------------
# Load model
# ------------------------------
model = load_model(model_path, compile=False)

# ------------------------------
# Load and preprocess image
# ------------------------------
img = tf.keras.utils.load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
img_array = tf.keras.utils.img_to_array(img) / 255.0  # normalize to [0,1]
img_input = np.expand_dims(img_array, axis=0)         # add batch dimension

# ------------------------------
# Predict mask
# ------------------------------
pred = model.predict(img_input)[0]     # remove batch dimension


pred_mask = np.argmax(pred, axis=-1)                  # class per pixel

# Map predicted mask to RGB colors
pred_color = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
for c, color in enumerate(pred_colors):
    pred_color[pred_mask == c] = color
# ------------------------------
# Save predicted mask
# ------------------------------
img_out = Image.fromarray(pred_color)
img_out.save("39 Fundus-AVSeg_016_N inference_n2.png") 
print("Predicted mask saved as predicted_mask.png")