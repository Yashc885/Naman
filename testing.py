# testing.py
import os
from simplify import load_image, save_image, compute_metrics, show_images, show_residual
import cv2

# --- User Setup ---
INPUT_IMAGE = "blur.jpg"  # upload your input
RESTORED_FOLDER = "restored/Motion_Deblurring"
os.makedirs(RESTORED_FOLDER, exist_ok=True)
RESTORED_IMAGE = os.path.join(RESTORED_FOLDER, "blur.jpg")

# --- Load input image ---
inp = load_image(INPUT_IMAGE)

# --- Here normally you would call your model ---
# For demo, just copy input to output so no error occurs
save_image(RESTORED_IMAGE, inp)
restored = load_image(RESTORED_IMAGE)

# --- Metrics ---
psnr_val, ssim_val = compute_metrics(inp, restored)
print("PSNR:", psnr_val)
print("SSIM:", ssim_val)

# --- Display ---
show_images(inp, restored)
show_residual(inp, restored)
