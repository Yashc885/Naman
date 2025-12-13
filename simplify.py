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

# --- Metrics ---# simplify.py
import cv2
import os
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import numpy as np

def load_image(path):
    """Load image in BGR"""
    return cv2.imread(path)

def save_image(path, img):
    """Save image"""
    cv2.imwrite(path, img)

def compute_metrics(input_img, restored_img):
    """Compute PSNR and SSIM"""
    gray_inp = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
    gray_out = cv2.cvtColor(restored_img, cv2.COLOR_BGR2GRAY)
    return psnr(input_img, restored_img), ssim(gray_inp, gray_out)

def show_images(input_img, restored_img):
    """Side by side display"""
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
    plt.title("Input")
    plt.axis("off")
    
    plt.subplot(1,2,2)
    plt.imshow(cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB))
    plt.title("Restored")
    plt.axis("off")
    plt.show()

def show_residual(input_img, restored_img):
    """Display residual / difference map"""
    residual = cv2.absdiff(input_img, restored_img)
    plt.imshow(cv2.cvtColor(residual, cv2.COLOR_BGR2RGB))
    plt.title("Residual / Noise Map")
    plt.axis("off")
    plt.show()

psnr_val, ssim_val = compute_metrics(inp, restored)
print("PSNR:", psnr_val)
print("SSIM:", ssim_val)

# --- Display ---
show_images(inp, restored)
show_residual(inp, restored)
