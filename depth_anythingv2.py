"""
To Create 3D point cloud from 2D RGB Images
# For CUDA 11.7 (adjust version based on your NVIDIA driver)
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

# For CPU only (if you don't have a CUDA-compatible GPU)
# pip install torch==2.0.1 torchvision==0.15.2

# For macOS with Apple Silicon (M1/M2)
# pip install torch==2.0.1 torchvision==0.15.2

# Install Hugging Face Transformers for DepthAnything model
pip install transformers

# Install Open3D for point cloud and mesh processing
pip install open3d

"""
# Import required libraries
import os
import random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
import open3d as o3d
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# Part 1
# Read in sample images
# Choose correct input folder paths
folder_path = Path("DATA/20220227/160359/")
num_samples = 1
selection = random.sample(os.listdir(folder_path), num_samples)
print("No of samples:",(num_samples))


selected_images = []
for i in range(num_samples):    
    pathi = str(folder_path / selection[i])
    selected_image = cv2.imread(pathi)
    selected_image = cv2.cvtColor(selected_image, cv2.COLOR_BGR2RGB)
    selected_images.append(selected_image)

exporting = True

#  load the model from Hugging Face’s model repository
checkpoints = [
    "Intel/zoedepth-nyu-kitti",
    "LiheYoung/depth-anything-large-hf",  # Depth Anything V1
    "depth-anything/Depth-Anything-V2-Large-hf",  # Depth Anything V2
    ]

# select 0:zoedepth-nyu-kitti, 1:depth-anything-large-hf(V1), 2:Depth Anything V2
depth_m = 2
checkpoint = checkpoints[depth_m]

# check if cuda is available or else cpu
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# take care of the necessary image transformations such as resizing and normalization
processor = AutoImageProcessor.from_pretrained(checkpoints[depth_m])
model = AutoModelForDepthEstimation.from_pretrained(checkpoints[depth_m]).to("cuda")

# process our sample images through selected model
depth_samples = []
for i in range(num_samples):
    depth_input = processor(images=selected_images[i], return_tensors="pt").to("cuda")

    # Infer model
    with torch.no_grad():
        inference_outputs = model(**depth_input)
        output_depth = inference_outputs.predicted_depth
    
    output_depth = output_depth.squeeze().cpu().numpy()
    
    depth_samples.append([selected_images[i], output_depth])


# Visualizing Depth Maps
plt.rcParams['figure.dpi'] = 300

for i in range(num_samples):
    fig, axs = plt.subplots(2, 1)
    
    axs[0].imshow(depth_samples[i][0])
    axs[0].set_title('Depth Estimation')
    axs[1].imshow(depth_samples[i][1])
    
    plt.show()
