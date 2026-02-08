#!/bin/bash
# NaviGuide - Jetson Orin Nano Setup Script
# Run this once after flashing JetPack 6.x (R36.x, CUDA 12.6)
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== NaviGuide Jetson Setup ==="

# Install system dependencies
echo "[1/5] Installing system packages..."
sudo apt-get update
sudo apt-get install -y \
    espeak \
    python3-pip \
    python3-venv \
    libopencv-dev

# Create virtual environment (--system-site-packages to inherit CUDA libs)
echo "[2/5] Setting up Python environment..."
python3 -m venv venv --system-site-packages
source venv/bin/activate

# Install NVIDIA's PyTorch wheel for Jetson (NOT the pip default CPU version)
echo "[3/5] Installing PyTorch for Jetson (CUDA 12.6)..."
pip install --upgrade pip

# Remove CPU-only torch if present
pip uninstall -y torch torchvision 2>/dev/null || true

# Install NVIDIA's prebuilt PyTorch for JetPack 6.x
# See: https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
pip install --no-cache-dir \
    torch \
    torchvision \
    --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v61

# Verify CUDA is available
python3 -c "
import torch
assert torch.cuda.is_available(), 'ERROR: PyTorch CUDA not available!'
print(f'PyTorch {torch.__version__} with CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)}')
"

# Install remaining Python dependencies
echo "[4/5] Installing Python packages..."
pip install -r requirements.txt

# Download and export YOLO11n model
echo "[5/5] Downloading and exporting YOLO11n model..."
python3 -c "
from ultralytics import YOLO
import shutil, os
model = YOLO('yolo11n.pt')
model.export(format='engine', half=True, imgsz=640)
os.makedirs('models', exist_ok=True)
shutil.move('yolo11n.engine', 'models/yolo11n.engine')
print('Model exported to models/yolo11n.engine')
"

echo ""
echo "=== Setup complete ==="
echo "To run NaviGuide:"
echo "  source venv/bin/activate"
echo "  python src/main.py"
echo ""
echo "For USB camera:  python src/main.py"
echo "For CSI camera:  edit config/config.yaml and set use_csi: true"
echo "With display:    python src/main.py --display"
