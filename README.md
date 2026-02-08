# NaviGuide

**Real-time AI-powered navigation assistant for blind and visually impaired users, built on NVIDIA Jetson Orin Nano.**

NaviGuide uses deep learning object detection to identify obstacles, people, vehicles, and everyday objects in real time, then announces them through spoken audio with spatial cues -- telling users *what* is detected, *where* it is (left, ahead, right), and *how close* it is.

```
Camera (USB/CSI) --> YOLO11n (TensorRT FP16) --> Priority Engine --> Audio Feedback (espeak)
         |                   |                        |                      |
     640x480            ~40 FPS               Danger ranking         "Warning! person
      MJPEG          <25ms latency         Distance + Direction      ahead, very close"
```

---

## Table of Contents

- [Why NaviGuide](#why-naviguide)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Hardware Requirements](#hardware-requirements)
- [Why NVIDIA Jetson Orin Nano](#why-nvidia-jetson-orin-nano)
- [Object Detection Model](#object-detection-model)
  - [Why YOLO11n](#why-yolo11n)
  - [TensorRT Optimization](#tensorrt-optimization)
  - [Model Comparison](#model-comparison)
  - [Detectable Objects](#detectable-objects)
- [Software Stack](#software-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [How It Works](#how-it-works)
  - [Camera Capture](#1-camera-capture)
  - [Object Detection](#2-object-detection)
  - [Priority Engine](#3-priority-engine)
  - [Audio Feedback](#4-audio-feedback)
- [Performance Benchmarks](#performance-benchmarks)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [License](#license)

---

## Why NaviGuide

According to the World Health Organization, at least **2.2 billion people** globally have a vision impairment. Traditional mobility aids like white canes and guide dogs provide limited environmental awareness -- a cane detects obstacles at ground level within arm's reach, and guide dogs require years of training and have a limited working life.

NaviGuide addresses these limitations by providing:

- **360-degree object awareness** -- detects obstacles at all distances, not just what's directly ahead at ground level
- **Real-time spoken feedback** -- announces objects, their direction, and distance in natural language, giving users a continuous mental map of their surroundings
- **Prioritized alerts** -- focuses on the most dangerous obstacles first (moving vehicles, nearby people) rather than overwhelming users with every detected object
- **Indoor and outdoor operation** -- recognizes 80 object categories covering streets, sidewalks, homes, offices, and public spaces
- **Affordable and portable** -- runs on a $249 Jetson Orin Nano, powered by a standard USB battery pack, with no cloud connectivity required
- **Privacy-first** -- all processing happens on-device. No images, video, or detection data ever leave the hardware. There is no network dependency and no data collection

---

## Key Features

| Feature | Description |
|---|---|
| **Real-time Detection** | 40+ FPS object detection with sub-25ms inference latency using TensorRT-optimized YOLO11n |
| **80 Object Classes** | Detects people, vehicles, furniture, animals, traffic signs, appliances, and more via COCO-trained model |
| **Spatial Audio Cues** | Announces object direction (left, ahead, right) and distance (very close, close, nearby, far) |
| **Danger-Aware Prioritization** | Ranks objects by threat level -- a car approaching takes priority over a distant bench |
| **Smart Cooldowns** | Prevents audio spam with per-object cooldowns. Closer objects have shorter cooldowns for faster re-alerts |
| **USB Camera Auto-Reconnect** | Automatically detects camera disconnects and re-establishes the connection, even if the device re-enumerates to a different index |
| **CSI + USB Camera Support** | Works with MIPI CSI cameras via GStreamer/NVMM and standard USB cameras via V4L2 with MJPEG encoding |
| **GPU-Accelerated Inference** | Full CUDA + TensorRT pipeline on Jetson GPU -- no CPU bottleneck |
| **Configurable via YAML** | All parameters (confidence thresholds, cooldowns, audio speed, camera settings) in a single config file |
| **Headless or Display Mode** | Runs without a monitor (audio-only) for wearable use, or with an OpenCV overlay window for development and debugging |
| **Comprehensive Logging** | Full pipeline traceability: `[DETECT]` -> `[QUEUED]` -> `[SPEAKING]` -> `[SPOKEN]` logs for every announcement |

---

## System Architecture

```
+------------------+     +-------------------+     +---------------------+
|                  |     |                   |     |                     |
|   USB/CSI Camera |---->|   YOLO11n         |---->|  Object Prioritizer |
|   640x480 MJPEG  |     |   TensorRT FP16   |     |                     |
|   ~58 FPS        |     |   ~40 FPS         |     |  - Danger levels    |
|                  |     |   80 COCO classes  |     |  - Distance est.    |
+------------------+     +-------------------+     |  - Direction est.   |
                                                   |  - Cooldown mgmt.   |
                                                   +----------+----------+
                                                              |
                                                              v
                                                   +---------------------+
                                                   |                     |
                                                   |   Audio Feedback    |
                                                   |                     |
                                                   |  - espeak TTS       |
                                                   |  - Background thread|
                                                   |  - Queue (max 5)    |
                                                   |  - Natural language  |
                                                   +---------------------+
                                                              |
                                                              v
                                                        Speaker /
                                                       Headphones
```

The pipeline runs as a single-threaded detection loop with a dedicated background thread for TTS audio. This avoids the complexity of multi-threaded GPU access while ensuring audio output never blocks the detection pipeline.

---

## Hardware Requirements

### Minimum (Tested Configuration)

| Component | Specification |
|---|---|
| **Compute** | NVIDIA Jetson Orin Nano Super (67 TOPS, 8GB LPDDR5) |
| **Camera** | Any USB UVC camera with MJPEG support (tested: Arducam OV9281) |
| **Audio** | 3.5mm speaker/headphones, USB audio, or HDMI audio |
| **Storage** | 16GB+ microSD or NVMe SSD |
| **Power** | 7-25W (USB-C power supply or battery pack) |

### Recommended for Portable/Wearable Use

| Component | Recommendation |
|---|---|
| **Camera** | Wide-angle USB camera (120+ degree FOV) for maximum coverage |
| **Audio** | Bone-conduction headphones (keeps ears open for ambient sound) |
| **Power** | 65W USB-C PD battery pack (4-6 hours runtime at 15W) |
| **Enclosure** | 3D-printed chest-mount or belt-clip case |

### Compatible Jetson Platforms

| Platform | AI Performance | Memory | Expected FPS | Notes |
|---|---|---|---|---|
| **Orin Nano Super** | 67 TOPS | 8 GB | 40-50 FPS | Best value, tested platform |
| **Orin NX 16GB** | 100 TOPS | 16 GB | 55-70 FPS | Can add PeopleNet on DLA |
| **AGX Orin 64GB** | 275 TOPS | 64 GB | 130-180 FPS | Multi-model pipelines, VLM |

---

## Why NVIDIA Jetson Orin Nano

The Jetson Orin Nano is uniquely suited for blind assistance for several critical reasons:

### 1. Edge AI -- No Cloud Required

NaviGuide processes everything on-device. This means:
- **Zero latency from network round-trips** -- critical when a car is approaching
- **Works anywhere** -- no WiFi or cellular coverage needed (underground, rural areas, abroad)
- **Complete privacy** -- camera frames never leave the device, no data stored or transmitted
- **No subscription costs** -- no cloud API billing, one-time hardware purchase

### 2. GPU Architecture (NVIDIA Ampere)

The Orin Nano's GPU is based on the NVIDIA Ampere architecture with 1024 CUDA cores and 32 Tensor Cores. This matters because:

- **Tensor Cores** accelerate the matrix multiplications at the heart of neural network inference. They perform mixed-precision (FP16/INT8) multiply-accumulate operations in a single clock cycle, delivering up to 67 TOPS of AI compute
- **CUDA Cores** handle the pre-processing (image resize, normalization) and post-processing (NMS, bounding box decoding) in parallel on the GPU, avoiding CPU bottlenecks
- **Unified Memory Architecture** -- the GPU and CPU share the same 8GB LPDDR5 memory pool. This eliminates the PCIe transfer overhead that plagues desktop GPU setups, where copying frames from CPU to GPU memory can take longer than the inference itself

### 3. TensorRT -- The Performance Multiplier

NVIDIA TensorRT is a deep learning inference optimizer that transforms trained models into highly optimized runtime engines. For NaviGuide, TensorRT provides:

- **Layer fusion** -- combines multiple neural network layers (convolution + batch normalization + activation) into single GPU kernels, reducing memory bandwidth and kernel launch overhead
- **FP16 precision** -- halves the memory footprint and doubles throughput compared to FP32, with negligible accuracy loss (<0.5% mAP drop on COCO)
- **INT8 quantization** -- further doubles throughput over FP16 by using 8-bit integer math on Tensor Cores (requires calibration dataset)
- **Kernel auto-tuning** -- TensorRT benchmarks hundreds of kernel implementations for each layer and selects the fastest one for the specific GPU architecture. This is why the initial model export takes ~10 minutes but subsequent loads take <2 seconds
- **Dynamic tensor memory** -- reuses GPU memory across layers that don't execute simultaneously, minimizing the 8GB memory footprint

### 4. Power Efficiency

At 7-25W total system power, the Orin Nano can run for 4-6 hours on a standard 100Wh USB-C battery pack. Compare this to:
- A laptop with discrete GPU: 45-100W (1-2 hours on battery)
- A desktop GPU workstation: 200-500W (not portable)
- Cloud inference: requires constant cellular data, adds 50-200ms latency

### 5. Software Ecosystem

The Jetson platform provides a complete, integrated software stack:
- **JetPack SDK** bundles the Linux kernel, CUDA toolkit, cuDNN, TensorRT, and multimedia APIs in a single tested release
- **Ultralytics YOLO** has first-class Jetson support with one-command TensorRT export
- **DeepStream SDK** enables multi-model, multi-stream video analytics pipelines
- **NVIDIA TAO Toolkit** allows fine-tuning pretrained models on custom datasets without deep ML expertise

---

## Object Detection Model

### Why YOLO11n

NaviGuide uses **YOLO11n** (Ultralytics, November 2024) as its primary detection model. YOLO (You Only Look Once) is a single-stage object detector that processes the entire image in one forward pass through the neural network, making it inherently faster than two-stage detectors like Faster R-CNN.

YOLO11n ("nano") is the smallest variant in the YOLO11 family, specifically designed for edge deployment:

| Property | Value |
|---|---|
| **Architecture** | CSPDarknet backbone + C3k2 blocks + SPPF + PAN-FPN neck |
| **Parameters** | 2.6M (22% fewer than YOLOv8n's 3.2M) |
| **FLOPs** | 6.5 GFLOPs at 640x640 |
| **COCO mAP50-95** | 39.5% |
| **COCO mAP50** | 56.1% |
| **Training Data** | COCO 2017 (118K images, 80 object classes) |
| **Input Size** | 640 x 640 pixels |
| **Engine Size** | 8.6 MB (TensorRT FP16) |

Key architectural advantages of YOLO11n over previous generations:

- **C3k2 blocks** replace the C2f blocks from YOLOv8, using two smaller convolution kernels instead of one large kernel. This reduces parameter count while maintaining receptive field size
- **SPPF (Spatial Pyramid Pooling Fast)** aggregates features at multiple scales, improving detection of objects at varying distances -- critical for blind assistance where a person 1 meter away and a car 20 meters away must both be detected
- **PAN-FPN neck** (Path Aggregation Network with Feature Pyramid Network) fuses multi-scale features bidirectionally, improving small object detection (e.g., a curb edge or traffic sign at distance)

### TensorRT Optimization

The YOLO11n model goes through a multi-stage optimization pipeline before deployment:

```
yolo11n.pt (PyTorch, 5.4 MB, FP32)
    |
    | torch.onnx.export()
    v
yolo11n.onnx (ONNX IR, 10.2 MB)
    |
    | TensorRT builder (layer fusion, kernel tuning, FP16 conversion)
    | ~10 minutes on Orin Nano
    v
yolo11n.engine (TensorRT, 8.6 MB, FP16)
    |
    | Loaded in <2 seconds on subsequent runs
    v
    Runtime inference: ~25ms per frame
```

The TensorRT engine is hardware-specific -- an engine built on Orin Nano will not work on an Orin NX or AGX Orin (different GPU configurations). The export script handles this automatically.

### Model Comparison

We evaluated multiple model families for this use case. Here is why YOLO11n was selected over alternatives:

| Model | mAP50-95 | Params | Orin Nano FPS (TRT) | Why Not Selected |
|---|---|---|---|---|
| **YOLO11n** | 39.5% | 2.6M | **40-50** | **Selected** |
| YOLO26n | 39.8% | ~2.5M | 50-60 | Newer but less tested on Jetson; viable alternative |
| YOLOv8n | 37.3% | 3.2M | ~43 | Lower accuracy, more parameters |
| YOLOv10n | 38.5% | 2.3M | 48-55 | NMS-free but marginally lower mAP |
| YOLO11s | 47.0% | 9.4M | 35-40 | Better accuracy but 3.6x more parameters |
| SSD-MobileNet-V2 | ~22% | 4.3M | 50-60 | Significantly lower accuracy |
| EfficientDet-D0 | 33.8% | ~3.9M | 35-45 | Slower than YOLO at similar accuracy |
| NVIDIA PeopleNet | ~90% (person) | ~12M | ~170 | Only 3 classes (person, face, bag) |
| NVIDIA DashCamNet | ~80% (car) | ~12M | ~120 | Only 4 classes, outdoor only |
| NanoOWL (OWL-ViT) | Variable | ~120M | 8-12 | Open-vocabulary but too slow for primary detector |

**NVIDIA PeopleNet and DashCamNet** are purpose-built models from the NGC catalog with exceptional accuracy for their specific classes, but their 3-4 class limitation makes them unsuitable as a primary detector. They are ideal as supplementary models on hardware with DLA (Deep Learning Accelerator) cores -- the Orin NX and AGX Orin have DLA, but the Orin Nano does not.

**NanoOWL** (open-vocabulary detection) is a promising future addition that can detect arbitrary objects described in text (e.g., "stairs", "door handle", "curb") without retraining. However, its 8-12 FPS throughput on Orin Nano makes it unsuitable as the primary real-time detector.

### Detectable Objects

YOLO11n detects all 80 COCO object classes. Here are the most relevant ones for blind navigation, grouped by context:

**Outdoor Navigation**
- People: person
- Vehicles: car, motorcycle, bus, truck, bicycle, train
- Street furniture: bench, traffic light, stop sign, fire hydrant, parking meter
- Animals: dog, cat, horse

**Indoor Navigation**
- Furniture: chair, couch, bed, dining table
- Appliances: refrigerator, oven, microwave, sink, toilet
- Electronics: tv, laptop, cell phone
- Objects: bottle, cup, book, clock, scissors, potted plant

**Not in COCO (requires custom fine-tuning)**
- Stairs, doors, curbs, handrails, escalators, elevators
- Wet floor signs, construction barriers, low-hanging branches
- Crosswalk signals, tactile paving

---

## Software Stack

| Layer | Component | Version | Purpose |
|---|---|---|---|
| **OS** | L4T (Linux for Tegra) | R36.4.3 | Jetson-optimized Ubuntu 22.04 |
| **SDK** | JetPack | 6.x | CUDA, cuDNN, TensorRT, multimedia APIs |
| **GPU Runtime** | CUDA | 12.6 | GPU compute kernels |
| **Inference** | TensorRT | 10.3 | Model optimization and FP16/INT8 inference |
| **ML Framework** | PyTorch | 2.5.0 (NVIDIA build) | Model loading and ONNX export |
| **Detection** | Ultralytics | 8.4+ | YOLO11n model training, export, and inference API |
| **Vision** | OpenCV | 4.10 | Camera capture, image processing, display |
| **Audio** | espeak | System | Text-to-speech synthesis |
| **Config** | PyYAML | 6.0+ | YAML configuration parsing |

---

## Project Structure

```
naviguide/
├── config/
│   └── config.yaml              # All tunable parameters
├── models/
│   └── yolo11n.engine           # TensorRT FP16 engine (generated)
├── scripts/
│   ├── setup_jetson.sh          # One-time Jetson environment setup
│   └── export_model.py          # Export YOLO .pt --> TensorRT .engine
├── src/
│   ├── __init__.py
│   ├── main.py                  # Entry point and detection loop
│   ├── camera.py                # Camera capture with auto-reconnect
│   ├── detector.py              # YOLO + TensorRT inference wrapper
│   ├── object_prioritizer.py    # Danger ranking, distance/direction estimation
│   └── audio_feedback.py        # Background TTS via espeak
├── .gitignore
├── requirements.txt
└── README.md
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `main.py` | Orchestrates the pipeline: config loading, component initialization, main detection loop, graceful shutdown (SIGINT/SIGTERM) |
| `camera.py` | USB (V4L2 + MJPEG) and CSI (GStreamer + NVMM) camera capture. Auto-scans `/dev/video0-9` on startup if configured index unavailable. Auto-reconnects on USB disconnect with device re-enumeration handling |
| `detector.py` | Loads YOLO models (.pt, .onnx, .engine). Auto-detects CUDA availability. Auto-exports .pt to TensorRT on first run. Returns structured `Detection` objects with class, confidence, and bounding box |
| `object_prioritizer.py` | Assigns danger levels (1-5) to 40+ object classes. Estimates distance from bounding box size ratio. Estimates direction from horizontal position. Applies per-object cooldowns to prevent announcement flooding. Returns top-N prioritized detections |
| `audio_feedback.py` | Runs espeak TTS in a background thread with a bounded queue (max 5). Builds natural-language phrases with urgency levels. Full pipeline logging: QUEUED/SPEAKING/SPOKEN/DROPPED/TTS FAIL |

---

## Installation

### Prerequisites

- NVIDIA Jetson Orin Nano with JetPack 6.x flashed
- USB camera or CSI camera connected
- Speaker or headphones (3.5mm, USB, HDMI, or Bluetooth)
- Internet connection (for initial setup only)

### Automated Setup

```bash
git clone <repository-url> naviguide
cd naviguide
bash scripts/setup_jetson.sh
```

This script installs system packages, creates a Python virtual environment, installs NVIDIA's CUDA-enabled PyTorch, downloads YOLO11n, and exports it to a TensorRT engine (~10 minutes on first run).

### Manual Setup

If the automated script fails or you need more control:

```bash
# 1. System dependencies
sudo apt-get update
sudo apt-get install -y espeak python3-pip python3-venv libopencv-dev

# 2. cuSPARSELt (required for PyTorch 2.5+)
wget https://developer.download.nvidia.com/compute/cusparselt/0.7.0/local_installers/cusparselt-local-tegra-repo-ubuntu2204-0.7.0_1.0-1_arm64.deb
sudo dpkg -i cusparselt-local-tegra-repo-ubuntu2204-0.7.0_1.0-1_arm64.deb
sudo cp /var/cusparselt-local-tegra-repo-ubuntu2204-0.7.0/cusparselt-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update && sudo apt-get install -y libcusparselt0 libcusparselt-dev

# 3. Python environment
cd naviguide
python3 -m venv venv --system-site-packages
source venv/bin/activate

# 4. PyTorch (NVIDIA Jetson wheel -- do NOT use pip's default CPU version)
pip install --no-cache \
  https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl

# 5. NumPy compatibility (NVIDIA's wheel requires NumPy 1.x)
pip install "numpy<2" "opencv-python<4.11"

# 6. ONNX (required for TensorRT export)
pip install "onnx>=1.12.0,<2.0.0" "onnxslim>=0.1.71"

# 7. Remaining dependencies
pip install -r requirements.txt

# 8. Export YOLO11n to TensorRT
python scripts/export_model.py

# 9. Verify
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

---

## Usage

### Basic (Audio-Only, Headless)

```bash
source venv/bin/activate
python src/main.py
```

This is the primary mode for wearable use. No display required -- all feedback is through audio.

### With Display Overlay

```bash
python src/main.py --display
```

Opens an OpenCV window showing the camera feed with bounding boxes and labels. Press `q` to quit. Useful for development, debugging, and demonstrations.

### Custom Config

```bash
python src/main.py --config /path/to/custom_config.yaml
```

### Command-Line Options

| Flag | Description |
|---|---|
| `--config PATH` | Path to YAML config file (default: `config/config.yaml`) |
| `--display` | Show live detection overlay window |

---

## Configuration

All parameters are in `config/config.yaml`:

```yaml
camera:
  source: 0                # Camera index (auto-scans if not found)
  width: 640               # Capture width in pixels
  height: 480              # Capture height in pixels
  framerate: 30            # Target FPS
  use_csi: false           # true for MIPI CSI camera, false for USB

detector:
  model_path: "models/yolo11n.engine"   # TensorRT engine or .pt file
  confidence_threshold: 0.4             # Min detection confidence (0.0-1.0)
  iou_threshold: 0.45                   # NMS IoU threshold
  img_size: 640                         # Model input size

prioritizer:
  cooldown_seconds: 3.0        # Re-announcement delay for distant objects
  close_cooldown_seconds: 1.5  # Shorter delay for close objects
  max_announcements: 3         # Max objects announced per cycle

audio:
  speech_rate: 175         # Words per minute (100=slow, 200=fast)
  volume: 100              # espeak volume (0-200)
  voice: "en"              # espeak voice (en, en-us, en-gb, etc.)
```

### Tuning Tips

| Goal | Adjustment |
|---|---|
| Detect more objects | Lower `confidence_threshold` to 0.25 |
| Reduce false positives | Raise `confidence_threshold` to 0.5 |
| Faster alerts for close objects | Lower `close_cooldown_seconds` to 1.0 |
| Less audio chatter | Raise `cooldown_seconds` to 5.0 or lower `max_announcements` to 2 |
| Faster speech | Increase `speech_rate` to 200+ |

---

## How It Works

### 1. Camera Capture

The camera module captures frames at 640x480 using MJPEG encoding over USB. MJPEG was chosen over raw YUYV because it reduces USB bandwidth by ~10x, enabling 58 FPS capture vs 10 FPS with YUYV on USB 2.0 connections.

On startup, if the configured camera index (`/dev/video0`) doesn't exist, the module automatically scans `/dev/video0` through `/dev/video9` to find a working camera. During operation, if 5 consecutive frame reads fail (indicating a USB disconnect), the module releases the camera, waits, and re-scans all indices -- handling the common case where USB cameras re-enumerate to a different `/dev/videoN` after a disconnect/reconnect cycle.

### 2. Object Detection

Each frame is passed to the YOLO11n TensorRT engine, which:

1. **Preprocesses** the 640x480 BGR frame: resizes to 640x640 with letterboxing, normalizes pixel values to [0,1], converts to FP16
2. **Runs inference** through the optimized neural network on the Jetson GPU (~25ms)
3. **Post-processes** the output tensor (1x84x8400): decodes bounding boxes, filters by confidence threshold, applies Non-Maximum Suppression (NMS) to remove duplicate detections

The detector auto-detects CUDA availability and falls back to CPU if the NVIDIA PyTorch wheel isn't installed (with a warning).

### 3. Priority Engine

Not all detections are equally important. A car 2 meters ahead is far more urgent than a clock on a distant wall. The priority engine scores each detection using:

```
priority_score = danger_level x distance_ratio x confidence
```

Where:
- **danger_level** (1-5): Pre-assigned per object class. Vehicles and people = 5, furniture = 3, electronics = 1
- **distance_ratio**: Bounding box height / frame height. Larger boxes = closer objects = higher ratio
- **confidence**: Model's detection confidence (0.0-1.0)

**Distance estimation** uses the bounding box height as a proxy:

| Bbox Height / Frame Height | Distance Label |
|---|---|
| > 60% | Very close |
| > 35% | Close |
| > 15% | Nearby |
| <= 15% | Far |

**Direction estimation** divides the frame into three horizontal zones:

| Center X Position | Direction |
|---|---|
| Left third (0-33%) | Left |
| Middle third (33-66%) | Ahead |
| Right third (66-100%) | Right |

**Cooldown management** prevents the same object from being announced repeatedly. Each unique (class_name, direction) pair has a cooldown timer. Close objects use a shorter cooldown (1.5s) than distant objects (3.0s), ensuring urgent threats are re-announced quickly.

### 4. Audio Feedback

The top 3 prioritized detections (configurable) are converted to natural-language phrases:

| Distance | Example Announcement |
|---|---|
| Very close | "Warning! person ahead, very close" |
| Close | "car left, close" |
| Nearby | "bench right" |
| Far | "traffic light ahead, far" |

Messages are placed on a bounded queue (max 5) and spoken by a background thread using `espeak`. If the queue is full (TTS can't keep up with detections), new messages are dropped rather than blocking the detection loop. Every stage is logged:

```
[DETECT]   car conf=85% dir=left dist=close priority=2.13
[QUEUED]   car left, close
[SPEAKING] car left, close
[SPOKEN]   car left, close
```

---

## Performance Benchmarks

Measured on Jetson Orin Nano Super (67 TOPS, 25W mode):

| Metric | Value |
|---|---|
| **Detection FPS** | 38-42 FPS (full pipeline with camera) |
| **Inference latency** | ~25ms per frame |
| **Camera capture** | 58 FPS (MJPEG 640x480) |
| **TensorRT engine load** | <2 seconds |
| **TensorRT engine size** | 8.6 MB |
| **GPU memory usage** | ~14 MB (TensorRT engine + workspace) |
| **Total system memory** | ~650 MB (Python + PyTorch + model) |
| **Power consumption** | 7-15W typical |
| **First-run model export** | ~10 minutes (one-time TensorRT compilation) |

---

## Troubleshooting

### Camera not found

```
RuntimeError: Failed to open camera (source=0, csi=False)
```

USB cameras may enumerate to different indices. NaviGuide auto-scans on startup, but if no camera is found:
```bash
ls /dev/video*
# Check which index your camera is at, then update config/config.yaml
```

### PyTorch CUDA not available

```
AssertionError: Torch not compiled with CUDA enabled
```

You have the CPU-only PyTorch from PyPI. On Jetson, install NVIDIA's prebuilt wheel:
```bash
pip uninstall torch torchvision
pip install --no-cache \
  https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
```

### NumPy version conflict

```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x
```

NVIDIA's PyTorch wheel requires NumPy 1.x:
```bash
pip install "numpy<2" "opencv-python<4.11"
```

### No audio output

1. Check espeak is installed: `espeak "test"`
2. Check audio output device: `pactl list sinks short`
3. Set volume: `pactl set-sink-volume @DEFAULT_SINK@ 100%`
4. Switch to HDMI audio: `pactl set-default-sink alsa_output.platform-3510000.hda.hdmi-stereo`

### Low FPS (~10 instead of ~40)

The camera may be using YUYV instead of MJPEG. NaviGuide forces MJPEG mode automatically, but if you see low FPS, verify:
```python
import cv2
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
print(chr(fourcc&0xFF), chr((fourcc>>8)&0xFF))  # Should print M J
```

---

## Roadmap

- [ ] **Custom classes** -- Fine-tune YOLO11n with NVIDIA TAO Toolkit to add stairs, doors, curbs, and handrails
- [ ] **Depth estimation** -- Integrate monocular depth model for metric distance estimates (meters) instead of bounding-box heuristics
- [ ] **NanoOWL integration** -- Add open-vocabulary detection for arbitrary objects via text prompts
- [ ] **Bluetooth audio** -- Native Bluetooth speaker/headphone pairing
- [ ] **Haptic feedback** -- Vibration motor patterns as alternative/supplement to audio
- [ ] **Scene description** -- On-demand VLM (Vision-Language Model) scene narration ("What is in front of me?")
- [ ] **GPS waypoint navigation** -- Combine object detection with GPS for turn-by-turn outdoor navigation
- [ ] **Multi-camera** -- Front + side cameras for wider field of view
- [ ] **Mobile app companion** -- Remote monitoring and configuration via Bluetooth/WiFi

---

## License

This project is open source. See LICENSE file for details.
