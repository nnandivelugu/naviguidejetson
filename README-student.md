# NaviGuide -- AI Eyes for the Blind

**A smart wearable device that helps blind people "see" the world around them using artificial intelligence.**

NaviGuide is a small, portable computer with a camera that looks at the world in real time, figures out what objects are nearby (people, cars, chairs, dogs, and 76 more), and then *speaks out loud* to tell the user what's there, where it is, and how close it is.

Imagine walking down a sidewalk and hearing: *"Warning! person ahead, very close"* or *"car to your left, close"* -- that's what NaviGuide does, 40 times every second.

```
How NaviGuide works (simplified):

  Camera sees      -->   AI brain identifies    -->  Speaker tells the user
  the world              what's in the picture       what was found

  [Photo of a      -->   "That's a person,      -->  "Warning! Person
   sidewalk]              center of image,             ahead, very close"
                          taking up 70% of frame"
```

---

## Table of Contents

- [The Problem We're Solving](#the-problem-were-solving)
- [How NaviGuide Helps](#how-naviguide-helps)
- [Key Features](#key-features)
- [Understanding the Hardware: What is a Jetson Orin Nano?](#understanding-the-hardware-what-is-a-jetson-orin-nano)
  - [What is a GPU and Why Does It Matter?](#what-is-a-gpu-and-why-does-it-matter)
  - [Why Not Just Use a Laptop or Phone?](#why-not-just-use-a-laptop-or-phone)
- [Understanding the AI: How Does the Computer "See"?](#understanding-the-ai-how-does-the-computer-see)
  - [What is a Neural Network?](#what-is-a-neural-network)
  - [What is YOLO?](#what-is-yolo)
  - [What is TensorRT? (Making the AI Faster)](#what-is-tensorrt-making-the-ai-faster)
  - [Why We Chose YOLO11n Over Other Models](#why-we-chose-yolo11n-over-other-models)
  - [What Can NaviGuide Detect?](#what-can-naviguide-detect)
- [How the Whole System Works (Step by Step)](#how-the-whole-system-works-step-by-step)
  - [Step 1: Camera Captures a Photo](#step-1-camera-captures-a-photo)
  - [Step 2: AI Identifies Objects](#step-2-ai-identifies-objects)
  - [Step 3: Priority Engine Decides What to Say](#step-3-priority-engine-decides-what-to-say)
  - [Step 4: Speaker Announces the Results](#step-4-speaker-announces-the-results)
- [System Architecture Diagram](#system-architecture-diagram)
- [What You Need to Build This](#what-you-need-to-build-this)
- [Project File Structure](#project-file-structure)
- [How to Set It Up](#how-to-set-it-up)
- [How to Run It](#how-to-run-it)
- [Settings You Can Change](#settings-you-can-change)
- [Performance Numbers](#performance-numbers)
- [Common Problems and Fixes](#common-problems-and-fixes)
- [What's Next? (Future Plans)](#whats-next-future-plans)
- [Glossary](#glossary)

---

## The Problem We're Solving

According to the World Health Organization, **2.2 billion people** around the world have some form of vision impairment -- that's roughly 1 in every 4 people on Earth. Many of them are completely blind or have very limited sight.

Today, blind people mainly use two tools to get around:

1. **White canes** -- These can only detect obstacles right at ground level, within arm's reach. They can't tell you there's a car coming from the left, or a low-hanging branch above your head, or a person walking toward you from 10 feet away.

2. **Guide dogs** -- These are amazing, but they take 2 years to train, cost $25,000-$50,000, and the dog can only work for about 8 years before retiring. There simply aren't enough guide dogs for everyone who needs one.

Neither of these tools can tell you *what* an object is. A white cane can tell you "something is here" but not "that's a fire hydrant" or "that's a bicycle parked on the sidewalk."

---

## How NaviGuide Helps

NaviGuide fills these gaps by acting like a pair of AI-powered eyes:

- **It sees far ahead** -- detects objects at all distances, not just what's at your feet
- **It identifies what things are** -- doesn't just say "obstacle ahead" but specifically says "car ahead" or "bench to your left"
- **It tells you direction** -- left, straight ahead, or right
- **It tells you distance** -- very close, close, nearby, or far
- **It prioritizes danger** -- if there's a car coming AND a bench nearby, it warns you about the car first because that's more dangerous
- **It works everywhere** -- indoors (your home, office, store) and outdoors (sidewalks, parking lots, parks)
- **It's private** -- everything happens on the device. No photos or data are sent to the internet. Nobody is watching through your camera
- **It's affordable** -- the main computer costs $249 (compared to $50,000 for a guide dog)
- **It runs on battery** -- portable enough to wear or carry, runs for 4-6 hours on a single charge

---

## Key Features

| Feature | What It Does |
|---|---|
| **Real-time Detection** | Analyzes 40 camera images per second -- faster than your eyes blink |
| **80 Object Types** | Recognizes people, cars, buses, trucks, bicycles, dogs, chairs, tables, traffic lights, and 70+ more |
| **Spatial Audio** | Tells you *where* the object is: "person **ahead**", "car to the **left**", "bench to the **right**" |
| **Distance Estimation** | Tells you *how far*: "very close", "close", "nearby", or "far" |
| **Smart Prioritization** | Warns about dangerous things first (a moving car before a distant clock) |
| **Anti-Spam** | Won't keep repeating "person ahead" every 0.025 seconds -- waits a few seconds between repeats |
| **Auto-Reconnect Camera** | If the USB camera disconnects (loose cable, bump), it automatically reconnects without crashing |
| **No Internet Needed** | Works completely offline -- no WiFi, no cloud, no subscription fees |
| **Full Logging** | Records every detection and announcement in a log file for debugging |

---

## Understanding the Hardware: What is a Jetson Orin Nano?

The **NVIDIA Jetson Orin Nano** is a tiny computer -- about the size of a credit card -- made by NVIDIA (the same company that makes graphics cards for gaming). But instead of being designed for playing video games, it's designed for **artificial intelligence**.

| Fact | Detail |
|---|---|
| **Size** | 70mm x 45mm (smaller than your hand) |
| **Price** | $249 |
| **Power Usage** | 7-25 watts (a regular light bulb uses 60 watts) |
| **AI Speed** | 67 TOPS (we'll explain this below) |
| **Memory** | 8 GB (shared between the CPU and GPU) |

### What is a GPU and Why Does It Matter?

To understand why we use the Jetson, you first need to understand the difference between a **CPU** and a **GPU**.

**CPU (Central Processing Unit)** -- This is the "brain" of a regular computer. It's like a really smart person who can solve very complex problems, but can only work on **one thing at a time** (or a few things at a time with multiple "cores"). A typical CPU has 4-8 cores.

Think of a CPU like **one expert chef** in a kitchen. They're incredibly skilled and can make any dish, but they can only cook one dish at a time.

**GPU (Graphics Processing Unit)** -- This was originally designed to draw pixels on a screen for video games (each frame of a game has millions of pixels that all need to be calculated). So GPUs were built to do **thousands of simple calculations at the same time**. The Jetson Orin Nano has **1024 CUDA cores** -- that's like having 1024 workers all doing math simultaneously.

Think of a GPU like **a thousand line cooks** in a kitchen. Each one can only do simple tasks (chop an onion, stir a pot), but when you need to prepare 1000 salads, having 1000 cooks working in parallel is WAY faster than having one expert chef do them one by one.

**Why does this matter for AI?** Because AI object detection is basically millions of simple math operations (multiplications and additions) that can all happen at the same time. This is exactly what GPUs are built for.

**What are TOPS?** TOPS stands for **T**rillion **O**perations **P**er **S**econd. The Jetson Orin Nano can perform 67 trillion math operations every second. To put that in perspective: if you could do one math problem per second, it would take you **2.1 million years** to do what this tiny computer does in one second.

**What are Tensor Cores?** These are special mini-processors inside the GPU that are specifically designed for the kind of math that AI needs (called "matrix multiplication" -- basically multiplying grids of numbers together). The Jetson has 32 Tensor Cores that are even faster than regular GPU cores for AI tasks. Think of them as specialized turbo-boosters just for artificial intelligence.

**What is CUDA?** CUDA is NVIDIA's programming language that lets software talk to the GPU. Without CUDA, programs can only use the CPU. With CUDA, NaviGuide can send its AI calculations to all 1024 GPU cores and 32 Tensor Cores. It's like giving the program a key to unlock the GPU's power.

### Why Not Just Use a Laptop or Phone?

| Option | Problem |
|---|---|
| **Laptop** | Too heavy to wear (2-3 kg), uses 45-100W of power (battery dies in 1-2 hours), expensive ($800+) |
| **Phone** | Not fast enough GPU for real-time AI, camera is hard to point forward while walking, phone can't run TensorRT |
| **Cloud (send images to internet)** | Adds 50-200ms delay per image (dangerous when a car is approaching), requires constant internet connection, monthly subscription costs, privacy concerns (your camera feed goes to a server) |
| **Jetson Orin Nano** | Small enough to wear (70g), only 7-25W (4-6 hours on battery), GPU powerful enough for 40 FPS AI, $249, everything stays on-device |

**What is "Edge AI"?** When AI runs directly on a device near you (the "edge" of the network) instead of on a big server far away in the cloud, it's called "Edge AI." NaviGuide is an Edge AI system -- all the thinking happens right on the Jetson in your pocket, not on a computer in a data center hundreds of miles away. This means zero internet delay and complete privacy.

---

## Understanding the AI: How Does the Computer "See"?

### What is a Neural Network?

A **neural network** is a computer program that's designed to recognize patterns, loosely inspired by how the human brain works.

Your brain has about 86 billion neurons (brain cells) connected by trillions of synapses (connections). When you see a dog, millions of neurons fire in a specific pattern that your brain has learned to associate with "dog." You weren't born knowing what a dog looks like -- you learned by seeing thousands of dogs growing up.

A neural network works similarly:

1. It has millions of **parameters** (adjustable numbers, like the strength of connections between brain cells). YOLO11n has 2.6 million parameters
2. It was **trained** by showing it 118,000 photographs where humans had already labeled every object ("this is a car at position X,Y with this size"). This training dataset is called **COCO** (Common Objects in Context)
3. During training, the network adjusted its 2.6 million parameters to get better and better at predicting what objects are in a photo and where they are
4. After training, the network can look at a **brand new photo** it has never seen before and correctly identify objects in it

**What is a "model"?** In AI, a "model" is just the file that contains all those learned parameters. NaviGuide's model file (`yolo11n.engine`) is 8.6 MB -- that's 2.6 million numbers that together encode the knowledge of how to recognize 80 types of objects.

### What is YOLO?

**YOLO** stands for **Y**ou **O**nly **L**ook **O**nce. It's the name of the AI model NaviGuide uses to detect objects.

The name describes how it works: unlike older AI systems that had to scan an image multiple times in multiple passes to find objects (which was slow), YOLO looks at the entire image in **one single pass** and finds all objects at once. This makes it extremely fast -- fast enough to process 40 images per second on our tiny Jetson computer.

Here's what YOLO does with each camera frame:

1. **Takes the 640x480 pixel image** from the camera
2. **Divides it into a grid** (imagine laying graph paper over the photo)
3. **For each grid cell**, predicts: "Is there an object here? What kind? How confident am I? What are the exact boundaries?"
4. **Outputs a list** of every object found, with its name, confidence score (how sure the AI is), and bounding box (the rectangle around the object)

**What is a "bounding box"?** It's the rectangle that the AI draws around a detected object. For example, if YOLO sees a person in a photo, it outputs coordinates like "person found at rectangle from (100, 50) to (300, 400)" -- meaning the person is within that rectangular area of the image.

**What is a "confidence score"?** It's a number from 0% to 100% that represents how sure the AI is about its detection. A confidence of 92% means the AI is very sure that's a person. A confidence of 40% means it's less sure. NaviGuide ignores any detection below 40% confidence to avoid false alarms.

**YOLO11n** is the specific version we use. Let's break down the name:
- **YOLO** = the algorithm family
- **11** = version 11 (the 11th major version, released in November 2024)
- **n** = "nano" (the smallest, fastest version -- designed for small devices like our Jetson)

### What is TensorRT? (Making the AI Faster)

When AI researchers train a model like YOLO11n, they use a format called **PyTorch** that's great for training and experimenting but not optimized for speed. It's like writing an essay as a rough draft -- it has all the right content but could be streamlined.

**TensorRT** is a tool made by NVIDIA that takes a trained AI model and optimizes it specifically for NVIDIA GPUs. Think of it as a turbo-charger for AI models. Here's what it does:

1. **Layer Fusion** -- The AI model has 100 "layers" (steps in its calculation). Some of these steps can be combined into a single step without changing the result. Imagine you have instructions that say "pick up flour, then pick up sugar, then put both in bowl" -- TensorRT rewrites it as "pick up flour and sugar together and put in bowl." Fewer steps = faster.

2. **FP16 Precision** -- Regular computers use **FP32** (32-bit floating point) numbers, which are very precise but use a lot of memory and are slow. TensorRT converts the model to use **FP16** (16-bit floating point) numbers, which are half the size. This is like rounding $3.141592653589793 to $3.14 -- you lose a tiny bit of precision that doesn't matter in practice, but everything runs twice as fast and uses half the memory.

   *What are "bits"?* A bit is the smallest unit of computer data (a 0 or a 1). More bits = more precision but more memory. 32 bits can represent numbers with about 7 decimal places of accuracy. 16 bits gives you about 3 decimal places. For object detection, 3 decimal places is plenty accurate.

3. **Kernel Auto-Tuning** -- The Jetson GPU can perform the same math operation in many different ways (different "kernels" or recipes). TensorRT tries hundreds of different approaches for each layer and picks the fastest one. This is why the first time you run the export, it takes about 10 minutes (it's testing all the options), but after that, the optimized version loads in under 2 seconds.

**Before TensorRT:** The model processes ~15 frames per second
**After TensorRT:** The model processes ~40 frames per second

That's almost **3x faster** from optimization alone, with less than 0.5% drop in accuracy.

### Why We Chose YOLO11n Over Other Models

We tested many different AI models before choosing YOLO11n. Here's the comparison:

| Model | Accuracy | Size | Speed on Jetson | Why We Didn't Pick It |
|---|---|---|---|---|
| **YOLO11n** | 39.5% | 2.6M params | **40-50 FPS** | **This is our pick!** |
| YOLO26n | 39.8% | 2.5M params | 50-60 FPS | Too new, not fully tested on Jetson yet |
| YOLOv8n | 37.3% | 3.2M params | ~43 FPS | Older version, less accurate, bigger model |
| YOLO11s ("small") | 47.0% | 9.4M params | 35-40 FPS | More accurate but 3.6x bigger and slower |
| SSD-MobileNet-V2 | ~22% | 4.3M params | 50-60 FPS | Much less accurate (misses too many objects) |
| NVIDIA PeopleNet | ~90% (people only) | 12M params | ~170 FPS | Can ONLY detect people, faces, and bags -- useless for cars, chairs, etc. |
| NanoOWL | Varies | 120M params | 8-12 FPS | Too slow for real-time use (only 8-12 photos per second) |

**What does "accuracy" mean here?** The accuracy number (like 39.5%) is measured using a standard called **mAP** (mean Average Precision). It measures how well the model finds objects AND how precisely it draws the bounding box around them. 39.5% might sound low, but this is a very strict measurement -- in practice, the model correctly identifies most large, clearly visible objects. The main misses are tiny, partially hidden, or unusual-looking objects.

**FPS** stands for **F**rames **P**er **S**econd -- how many camera images the system can process every second. 40 FPS means the AI analyzes 40 photos every second, which is faster than movies play (24 FPS) and smooth enough that you'll be warned about obstacles almost instantly. For comparison, human reaction time is about 250 milliseconds (0.25 seconds), and at 40 FPS we're processing a new frame every 25 milliseconds -- 10x faster than human reflexes.

### What Can NaviGuide Detect?

NaviGuide can recognize **80 different types of objects**. These are the objects that the COCO training dataset included. Here are the ones most useful for blind navigation:

**Outdoors (streets, sidewalks, parks)**
- People (person)
- Vehicles: car, motorcycle, bus, truck, bicycle, train
- Street objects: bench, traffic light, stop sign, fire hydrant, parking meter
- Animals: dog, cat, horse

**Indoors (home, office, stores)**
- Furniture: chair, couch, bed, dining table
- Kitchen: refrigerator, oven, microwave, sink
- Electronics: TV, laptop, cell phone
- Other: bottle, cup, book, clock, scissors, potted plant, toilet

**What NaviGuide CAN'T detect yet (future work)**
- Stairs and steps (not in the training data)
- Doors and doorways
- Curbs (the edge between sidewalk and road)
- Handrails
- Wet floor signs, construction barriers

These missing objects can be added later by training the model on additional photos that include them (called **"fine-tuning"**).

---

## How the Whole System Works (Step by Step)

Every 25 milliseconds (0.025 seconds), NaviGuide repeats these four steps:

### Step 1: Camera Captures a Photo

A USB camera attached to the Jetson takes a photo at **640 x 480 pixels** resolution. It does this using a format called **MJPEG** (Motion JPEG), which compresses each photo like a JPEG image file. This compression is important because without it (using uncompressed "raw" video), the USB cable can't transfer data fast enough -- we'd be limited to only 10 photos per second instead of 58.

**What is a pixel?** A pixel is one tiny dot of color in an image. A 640x480 image has 307,200 pixels arranged in a grid. Each pixel has a red, green, and blue color value (0-255).

The camera module also has a smart feature: **auto-reconnect**. USB cameras sometimes disconnect briefly (a bumped cable, electrical interference) and when they reconnect, the computer might assign them a different identification number. NaviGuide handles this automatically -- if the camera stops working, it scans all possible camera connections to find it again, even at a new ID.

### Step 2: AI Identifies Objects

The camera image is sent to the YOLO11n neural network running on the Jetson's GPU. In about 25 milliseconds:

1. The image is resized to 640x640 pixels (the size YOLO expects) and the pixel values are converted from 0-255 to 0.0-1.0 (called **normalization** -- it helps the math work better)
2. The image passes through all 100 layers of the neural network, with 2.6 million parameters performing millions of calculations in parallel on the GPU's 1024 CUDA cores
3. The output is a list of detected objects, each with:
   - **Class name:** what it is (e.g., "person", "car", "chair")
   - **Confidence:** how sure the AI is (e.g., 92%)
   - **Bounding box:** where in the image it is (x, y coordinates of the rectangle corners)

For example, one frame might produce:
```
person,  confidence=92%, box=(120, 50) to (380, 450)
chair,   confidence=67%, box=(500, 200) to (600, 400)
```

### Step 3: Priority Engine Decides What to Say

If NaviGuide announced every single detection, the user would be overwhelmed with constant talking. Instead, a **priority engine** decides what's most important to announce.

It calculates a **priority score** for each detection:

```
priority score = danger level  x  closeness  x  confidence
```

Let's break this down:

**Danger Level (1 to 5)** -- Pre-assigned to each object type:
- Level 5 (most dangerous): person, car, bus, truck, bicycle, motorcycle, train
- Level 4: fire hydrant, stop sign, dog, horse
- Level 3: bench, chair, traffic light, dining table, potted plant, skateboard
- Level 2: bottle, knife, scissors, refrigerator
- Level 1 (least dangerous): TV, laptop, book, clock, cup

**Closeness** -- Estimated by how much of the image the object takes up. A person right in front of you fills most of the camera frame. A person far away is just a small figure.
- Takes up >60% of the image height = **very close**
- Takes up >35% = **close**
- Takes up >15% = **nearby**
- Takes up <=15% = **far**

**Direction** -- Determined by where the object's center is horizontally:
- Left third of the image = **"left"**
- Middle third = **"ahead"**
- Right third = **"right"**

**Example calculation:**
A car (danger=5) that's close (closeness=0.4) with 85% confidence:
`5 x 0.4 x 0.85 = 1.70 priority score`

A clock (danger=1) that's far (closeness=0.10) with 70% confidence:
`1 x 0.10 x 0.70 = 0.07 priority score`

The car gets announced first because 1.70 >> 0.07.

**Cooldown timers** prevent the same object from being announced over and over. After announcing "person ahead," NaviGuide waits 1.5 seconds before saying it again (or 3 seconds for farther objects). This prevents annoying repetition while still keeping you updated.

Only the **top 3** highest-priority objects are announced per cycle.

### Step 4: Speaker Announces the Results

The top-priority detections are converted into natural English phrases:

| How Close? | What You Hear |
|---|---|
| Very close | **"Warning!** person ahead, very close" |
| Close | "car left, close" |
| Nearby | "bench right" |
| Far | "traffic light ahead, far" |

These messages are spoken out loud using a program called **espeak**, which is a **text-to-speech (TTS)** engine -- it converts written text into spoken words. espeak runs in a separate background process so that speaking doesn't slow down the camera and AI (they keep running at 40 FPS even while a message is being spoken).

Messages are placed in a **queue** (a waiting line, like a line at a cafeteria). The queue holds up to 5 messages. If new detections come in faster than espeak can speak them, the oldest waiting messages are dropped -- because by the time they'd be spoken, the information would be outdated anyway.

---

## System Architecture Diagram

```
+------------------+     +-------------------+     +---------------------+
|                  |     |                   |     |                     |
|   USB Camera     |---->|   YOLO11n AI      |---->|  Priority Engine    |
|                  |     |   (on GPU)        |     |                     |
|  Takes 58 photos |     |  Identifies all   |     | Ranks objects by:   |
|  per second      |     |  objects in each  |     |  - Danger level     |
|                  |     |  photo in 25ms    |     |  - How close        |
+------------------+     +-------------------+     |  - Direction        |
                                                   |  - Confidence       |
                                                   +----------+----------+
                                                              |
                                                    Top 3 most important
                                                              |
                                                              v
                                                   +---------------------+
                                                   |                     |
                                                   |   Audio Speaker     |
                                                   |                     |
                                                   | Speaks warnings     |
                                                   | like: "Warning!     |
                                                   |  person ahead,      |
                                                   |  very close"        |
                                                   +---------------------+
```

---

## What You Need to Build This

### Required Parts

| Part | What It Is | Approximate Cost |
|---|---|---|
| **NVIDIA Jetson Orin Nano** | The AI computer (brain of the system) | $249 |
| **USB Camera** | Any standard webcam that supports MJPEG | $15-50 |
| **Speaker or Headphones** | To hear the announcements (3.5mm plug, USB, or Bluetooth) | $10-30 |
| **microSD Card (16GB+)** | Storage for the operating system and software | $8-15 |
| **USB-C Power Supply** | To power the Jetson (5V/3A or more) | $10-20 |

**Total cost: approximately $300-365**

### Recommended for Wearing It Around

| Part | Why |
|---|---|
| **Wide-angle camera** (120+ degree lens) | Sees more of the world without turning your head |
| **Bone-conduction headphones** | These rest on your cheekbones instead of covering your ears, so you can still hear traffic and people around you -- critical for safety |
| **USB-C battery pack** (65W, 100Wh) | Gives you 4-6 hours of portable use |
| **3D-printed case** | Mount the Jetson and camera on your chest or belt |

---

## Project File Structure

Here's what each file in the project does:

```
naviguide/
|
+-- config/
|   +-- config.yaml            <-- Settings file (camera, AI, audio settings)
|
+-- models/
|   +-- yolo11n.engine         <-- The trained AI brain (generated during setup)
|
+-- scripts/
|   +-- setup_jetson.sh        <-- Run once to install everything
|   +-- export_model.py        <-- Converts the AI model to run fast on Jetson
|
+-- src/
|   +-- main.py                <-- The main program (runs the whole pipeline)
|   +-- camera.py              <-- Controls the camera (with auto-reconnect)
|   +-- detector.py            <-- Runs the YOLO AI model on images
|   +-- object_prioritizer.py  <-- Decides which objects are most important
|   +-- audio_feedback.py      <-- Converts detections to spoken words
|
+-- requirements.txt           <-- List of software libraries needed
+-- README.md                  <-- Technical documentation
+-- README-student.md          <-- This file! (student-friendly version)
```

### What Each Module Does

| File | Job | Analogy |
|---|---|---|
| `main.py` | Runs the whole show -- connects all the pieces and runs the detect-prioritize-speak loop | The **manager** who coordinates everyone |
| `camera.py` | Takes photos from the camera, handles disconnections | The **eyes** |
| `detector.py` | Runs the YOLO AI on each photo, finds objects | The **visual cortex** (part of your brain that recognizes objects) |
| `object_prioritizer.py` | Ranks objects by danger and distance, prevents repeating | The **decision-maker** who decides what's worth mentioning |
| `audio_feedback.py` | Converts text to speech and plays it | The **voice** |

---

## How to Set It Up

### What You Need Before Starting

- NVIDIA Jetson Orin Nano with JetPack 6.x installed (this is the operating system -- your teacher or mentor can help with this)
- USB camera plugged in
- Speaker or headphones connected
- Internet connection (only needed during setup to download software)

### Automatic Setup (Easiest)

Open a terminal (command prompt) on the Jetson and type:

```bash
git clone <repository-url> naviguide
cd naviguide
bash scripts/setup_jetson.sh
```

This will:
1. Install the text-to-speech program (espeak)
2. Set up a Python environment (a sandboxed area for our software)
3. Install PyTorch with GPU support (the AI framework)
4. Download the YOLO11n model and convert it for the Jetson GPU (~10 minutes)

### Manual Setup (If Automatic Fails)

```bash
# Install text-to-speech and other system tools
sudo apt-get update
sudo apt-get install -y espeak python3-pip python3-venv libopencv-dev

# Create a Python environment
cd naviguide
python3 -m venv venv --system-site-packages
source venv/bin/activate

# Install the AI framework (NVIDIA's special Jetson version)
pip install --no-cache \
  https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl

# Install other needed libraries
pip install "numpy<2" "opencv-python<4.11"
pip install "onnx>=1.12.0,<2.0.0" "onnxslim>=0.1.71"
pip install -r requirements.txt

# Download and convert the AI model (takes ~10 minutes)
python scripts/export_model.py

# Test that the GPU works
python -c "import torch; print('GPU working:', torch.cuda.is_available())"
# Should print: GPU working: True
```

---

## How to Run It

### Audio-Only Mode (For Actual Use)

```bash
source venv/bin/activate
python src/main.py
```

This is the mode you'd use in real life. The Jetson just speaks through the speaker -- no screen needed.

### Display Mode (For Testing and Demos)

```bash
python src/main.py --display
```

This opens a window showing the camera feed with green rectangles drawn around detected objects and labels showing what they are. Great for presentations and debugging. Press `q` to quit.

### What You'll See in the Terminal

```
2026-02-08 04:25:54 [camera] INFO: Camera opened (source=1, 640x480)
2026-02-08 04:25:54 [naviguide] INFO: NaviGuide running. Press Ctrl+C to stop.
2026-02-08 04:25:55 [naviguide] INFO: [DETECT] person conf=92% dir=ahead dist=very close priority=3.56
2026-02-08 04:25:55 [audio_feedback] INFO: [QUEUED] Warning! person ahead, very close
2026-02-08 04:25:57 [audio_feedback] INFO: [SPEAKING] Warning! person ahead, very close
2026-02-08 04:25:59 [audio_feedback] INFO: [SPOKEN] Warning! person ahead, very close
2026-02-08 04:25:58 [naviguide] INFO: FPS: 42.2 | Detections: 1
```

Each line tells you exactly what's happening:
- `[DETECT]` = an object was found by the AI
- `[QUEUED]` = the announcement is waiting to be spoken
- `[SPEAKING]` = espeak is saying the words right now
- `[SPOKEN]` = the announcement finished playing
- `FPS: 42.2` = processing 42.2 frames per second

---

## Settings You Can Change

All settings are in one file: `config/config.yaml`. Here are the important ones:

```yaml
camera:
  source: 0          # Which camera to use (0 = first camera found)
  width: 640          # Image width in pixels
  height: 480         # Image height in pixels

detector:
  confidence_threshold: 0.4   # Only announce objects the AI is 40%+ sure about
  img_size: 640               # Size of image fed to the AI

prioritizer:
  cooldown_seconds: 3.0       # Wait 3 seconds before re-announcing a far object
  close_cooldown_seconds: 1.5 # Wait only 1.5 seconds for close objects
  max_announcements: 3        # Only say the top 3 most important things

audio:
  speech_rate: 175    # How fast the voice talks (words per minute)
  volume: 100         # How loud (0 to 200)
```

### Easy Tweaks

| What You Want | What to Change |
|---|---|
| Detect more objects (but more false alarms) | Lower `confidence_threshold` to `0.25` |
| Fewer false alarms (but might miss some objects) | Raise `confidence_threshold` to `0.5` |
| Less talking | Raise `cooldown_seconds` to `5.0` or lower `max_announcements` to `2` |
| Faster alerts for nearby danger | Lower `close_cooldown_seconds` to `1.0` |
| Faster speaking voice | Raise `speech_rate` to `200` or higher |

---

## Performance Numbers

These are real measurements from our Jetson Orin Nano:

| What We Measured | Result | What It Means |
|---|---|---|
| **Frames per second** | 38-42 FPS | Analyzes 38-42 photos every second |
| **Time per frame** | ~25 milliseconds | Each photo takes 0.025 seconds to analyze |
| **Camera speed** | 58 FPS | Camera can capture 58 photos/sec (faster than AI needs) |
| **AI model size** | 8.6 MB | Tiny! Fits easily in memory |
| **GPU memory used** | ~14 MB | Uses very little of the 8 GB available |
| **Power usage** | 7-15 watts | A phone charger provides enough power |
| **First-time setup** | ~10 minutes | One-time conversion of AI model for the GPU |
| **Startup time** | <2 seconds | Ready to go almost instantly after first setup |

**For context:** Movies play at 24 frames per second. NaviGuide processes nearly twice that many frames, meaning it can spot a new obstacle and warn you about it faster than a movie can show the next scene.

---

## Common Problems and Fixes

### "Camera not found"

**What happened:** The camera is plugged into a different USB port, or the computer assigned it a different number.

**Fix:** NaviGuide auto-scans for cameras on startup. If it still can't find one, check that the camera is plugged in:
```bash
ls /dev/video*
```
This lists all connected cameras. If you see `video1` instead of `video0`, NaviGuide should find it automatically.

### "Torch not compiled with CUDA enabled"

**What happened:** The wrong version of PyTorch was installed -- the regular version that doesn't know how to use the GPU.

**Fix:** Install NVIDIA's special Jetson version:
```bash
pip uninstall torch
pip install --no-cache \
  https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
```

### "NumPy version error"

**What happened:** A library version conflict.

**Fix:**
```bash
pip install "numpy<2"
```

### No sound coming out

**Fix checklist:**
1. Is espeak installed? Test: `espeak "hello"`
2. Are speakers/headphones plugged in?
3. Is the volume turned up? Run: `pactl set-sink-volume @DEFAULT_SINK@ 100%`

### Only getting 10 FPS instead of 40

**What happened:** The camera is sending uncompressed video instead of MJPEG-compressed video. NaviGuide normally forces MJPEG mode, but some cameras don't support it.

**Fix:** Try a different USB camera that supports MJPEG format.

---

## What's Next? (Future Plans)

- [ ] **Add stairs and doors detection** -- Train the AI on additional photos so it can recognize stairs, doors, curbs, and handrails
- [ ] **Measure real distances** -- Instead of "close" and "far," tell the user "3 meters ahead" using depth estimation AI
- [ ] **Voice commands** -- Let users ask "What's in front of me?" and get a detailed scene description
- [ ] **Vibration feedback** -- Add a small vibrating motor that buzzes differently for left, right, and ahead obstacles (useful in noisy environments where audio is hard to hear)
- [ ] **GPS navigation** -- Combine object detection with maps for turn-by-turn walking directions
- [ ] **Multiple cameras** -- Add side cameras for a wider field of view
- [ ] **Phone app** -- A companion app for caregivers to remotely check the system's status

---

## Glossary

A quick reference for all the technical terms used in this document:

| Term | Simple Explanation |
|---|---|
| **AI (Artificial Intelligence)** | Computer programs that can learn from data and make decisions, similar to how humans learn from experience |
| **Bounding Box** | A rectangle drawn around a detected object in an image to show where it is |
| **COCO Dataset** | A collection of 118,000 labeled photos used to train AI models. "COCO" stands for Common Objects in Context |
| **Confidence Score** | A percentage (0-100%) showing how sure the AI is about a detection. Higher = more confident |
| **CPU (Central Processing Unit)** | The main processor in a computer. Good at complex tasks but handles them one at a time |
| **CUDA** | NVIDIA's programming system that lets software use the GPU for calculations |
| **Edge AI** | Running AI directly on a local device (like our Jetson) instead of sending data to the cloud |
| **espeak** | A free text-to-speech program that converts written text into spoken words |
| **FP16 / FP32** | Ways of storing numbers in a computer. FP16 uses half the memory of FP32 but is slightly less precise |
| **FPS (Frames Per Second)** | How many images the system processes per second. Higher = smoother and faster detection |
| **GPU (Graphics Processing Unit)** | A processor with thousands of simple cores that can work in parallel. Originally for graphics, now used for AI |
| **Inference** | The process of running a trained AI model on new data to get predictions |
| **JetPack** | NVIDIA's software package for Jetson that includes the operating system and AI tools |
| **Jetson** | A family of small, low-power computers made by NVIDIA, designed for AI at the edge |
| **MJPEG** | A video format where each frame is compressed as a JPEG image. Reduces data size for faster transfer over USB |
| **mAP (mean Average Precision)** | A standard measurement of how accurate an object detection model is (higher = better) |
| **Model** | A file containing the learned parameters (numbers) of a neural network |
| **Neural Network** | A type of AI program loosely inspired by the human brain, made of layers of connected nodes |
| **NMS (Non-Maximum Suppression)** | A step that removes duplicate detections of the same object (when the AI draws 3 boxes around one car, NMS keeps only the best one) |
| **ONNX** | A universal file format for AI models that works across different platforms |
| **Parameters** | The millions of adjustable numbers inside a neural network that are learned during training |
| **Pixel** | One tiny dot of color in a digital image. A 640x480 image has 307,200 pixels |
| **PyTorch** | A popular software framework for building and training AI models, made by Meta (Facebook) |
| **TensorRT** | NVIDIA's tool for making AI models run much faster on NVIDIA GPUs |
| **Tensor Cores** | Special processors inside NVIDIA GPUs that are specifically designed for AI math |
| **TOPS (Trillion Operations Per Second)** | A measure of how many calculations a processor can do per second |
| **TTS (Text-to-Speech)** | Technology that converts written text into spoken audio |
| **V4L2 (Video4Linux2)** | The Linux system for communicating with cameras |
| **YOLO (You Only Look Once)** | A family of fast AI models for detecting objects in images in a single pass |
