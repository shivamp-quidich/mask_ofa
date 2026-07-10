# mask_OFA

C++ desktop app for YOLO player segmentation with NVIDIA Optical Flow–based background motion, so selected masks stay anchored to the scene instead of the moving player.

Preview UI: Dear ImGui + GLFW.

## Features

- YOLO instance segmentation via ONNX Runtime (CUDA optional)
- Background motion from NVIDIA Optical Flow (OpenCV CUDA)
- Cumulative homography to warp stored masks into the current frame
- Live preview with player selection and playback controls

See [ARCHITECTURE.md](ARCHITECTURE.md) for module layout and pipeline details.

## Requirements

- CMake 3.16+
- C++17 compiler
- OpenCV (with CUDA modules if building OFA support)
- GLFW3, OpenGL
- ONNX Runtime GPU package (see below)
- NVIDIA GPU + drivers for CUDA inference / Optical Flow

## Setup

```bash
git clone --recurse-submodules <repo-url> mask_OFA
cd mask_OFA
```

If you already cloned without submodules:

```bash
git submodule update --init --recursive
```

### ONNX Runtime

Download the Linux x64 GPU package and unpack it so this path exists:

```text
third_party/onnxruntime-linux-x64-gpu-1.19.2/
```

Or point CMake at another install:

```bash
cmake -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

### NVIDIA Optical Flow SDK (optional)

For `NvidiaOpticalFlow_2_0` in Docker/local OpenCV CUDA builds, unpack the SDK into:

```text
third_party/nv_optical_flow_sdk/
```

## Build

```bash
cmake -B build \
  -DMASK_OFA_USE_CUDA=ON \
  -DMASK_OFA_USE_NVIDIA_OFA=ON \
  -DDEFAULT_MODEL_PATH=/path/to/seg.onnx
cmake --build build --parallel
```

Disable CUDA or OFA if needed:

```bash
cmake -B build -DMASK_OFA_USE_CUDA=OFF -DMASK_OFA_USE_NVIDIA_OFA=OFF
```

## Run

```bash
./build/mask_ofa --model /path/to/seg.onnx --video /path/to/clip.mp4
./build/mask_ofa --model /path/to/seg.onnx --image /path/to/frame.jpg
./build/mask_ofa --model /path/to/seg.onnx --camera 0
```

### Controls

| Key | Action |
|-----|--------|
| Space | Pause / resume |
| Left / Right | Step one frame (when paused) |
| R | Restart video |
| Q | Quit |

Pause (or use an image), then click a player in the preview to select them.

## Docker

First build compiles OpenCV with CUDA and can take a long time.

```bash
docker build -t mask_ofa .
```

Run with GPU and host display:

```bash
xhost +local:docker
docker run --rm --gpus all \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/videos:/videos:ro" \
  mask_ofa --model /models/seg.onnx --video /videos/clip.mp4
```

## Source layout

```text
src/
  main.cpp              # app entry, UI, main loop
  yolo_seg_detector.*   # YOLO seg decode / NMS / draw
  ort_mask_infer.*      # ONNX Runtime session
  nv_of_flow.*          # NVIDIA Optical Flow correspondences
  bg_homography.*       # background homography
  frozen_mask.*         # scene-anchored mask warp / draw
  inference_log.*       # inference logging
```
