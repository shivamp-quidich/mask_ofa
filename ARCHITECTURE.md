# mask_OFA Architecture and Requirements

## Overview

`mask_OFA` is a C++ desktop application for:

- running YOLO-based instance segmentation on players
- estimating camera/background motion with NVIDIA Optical Flow
- anchoring selected masks to the scene with a cumulative homography
- previewing the result in a Dear ImGui + GLFW window

The executable target is `mask_ofa`.

## High-Level Pipeline

1. Acquire a frame from image, video, or webcam input.
2. Run YOLO segmentation through ONNX Runtime.
3. Build per-player detections containing:
   - bounding box
   - confidence
   - segmentation mask in box coordinates
4. If a player is selected:
   - build an exclusion mask for the player
   - estimate background motion with NVIDIA OFA
   - fit/update background homography
   - warp stored masks into the current frame
5. Render overlays and controls in the GLFW / ImGui UI.

## Main Components

### `src/main.cpp`

Application entry point and UI orchestration.

Responsibilities:

- initialize GLFW, OpenGL, and Dear ImGui
- manage detector startup and frame sources
- run the main loop
- handle keyboard and mouse interaction
- maintain selected-player state
- maintain stored scene-anchored masks
- call detection, optical flow, homography, and rendering paths

### `src/yolo_seg_detector.h` and `src/yolo_seg_detector.cpp`

YOLO segmentation wrapper.

Responsibilities:

- letterbox input frames
- preprocess images into model tensors
- run segmentation inference
- decode boxes and masks
- apply NMS
- draw live detection boxes and masks

`Detection` is the core data structure exchanged with the rest of the app.

### `src/ort_mask_infer.h` and `src/ort_mask_infer.cpp`

Low-level ONNX Runtime inference layer.

Responsibilities:

- create and own the ONNX Runtime session
- optionally enable the CUDA execution provider
- expose a C-style interface used by `YoloSegDetector`
- run inference and return raw detection/prototype tensors

### `src/nv_of_flow.h` and `src/nv_of_flow.cpp`

Background motion correspondence generation.

Responsibilities:

- run NVIDIA Optical Flow when enabled
- exclude selected-player pixels from background motion sampling
- convert dense flow into sparse background correspondences

### `src/bg_homography.h` and `src/bg_homography.cpp`

Background homography estimation and validation.

Responsibilities:

- estimate homography from background correspondences
- validate the estimate using inlier counts and motion constraints
- provide fallback behavior when estimation is rejected

### `src/frozen_mask.h` and `src/frozen_mask.cpp`

Scene-anchored mask tracking utilities.

Responsibilities:

- capture the initial selected mask
- accumulate accepted homographies over time
- warp masks from capture-time coordinates into current-frame coordinates
- draw frozen-mask overlays and contours

## Stored Mask Behavior

The application currently stores scene-anchored masks using:

- a full-frame binary mask
- the segmented source pixels inside that mask
- the cumulative homography at capture time

At render time, each stored mask is transformed using:

`current_H * inverse(capture_H)`

This keeps the stored segmented cutout aligned to the background scene rather than to the moving player.

## UI and Interaction

The preview window is built with Dear ImGui and GLFW.

Current UI responsibilities include:

- source loading
- detector thresholds
- visualization toggles
- optical flow and homography diagnostics
- player selection
- playback controls

Keyboard controls include at least:

- `Space` for pause/resume
- `Left` and `Right` for frame stepping when paused
- `R` for restart
- `Q` for quit

## Build Requirements

Minimum toolchain and libraries inferred from `CMakeLists.txt`:

- CMake `3.16+`
- C++17 compiler
- OpenCV with modules:
  - `core`
  - `imgproc`
  - `imgcodecs`
  - `videoio`
  - `calib3d`
- GLFW3
- OpenGL
- ONNX Runtime GPU package under:
  - `third_party/onnxruntime-linux-x64-gpu-1.19.2`

Optional build features:

- `MASK_OFA_USE_CUDA=ON`
  - enables ONNX Runtime CUDA execution provider
- `MASK_OFA_USE_NVIDIA_OFA=ON`
  - enables NVIDIA Optical Flow path
  - requires OpenCV CUDA modules:
    - `cudaoptflow`
    - `cudawarping`
    - `cudaarithm`

## Runtime Requirements

- a valid YOLO segmentation ONNX model
- OpenGL-capable desktop environment
- video file, image file, or webcam source

For best performance:

- NVIDIA GPU for ONNX Runtime CUDA execution
- NVIDIA GPU and compatible driver stack for OFA
- OpenCV build that includes CUDA optical flow support

## Source Tree

```text
src/
  main.cpp
  yolo_seg_detector.*
  ort_mask_infer.*
  nv_of_flow.*
  bg_homography.*
  frozen_mask.*
```

## Notes

- The detector is loaded asynchronously so the UI can appear before the model is ready.
- If CUDA or OFA is unavailable, behavior depends on the corresponding build flags and runtime availability.
- The codebase is centered around a single executable, with functional separation by module rather than by service boundaries.
