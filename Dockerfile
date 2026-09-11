# mask_OFA — CUDA + OpenCV (CUDA modules) + ONNX Runtime GPU build/runtime image
#
# Build (first build compiles OpenCV with CUDA; expect a long wait):
#   docker build -t mask_ofa .
#
# Faster rebuilds after OpenCV is cached:
#   docker build -t mask_ofa .
#
# Optional NVIDIA Optical Flow SDK (for NvidiaOpticalFlow_2_0):
#   unpack the SDK into third_party/nv_optical_flow_sdk/ then rebuild.
#
# Run with GPU + host display:
#   xhost +local:docker
#   docker run --rm --gpus all \
#     -e DISPLAY=$DISPLAY \
#     -v /tmp/.X11-unix:/tmp/.X11-unix \
#     -v "$PWD/models:/models:ro" \
#     -v "$PWD/videos:/videos:ro" \
#     mask_ofa --model /models/seg.onnx --video /videos/clip.mp4

ARG CUDA_IMAGE=nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
ARG OPENCV_VERSION=4.10.0
ARG ONNXRUNTIME_VERSION=1.19.2
ARG CMAKE_BUILD_PARALLEL_LEVEL=8

############################
# Stage 1: OpenCV + CUDA   #
############################
FROM ${CUDA_IMAGE} AS opencv-cuda

ARG OPENCV_VERSION
ARG CMAKE_BUILD_PARALLEL_LEVEL
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        pkg-config \
        ca-certificates \
        libgtk-3-dev \
        libavcodec-dev \
        libavformat-dev \
        libswscale-dev \
        libv4l-dev \
        libxvidcore-dev \
        libx264-dev \
        libtbb-dev \
        libjpeg-dev \
        libpng-dev \
        libtiff-dev \
        libopenexr-dev \
        libgstreamer1.0-dev \
        libgstreamer-plugins-base1.0-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp/opencv-src
RUN git clone --depth 1 --branch "${OPENCV_VERSION}" https://github.com/opencv/opencv.git \
 && git clone --depth 1 --branch "${OPENCV_VERSION}" https://github.com/opencv/opencv_contrib.git

# Placeholder is fine; real SDK files enable NvidiaOpticalFlow_2_0 at configure time.
COPY third_party/nv_optical_flow_sdk/ /opt/nvidia_optical_flow_sdk/

WORKDIR /tmp/opencv-src/build
RUN OF_ARGS=""; \
    if [ -f /opt/nvidia_optical_flow_sdk/nvOpticalFlowCommon.h ] \
       || [ -f /opt/nvidia_optical_flow_sdk/include/nvOpticalFlowCommon.h ]; then \
      OF_ARGS="-D NVIDIA_OPTICAL_FLOW_SDK_PATH=/opt/nvidia_optical_flow_sdk"; \
    fi; \
    cmake ../opencv \
      -D CMAKE_BUILD_TYPE=Release \
      -D CMAKE_INSTALL_PREFIX=/usr/local \
      -D OPENCV_EXTRA_MODULES_PATH=/tmp/opencv-src/opencv_contrib/modules \
      -D BUILD_LIST=core,imgproc,imgcodecs,videoio,calib3d,highgui,cudaarithm,cudawarping,cudaimgproc,cudaoptflow,cudev \
      -D WITH_CUDA=ON \
      -D WITH_CUDNN=ON \
      -D OPENCV_DNN_CUDA=OFF \
      -D ENABLE_FAST_MATH=ON \
      -D CUDA_FAST_MATH=ON \
      -D WITH_CUBLAS=ON \
      -D WITH_TBB=ON \
      -D WITH_OPENMP=ON \
      -D WITH_GSTREAMER=ON \
      -D WITH_GTK=ON \
      -D BUILD_TESTS=OFF \
      -D BUILD_PERF_TESTS=OFF \
      -D BUILD_EXAMPLES=OFF \
      -D BUILD_opencv_apps=OFF \
      -D BUILD_opencv_python3=OFF \
      -D BUILD_opencv_java=OFF \
      -D OPENCV_GENERATE_PKGCONFIG=ON \
      ${OF_ARGS} \
 && cmake --build . --parallel "${CMAKE_BUILD_PARALLEL_LEVEL}" \
 && cmake --install . \
 && ldconfig \
 && rm -rf /tmp/opencv-src

############################
# Stage 2: build mask_ofa  #
############################
FROM ${CUDA_IMAGE} AS build

ARG ONNXRUNTIME_VERSION
ARG CMAKE_BUILD_PARALLEL_LEVEL
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        pkg-config \
        wget \
        ca-certificates \
        libglfw3-dev \
        libgl1-mesa-dev \
        libx11-dev \
        libxi-dev \
        libxcursor-dev \
        libxinerama-dev \
        libxrandr-dev \
        libgtk-3-0 \
        libavcodec-dev \
        libavformat-dev \
        libswscale-dev \
        libgstreamer1.0-0 \
        libgstreamer-plugins-base1.0-0 \
        # OpenCV shared-lib deps used when linking mask_ofa
        libtbb12 \
        libtbb-dev \
        libopenexr25 \
        libopenexr-dev \
        libjpeg-turbo8 \
        libpng16-16 \
        libtiff5 \
        libwebp7 \
        libilmbase25 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=opencv-cuda /usr/local /usr/local
RUN ldconfig

WORKDIR /opt/mask_OFA

RUN wget -q "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION}.tgz" \
 && mkdir -p third_party \
 && tar -xzf "onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION}.tgz" -C third_party \
 && rm "onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION}.tgz"

COPY CMakeLists.txt ./
COPY src ./src
COPY third_party/imgui ./third_party/imgui

RUN cmake -S . -B build \
      -D CMAKE_BUILD_TYPE=Release \
      -D MASK_OFA_USE_CUDA=ON \
      -D MASK_OFA_USE_NVIDIA_OFA=ON \
      -D OpenCV_DIR=/usr/local/lib/cmake/opencv4 \
      -D ONNXRUNTIME_ROOT=/opt/mask_OFA/third_party/onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION} \
      -D DEFAULT_MODEL_PATH=/models/model.onnx \
 && cmake --build build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL}"

############################
# Stage 3: runtime image   #
############################
FROM ${CUDA_RUNTIME_IMAGE} AS runtime

ARG ONNXRUNTIME_VERSION
ENV DEBIAN_FRONTEND=noninteractive \
    LD_LIBRARY_PATH=/usr/local/lib:/opt/mask_OFA/third_party/onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION}/lib:${LD_LIBRARY_PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglfw3 \
        libgl1 \
        libglib2.0-0 \
        libgtk-3-0 \
        libx11-6 \
        libxi6 \
        libxcursor1 \
        libxinerama1 \
        libxrandr2 \
        libavcodec58 \
        libavformat58 \
        libswscale5 \
        libgstreamer1.0-0 \
        libgstreamer-plugins-base1.0-0 \
        libtbb12 \
        libopenexr25 \
        libilmbase25 \
        libjpeg-turbo8 \
        libpng16-16 \
        libtiff5 \
        libwebp7 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=opencv-cuda /usr/local/lib/ /usr/local/lib/
COPY --from=opencv-cuda /usr/local/include/ /usr/local/include/
COPY --from=opencv-cuda /usr/local/share/opencv4/ /usr/local/share/opencv4/
COPY --from=build /opt/mask_OFA/build/mask_ofa /usr/local/bin/mask_ofa
COPY --from=build /opt/mask_OFA/third_party/onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION} \
                  /opt/mask_OFA/third_party/onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION}

RUN ldconfig \
 && mkdir -p /models /videos /data /logs

WORKDIR /data
ENTRYPOINT ["mask_ofa"]
CMD ["--help"]
