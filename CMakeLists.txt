cmake_minimum_required(VERSION 3.16)
project(mask_ofa LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-linux-x64-gpu-1.19.2"
    CACHE PATH "ONNX Runtime install prefix")
option(MASK_OFA_USE_CUDA "Enable CUDA execution provider" ON)
option(MASK_OFA_USE_NVIDIA_OFA "Enable NVIDIA Optical Flow (requires OpenCV CUDA build)" ON)
set(DEFAULT_MODEL_PATH "/home/quidich/Downloads/seg_v8m_1312_sep22_iter15.onnx" CACHE FILEPATH "Default ONNX model path")

if(MASK_OFA_USE_NVIDIA_OFA)
    if(NOT OpenCV_DIR)
        set(OpenCV_DIR "/usr/local/lib/cmake/opencv4" CACHE PATH "OpenCV with CUDA modules" FORCE)
    endif()
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio calib3d)
if(MASK_OFA_USE_NVIDIA_OFA)
    find_package(OpenCV REQUIRED COMPONENTS cudaoptflow cudawarping cudaarithm cudaimgproc)
endif()
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)

set(IMGUI_DIR "${CMAKE_SOURCE_DIR}/third_party/imgui")

add_library(ort_mask_infer STATIC
    src/ort_mask_infer.cpp
)

target_include_directories(ort_mask_infer PUBLIC
    ${CMAKE_SOURCE_DIR}/src
    ${ONNXRUNTIME_ROOT}/include
)

target_link_directories(ort_mask_infer PUBLIC ${ONNXRUNTIME_ROOT}/lib)
target_link_libraries(ort_mask_infer PUBLIC onnxruntime)

if(MASK_OFA_USE_CUDA)
    target_compile_definitions(ort_mask_infer PUBLIC MASK_OFA_USE_CUDA=1)
endif()

add_executable(mask_ofa
    src/main.cpp
    src/yolo_seg_detector.cpp
    src/inference_log.cpp
    src/nv_of_flow.cpp
    src/bg_homography.cpp
    src/frozen_mask.cpp
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(mask_ofa PRIVATE
    src
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
)

target_link_libraries(mask_ofa PRIVATE
    ort_mask_infer
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
    opencv_videoio
    opencv_calib3d
    glfw
    OpenGL::GL
)

if(MASK_OFA_USE_NVIDIA_OFA)
    target_link_libraries(mask_ofa PRIVATE
        opencv_cudaoptflow
        opencv_cudawarping
        opencv_cudaarithm
        opencv_cudaimgproc
    )
    target_compile_definitions(mask_ofa PRIVATE MASK_OFA_USE_NVIDIA_OFA=1)
endif()

target_compile_definitions(mask_ofa PRIVATE
    IMGUI_IMPL_OPENGL_LOADER_GLAD=0
)

set_target_properties(mask_ofa ort_mask_infer PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib;/usr/local/lib"
    INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib;/usr/local/lib"
)

message(STATUS "OpenCV: ${OpenCV_VERSION}")
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_ROOT}")
message(STATUS "CUDA inference: ${MASK_OFA_USE_CUDA}")
message(STATUS "NVIDIA OFA: ${MASK_OFA_USE_NVIDIA_OFA}")
message(STATUS "Default model: ${DEFAULT_MODEL_PATH}")
