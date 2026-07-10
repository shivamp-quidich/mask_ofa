#include "inference_log.h"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

InferenceLogger::InferenceLogger(std::string log_dir) : log_dir_(std::move(log_dir)) {
    std::error_code ec;
    fs::create_directories(log_dir_, ec);
    if (ec) {
        std::cerr << "InferenceLogger: failed to create " << log_dir_ << ": " << ec.message()
                  << '\n';
    }
}

const char* InferenceLogger::device_name(ComputeDevice device) {
    return device == ComputeDevice::GPU ? "GPU" : "CPU";
}

void InferenceLogger::write(const InferenceFrameLog& entry) {
    const int id = entry.frame_id > 0 ? entry.frame_id : ++next_id_;

    std::ostringstream filename;
    filename << log_dir_ << "/inference_" << std::setw(6) << std::setfill('0') << id << ".log";

    std::ofstream out(filename.str());
    if (!out) {
        std::cerr << "InferenceLogger: failed to open " << filename.str() << '\n';
        return;
    }

    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);

    out << "mask_OFA full-pipeline device/timing log\n";
    out << "timestamp: " << std::put_time(std::localtime(&t), "%Y-%m-%d %H:%M:%S") << '\n';
    out << "frame_id: " << id << '\n';
    out << "onnx_execution_provider: " << (entry.uses_cuda ? "CUDA (GPU)" : "CPU") << '\n';
    out << "input_size: " << entry.input_size << '\n';
    out << "detections: " << entry.detection_count << '\n';
    out << "note: FPS uses full pipeline wall time (YOLO + OFA + homography + render),\n";
    out << "      not YOLO-only. UI sleep / glfwSwapBuffers are excluded.\n";
    out << '\n';
    out << std::left << std::setw(28) << "operation" << std::setw(8) << "device" << "time_ms\n";
    out << std::string(48, '-') << '\n';

    for (const auto& stage : entry.stages) {
        out << std::left << std::setw(28) << stage.name << std::setw(8)
            << device_name(stage.device) << std::fixed << std::setprecision(3) << stage.ms << '\n';
    }

    out << std::string(48, '-') << '\n';
    out << std::left << std::setw(28) << "total_pipeline" << std::setw(8) << "-" << std::fixed
        << std::setprecision(3) << entry.total_ms << '\n';

    const double fps = (entry.total_ms > 0.0) ? (1000.0 / entry.total_ms) : 0.0;
    out << std::left << std::setw(28) << "fps" << std::setw(8) << "-" << std::fixed
        << std::setprecision(2) << fps << '\n';

    std::cout << "[frame #" << id << "] " << std::fixed << std::setprecision(1) << fps
              << " FPS | total " << entry.total_ms << " ms | EP="
              << (entry.uses_cuda ? "CUDA" : "CPU");
    for (const auto& stage : entry.stages) {
        std::cout << " | " << stage.name << "=" << std::setprecision(1) << stage.ms << "ms("
                  << device_name(stage.device) << ")";
    }
    std::cout << '\n';
}
