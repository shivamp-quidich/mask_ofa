#pragma once

#include <string>
#include <vector>

enum class ComputeDevice { CPU, GPU };

struct InferenceStageTiming {
    std::string name;
    ComputeDevice device = ComputeDevice::CPU;
    double ms = 0.0;
};

struct InferenceFrameLog {
    int frame_id = 0;
    bool uses_cuda = false;
    int input_size = 0;
    int detection_count = 0;
    std::vector<InferenceStageTiming> stages;
    double total_ms = 0.0;  // full pipeline wall time used for FPS
};

// Writes one log file per inference call under log_dir (default: logs/inference).
// Also prints a short summary to stdout.
class InferenceLogger {
public:
    explicit InferenceLogger(std::string log_dir = "logs/inference");

    void write(const InferenceFrameLog& entry);

    static const char* device_name(ComputeDevice device);

private:
    std::string log_dir_;
    int next_id_ = 0;
};
