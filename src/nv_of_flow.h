#pragma once

#include <opencv2/core.hpp>

#include <vector>

struct Detection;

struct OpticalFlowOptions {
    int ofa_grid_size = 4;
    int sample_step_px = 8;
    int mask_dilation_px = 8;
    float min_flow_magnitude = 0.1f;
};

// Full-frame binary mask for the selected player (optionally dilated).
cv::Mat buildExcludedPlayerMask(const cv::Size& frame_size, const Detection& detection,
                                int dilation_px);

class NvOFFlowEngine {
public:
    NvOFFlowEngine();
    ~NvOFFlowEngine();

    NvOFFlowEngine(const NvOFFlowEngine&) = delete;
    NvOFFlowEngine& operator=(const NvOFFlowEngine&) = delete;

    bool available() const { return available_; }
    const OpticalFlowOptions& options() const { return options_; }
    void setOptions(const OpticalFlowOptions& options) { options_ = options; }

    void reset();

    bool computeBackgroundCorrespondences(const cv::Mat& prev_frame, const cv::Mat& curr_frame,
                                          const cv::Mat& excluded_mask,
                                          std::vector<cv::Point2f>& src_pts,
                                          std::vector<cv::Point2f>& dst_pts);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    OpticalFlowOptions options_;
    bool available_ = false;
};

bool computeBackgroundCorrespondences(const cv::Mat& prev_frame, const cv::Mat& curr_frame,
                                      const cv::Mat& excluded_mask,
                                      std::vector<cv::Point2f>& src_pts,
                                      std::vector<cv::Point2f>& dst_pts,
                                      NvOFFlowEngine& engine);
