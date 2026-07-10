#pragma once

#include <opencv2/core.hpp>

struct Detection;

struct FrozenMaskOptions {
    int morphology_close_px = 3;
    int morphology_open_px = 2;
};

// Full-frame binary mask for a detection (no dilation).
cv::Mat buildFullFramePlayerMask(const cv::Size& frame_size, const Detection& detection);

class FrozenMaskTracker {
public:
    void reset();

    // Capture the mask at selection time and reset cumulative_H to identity.
    void initialize(const cv::Size& frame_size, const Detection& detection);

    bool active() const { return active_; }

    // Accumulate only when homography_accepted is true (skip on fallback frames).
    void updateCumulativeHomography(const cv::Mat& H_bg, bool homography_accepted);

    // Warp initial_mask into the current frame using cumulative_H.
    bool warpToCurrentFrame(const cv::Size& frame_size, cv::Mat& warped_mask,
                            const FrozenMaskOptions& options = {});

    const cv::Mat& cumulativeHomography() const { return cumulative_H_; }
    const cv::Mat& lastValidHomography() const { return last_valid_H_; }
    const cv::Mat& initialMask() const { return initial_mask_; }

private:
    cv::Mat initial_mask_;
    cv::Mat cumulative_H_;
    cv::Mat last_valid_H_;
    bool active_ = false;
};

// Alpha-blended scene-anchored mask overlay (BGR color).
void drawFrozenMask(cv::Mat& frame, const cv::Mat& frozen_mask, const cv::Scalar& color,
                    float alpha);

// Optional contour outline for debug visualization.
void drawFrozenMaskContour(cv::Mat& frame, const cv::Mat& frozen_mask, const cv::Scalar& color,
                           int thickness = 2);

inline const cv::Scalar kFrozenMaskColorBgr{255, 128, 0};  // blue
inline constexpr float kFrozenMaskDefaultAlpha = 0.55f;
