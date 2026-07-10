#pragma once

#include <opencv2/core.hpp>

#include <vector>

struct BackgroundHomographyConfig {
    int min_correspondences = 50;
    int min_inliers = 20;
    double min_inlier_ratio = 0.3;
    double ransac_threshold_px = 4.0;
    double max_iters = 400.0;
    double confidence = 0.95;
    // Cap points fed to findHomography (RANSAC cost scales with N).
    int max_correspondences = 800;
    // If previous H already explains this fraction of points, skip RANSAC.
    double reuse_inlier_ratio = 0.55;
    // Run a full findHomography at most every N accepted update() calls when
    // previous H is still above min_inlier_ratio.
    int full_estimate_interval = 2;
    double max_scale = 4.0;
    double min_scale = 0.25;
    double max_rotation_deg = 30.0;
    double max_perspective = 0.01;
};

// Estimate prev_frame -> curr_frame homography from background correspondences.
// Returns false when estimation or validation fails; H_bg is not modified on failure.
bool estimateBackgroundHomography(const std::vector<cv::Point2f>& src_pts,
                                  const std::vector<cv::Point2f>& dst_pts, cv::Mat& H_bg,
                                  std::vector<uchar>& inlier_mask,
                                  const BackgroundHomographyConfig& config = {});

class BackgroundHomographyTracker {
public:
    void reset();

    // Estimates homography; on failure reuses the last valid homography or identity.
    // H_bg is always set to the homography to use for this frame.
    bool update(const std::vector<cv::Point2f>& src_pts,
                const std::vector<cv::Point2f>& dst_pts, cv::Mat& H_bg,
                std::vector<uchar>& inlier_mask,
                const BackgroundHomographyConfig& config = {});

    bool has_valid_homography() const { return has_valid_; }
    bool last_estimate_accepted() const { return last_accepted_; }
    bool used_fallback() const { return last_used_fallback_; }
    bool reused_previous() const { return last_reused_previous_; }
    int last_inlier_count() const { return last_inlier_count_; }
    double last_inlier_ratio() const { return last_inlier_ratio_; }

private:
    cv::Mat last_valid_H_;
    bool has_valid_ = false;
    bool last_accepted_ = false;
    bool last_used_fallback_ = false;
    bool last_reused_previous_ = false;
    int last_inlier_count_ = 0;
    double last_inlier_ratio_ = 0.0;
    int frames_since_full_estimate_ = 0;
};
