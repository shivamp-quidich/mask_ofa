#include "bg_homography.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace {

int countInliers(const cv::Mat& inliers) {
    if (inliers.empty()) {
        return 0;
    }
    int count = 0;
    for (int i = 0; i < inliers.rows; ++i) {
        if (inliers.at<uchar>(i, 0) != 0) {
            ++count;
        }
    }
    return count;
}

void matToInlierMask(const cv::Mat& inliers, std::vector<uchar>& inlier_mask) {
    inlier_mask.clear();
    if (inliers.empty()) {
        return;
    }
    inlier_mask.resize(static_cast<size_t>(inliers.rows));
    for (int i = 0; i < inliers.rows; ++i) {
        inlier_mask[static_cast<size_t>(i)] = inliers.at<uchar>(i, 0);
    }
}

bool validateHomography(const cv::Mat& H, int inlier_count, size_t num_points,
                        const BackgroundHomographyConfig& config) {
    if (H.empty() || H.rows != 3 || H.cols != 3) {
        return false;
    }
    if (inlier_count < config.min_inliers) {
        return false;
    }
    if (num_points > 0) {
        const double ratio = static_cast<double>(inlier_count) / static_cast<double>(num_points);
        if (ratio < config.min_inlier_ratio) {
            return false;
        }
    }

    const double h22 = H.at<double>(2, 2);
    if (!std::isfinite(h22) || std::abs(h22) < 1e-12) {
        return false;
    }

    const double inv = 1.0 / h22;
    const double h00 = H.at<double>(0, 0) * inv;
    const double h01 = H.at<double>(0, 1) * inv;
    const double h10 = H.at<double>(1, 0) * inv;
    const double h11 = H.at<double>(1, 1) * inv;
    const double h20 = H.at<double>(2, 0) * inv;
    const double h21 = H.at<double>(2, 1) * inv;

    const double scale_x = std::hypot(h00, h10);
    const double scale_y = std::hypot(h01, h11);
    const double scale = 0.5 * (scale_x + scale_y);
    if (scale > config.max_scale || scale < config.min_scale) {
        return false;
    }

    const double rotation_deg = std::abs(std::atan2(h10, h00) * 180.0 / CV_PI);
    if (rotation_deg > config.max_rotation_deg) {
        return false;
    }

    if (std::abs(h20) > config.max_perspective || std::abs(h21) > config.max_perspective) {
        return false;
    }

    return true;
}

cv::Mat identityHomography() {
    return cv::Mat::eye(3, 3, CV_64F);
}

void subsampleCorrespondences(const std::vector<cv::Point2f>& src_pts,
                              const std::vector<cv::Point2f>& dst_pts, int max_points,
                              std::vector<cv::Point2f>& src_out, std::vector<cv::Point2f>& dst_out) {
    src_out.clear();
    dst_out.clear();
    if (src_pts.size() != dst_pts.size() || src_pts.empty()) {
        return;
    }
    if (max_points <= 0 || static_cast<int>(src_pts.size()) <= max_points) {
        src_out = src_pts;
        dst_out = dst_pts;
        return;
    }

    std::vector<size_t> indices(src_pts.size());
    std::iota(indices.begin(), indices.end(), 0);
    // Deterministic stride subsample (stable across frames, cheap).
    const double step =
        static_cast<double>(src_pts.size()) / static_cast<double>(max_points);
    src_out.reserve(static_cast<size_t>(max_points));
    dst_out.reserve(static_cast<size_t>(max_points));
    for (int i = 0; i < max_points; ++i) {
        const size_t idx = static_cast<size_t>(i * step);
        src_out.push_back(src_pts[idx]);
        dst_out.push_back(dst_pts[idx]);
    }
}

int evaluateHomographyInliers(const cv::Mat& H, const std::vector<cv::Point2f>& src_pts,
                              const std::vector<cv::Point2f>& dst_pts, double threshold_px,
                              std::vector<uchar>& inlier_mask) {
    inlier_mask.assign(src_pts.size(), 0);
    if (H.empty() || src_pts.size() != dst_pts.size() || src_pts.empty()) {
        return 0;
    }

    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(src_pts, projected, H);
    const double thresh_sq = threshold_px * threshold_px;
    int count = 0;
    for (size_t i = 0; i < src_pts.size(); ++i) {
        const float dx = projected[i].x - dst_pts[i].x;
        const float dy = projected[i].y - dst_pts[i].y;
        if (dx * dx + dy * dy <= thresh_sq) {
            inlier_mask[i] = 1;
            ++count;
        }
    }
    return count;
}

}  // namespace

bool estimateBackgroundHomography(const std::vector<cv::Point2f>& src_pts,
                                  const std::vector<cv::Point2f>& dst_pts, cv::Mat& H_bg,
                                  std::vector<uchar>& inlier_mask,
                                  const BackgroundHomographyConfig& config) {
    inlier_mask.clear();

    if (src_pts.size() != dst_pts.size() ||
        src_pts.size() < static_cast<size_t>(config.min_correspondences)) {
        return false;
    }

    std::vector<cv::Point2f> src_fit;
    std::vector<cv::Point2f> dst_fit;
    subsampleCorrespondences(src_pts, dst_pts, config.max_correspondences, src_fit, dst_fit);
    if (src_fit.size() < static_cast<size_t>(config.min_correspondences)) {
        return false;
    }

    cv::Mat inliers;
    // Plain RANSAC is more timing-predictable than USAC_MAGSAC for this use case.
    const cv::Mat H =
        cv::findHomography(src_fit, dst_fit, cv::RANSAC, config.ransac_threshold_px, inliers,
                           static_cast<int>(config.max_iters), config.confidence);
    if (H.empty()) {
        return false;
    }

    // Score inliers on the full correspondence set (not only the subsample).
    std::vector<uchar> full_mask;
    const int inlier_count = evaluateHomographyInliers(H, src_pts, dst_pts,
                                                       config.ransac_threshold_px, full_mask);
    if (!validateHomography(H, inlier_count, src_pts.size(), config)) {
        return false;
    }

    H_bg = H.clone();
    inlier_mask = std::move(full_mask);
    return true;
}

void BackgroundHomographyTracker::reset() {
    last_valid_H_.release();
    has_valid_ = false;
    last_accepted_ = false;
    last_used_fallback_ = false;
    last_reused_previous_ = false;
    last_inlier_count_ = 0;
    last_inlier_ratio_ = 0.0;
    frames_since_full_estimate_ = 0;
}

bool BackgroundHomographyTracker::update(const std::vector<cv::Point2f>& src_pts,
                                         const std::vector<cv::Point2f>& dst_pts, cv::Mat& H_bg,
                                         std::vector<uchar>& inlier_mask,
                                         const BackgroundHomographyConfig& config) {
    last_accepted_ = false;
    last_used_fallback_ = false;
    last_reused_previous_ = false;
    last_inlier_count_ = 0;
    last_inlier_ratio_ = 0.0;

    auto accept_H = [&](const cv::Mat& H, std::vector<uchar> mask, bool reused) {
        last_valid_H_ = H.clone();
        has_valid_ = true;
        last_accepted_ = true;
        last_reused_previous_ = reused;
        H_bg = H.clone();
        inlier_mask = std::move(mask);
        last_inlier_count_ = static_cast<int>(std::count(inlier_mask.begin(), inlier_mask.end(), 1));
        last_inlier_ratio_ = src_pts.empty()
                                 ? 0.0
                                 : static_cast<double>(last_inlier_count_) /
                                       static_cast<double>(src_pts.size());
    };

    // Fast path: reuse previous H when it still fits well.
    if (has_valid_ && !src_pts.empty() && src_pts.size() == dst_pts.size()) {
        std::vector<uchar> reuse_mask;
        const int reuse_inliers = evaluateHomographyInliers(
            last_valid_H_, src_pts, dst_pts, config.ransac_threshold_px, reuse_mask);
        const double reuse_ratio =
            static_cast<double>(reuse_inliers) / static_cast<double>(src_pts.size());

        if (reuse_ratio >= config.reuse_inlier_ratio &&
            validateHomography(last_valid_H_, reuse_inliers, src_pts.size(), config)) {
            ++frames_since_full_estimate_;
            accept_H(last_valid_H_, std::move(reuse_mask), true);
            return true;
        }

        // Soft reuse: skip full RANSAC on interval frames if previous H is still OK.
        if (frames_since_full_estimate_ + 1 < std::max(1, config.full_estimate_interval) &&
            reuse_ratio >= config.min_inlier_ratio &&
            validateHomography(last_valid_H_, reuse_inliers, src_pts.size(), config)) {
            ++frames_since_full_estimate_;
            accept_H(last_valid_H_, std::move(reuse_mask), true);
            return true;
        }
    }

    cv::Mat estimated;
    std::vector<uchar> estimated_mask;
    if (estimateBackgroundHomography(src_pts, dst_pts, estimated, estimated_mask, config)) {
        frames_since_full_estimate_ = 0;
        accept_H(estimated, std::move(estimated_mask), false);
        return true;
    }

    last_used_fallback_ = true;
    ++frames_since_full_estimate_;
    if (has_valid_) {
        H_bg = last_valid_H_.clone();
    } else {
        H_bg = identityHomography();
    }
    inlier_mask.clear();
    return false;
}
