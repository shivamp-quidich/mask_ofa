#include "frozen_mask.h"

#include "yolo_seg_detector.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace {

cv::Rect clipRect(const cv::Rect& rect, const cv::Size& bounds) {
    const int x = std::clamp(rect.x, 0, bounds.width - 1);
    const int y = std::clamp(rect.y, 0, bounds.height - 1);
    const int w = std::clamp(rect.width, 0, bounds.width - x);
    const int h = std::clamp(rect.height, 0, bounds.height - y);
    return {x, y, w, h};
}

cv::Mat identityHomography() {
    return cv::Mat::eye(3, 3, CV_64F);
}

bool isValidHomography(const cv::Mat& H) {
    return !H.empty() && H.rows == 3 && H.cols == 3 && H.type() == CV_64F;
}

void applyMorphology(cv::Mat& mask, const FrozenMaskOptions& options) {
    if (options.morphology_close_px > 0) {
        const int k = options.morphology_close_px * 2 + 1;
        const cv::Mat kernel =
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    }
    if (options.morphology_open_px > 0) {
        const int k = options.morphology_open_px * 2 + 1;
        const cv::Mat kernel =
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    }
}

}  // namespace

cv::Mat buildFullFramePlayerMask(const cv::Size& frame_size, const Detection& detection) {
    cv::Mat mask = cv::Mat::zeros(frame_size, CV_8U);
    if (detection.mask.empty() || frame_size.width <= 0 || frame_size.height <= 0) {
        return mask;
    }

    const cv::Rect roi = clipRect(detection.box, frame_size);
    if (roi.empty()) {
        return mask;
    }

    cv::Mat mask_resized;
    cv::resize(detection.mask, mask_resized, roi.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat mask_bin;
    cv::threshold(mask_resized, mask_bin, 0.5, 255.0, cv::THRESH_BINARY);
    mask_bin.convertTo(mask_bin, CV_8U);
    mask_bin.copyTo(mask(roi));
    return mask;
}

void FrozenMaskTracker::reset() {
    initial_mask_.release();
    cumulative_H_.release();
    last_valid_H_.release();
    active_ = false;
}

void FrozenMaskTracker::initialize(const cv::Size& frame_size, const Detection& detection) {
    reset();
    initial_mask_ = buildFullFramePlayerMask(frame_size, detection);
    if (initial_mask_.empty()) {
        return;
    }

    cumulative_H_ = identityHomography();
    last_valid_H_ = identityHomography();
    active_ = true;
}

void FrozenMaskTracker::updateCumulativeHomography(const cv::Mat& H_bg, bool homography_accepted) {
    if (!active_ || !homography_accepted || !isValidHomography(H_bg)) {
        return;
    }

    last_valid_H_ = H_bg.clone();
    cumulative_H_ = H_bg * cumulative_H_;
}

bool FrozenMaskTracker::warpToCurrentFrame(const cv::Size& frame_size, cv::Mat& warped_mask,
                                           const FrozenMaskOptions& options) {
    warped_mask.release();
    if (!active_ || initial_mask_.empty() || frame_size.width <= 0 || frame_size.height <= 0) {
        return false;
    }
    if (!isValidHomography(cumulative_H_)) {
        return false;
    }

    cv::Mat warped_raw;
    cv::warpPerspective(initial_mask_, warped_raw, cumulative_H_, frame_size, cv::INTER_NEAREST,
                        cv::BORDER_CONSTANT, cv::Scalar(0));

    cv::threshold(warped_raw, warped_mask, 127, 255, cv::THRESH_BINARY);
    applyMorphology(warped_mask, options);
    return !warped_mask.empty();
}

void drawFrozenMask(cv::Mat& frame, const cv::Mat& frozen_mask, const cv::Scalar& color,
                    float alpha) {
    if (frame.empty() || frozen_mask.empty() || frozen_mask.type() != CV_8UC1) {
        return;
    }
    if (frozen_mask.size() != frame.size()) {
        return;
    }

    const float clamped_alpha = std::clamp(alpha, 0.f, 1.f);
    cv::Mat overlay(frame.size(), frame.type(), color);
    cv::Mat blended;
    cv::addWeighted(overlay, clamped_alpha, frame, 1.0 - clamped_alpha, 0.0, blended);
    blended.copyTo(frame, frozen_mask);
}

void drawFrozenMaskContour(cv::Mat& frame, const cv::Mat& frozen_mask, const cv::Scalar& color,
                           int thickness) {
    if (frame.empty() || frozen_mask.empty() || frozen_mask.type() != CV_8UC1) {
        return;
    }
    if (frozen_mask.size() != frame.size()) {
        return;
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(frozen_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(frame, contours, -1, color, thickness, cv::LINE_AA);
}
