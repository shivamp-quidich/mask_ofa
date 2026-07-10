#include "nv_of_flow.h"

#include "yolo_seg_detector.h"

#include <opencv2/imgproc.hpp>

#if defined(MASK_OFA_USE_NVIDIA_OFA)
#include <opencv2/cudaoptflow.hpp>
#include <opencv2/cudawarping.hpp>
#endif

#include <cmath>
#include <iostream>
#include <memory>

namespace {

cv::Rect clipRect(const cv::Rect& rect, const cv::Size& bounds) {
    const int x = std::clamp(rect.x, 0, bounds.width - 1);
    const int y = std::clamp(rect.y, 0, bounds.height - 1);
    const int w = std::clamp(rect.width, 0, bounds.width - x);
    const int h = std::clamp(rect.height, 0, bounds.height - y);
    return {x, y, w, h};
}

cv::Mat toGray(const cv::Mat& frame) {
    if (frame.empty()) {
        return {};
    }
    if (frame.channels() == 1) {
        return frame;
    }
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

#if defined(MASK_OFA_USE_NVIDIA_OFA)
using OFA2 = cv::cuda::NvidiaOpticalFlow_2_0;

OFA2::NVIDIA_OF_OUTPUT_VECTOR_GRID_SIZE outputGridSize(int grid_size) {
    switch (grid_size) {
        case 1:
            return OFA2::NV_OF_OUTPUT_VECTOR_GRID_SIZE_1;
        case 2:
            return OFA2::NV_OF_OUTPUT_VECTOR_GRID_SIZE_2;
        case 4:
        default:
            return OFA2::NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
    }
}

OFA2::NVIDIA_OF_HINT_VECTOR_GRID_SIZE hintGridSize(int grid_size) {
    switch (grid_size) {
        case 1:
            return OFA2::NV_OF_HINT_VECTOR_GRID_SIZE_1;
        case 2:
            return OFA2::NV_OF_HINT_VECTOR_GRID_SIZE_2;
        case 8:
            return OFA2::NV_OF_HINT_VECTOR_GRID_SIZE_8;
        case 4:
        default:
            return OFA2::NV_OF_HINT_VECTOR_GRID_SIZE_4;
    }
}

cv::Size alignedSize(const cv::Size& size, int grid_size) {
    const int gs = std::max(1, grid_size);
    const int aw = std::max(gs, (size.width / gs) * gs);
    const int ah = std::max(gs, (size.height / gs) * gs);
    return {aw, ah};
}
#endif

}  // namespace

cv::Mat buildExcludedPlayerMask(const cv::Size& frame_size, const Detection& detection,
                                int dilation_px) {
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

    if (dilation_px > 0) {
        const int k = dilation_px * 2 + 1;
        const cv::Mat kernel =
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
        cv::dilate(mask, mask, kernel);
    }

    return mask;
}

struct NvOFFlowEngine::Impl {
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    cv::Ptr<OFA2> flow;
    cv::cuda::Stream input_stream;
    cv::cuda::Stream output_stream;
    cv::Size flow_size;
#endif
};

NvOFFlowEngine::NvOFFlowEngine() : impl_(std::make_unique<Impl>()) {
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    try {
        cv::cuda::setDevice(0);
        available_ = true;
    } catch (const cv::Exception& e) {
        std::cerr << "NVIDIA OFA unavailable: " << e.what() << '\n';
        available_ = false;
    }
#else
    available_ = false;
#endif
}

NvOFFlowEngine::~NvOFFlowEngine() = default;

void NvOFFlowEngine::reset() {
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    if (impl_) {
        impl_->flow.release();
        impl_->flow_size = cv::Size();
    }
#endif
}

bool NvOFFlowEngine::computeBackgroundCorrespondences(const cv::Mat& prev_frame,
                                                      const cv::Mat& curr_frame,
                                                      const cv::Mat& excluded_mask,
                                                      std::vector<cv::Point2f>& src_pts,
                                                      std::vector<cv::Point2f>& dst_pts) {
    src_pts.clear();
    dst_pts.clear();

#if !defined(MASK_OFA_USE_NVIDIA_OFA)
    (void)prev_frame;
    (void)curr_frame;
    (void)excluded_mask;
    return false;
#else
    if (!available_ || prev_frame.empty() || curr_frame.empty()) {
        return false;
    }
    if (prev_frame.size() != curr_frame.size()) {
        return false;
    }

    const cv::Mat prev_gray = toGray(prev_frame);
    const cv::Mat curr_gray = toGray(curr_frame);
    if (prev_gray.empty() || curr_gray.empty()) {
        return false;
    }

    const int gs = std::max(1, options_.ofa_grid_size);
    const cv::Size aligned = alignedSize(prev_gray.size(), gs);
    const cv::Rect ofa_roi(0, 0, aligned.width, aligned.height);

    try {
        if (!impl_->flow || impl_->flow_size != aligned) {
            impl_->flow.release();
            impl_->flow = OFA2::create(
                aligned, OFA2::NV_OF_PERF_LEVEL_FAST, outputGridSize(gs), hintGridSize(gs),
                true, false, false, 0, impl_->input_stream, impl_->output_stream);
            impl_->flow_size = aligned;
        }

        cv::Mat prev_roi = prev_gray(ofa_roi);
        cv::Mat curr_roi = curr_gray(ofa_roi);
        cv::cuda::GpuMat prev_gpu(prev_roi);
        cv::cuda::GpuMat curr_gpu(curr_roi);

        const int flow_w = (aligned.width + gs - 1) / gs;
        const int flow_h = (aligned.height + gs - 1) / gs;
        cv::cuda::GpuMat flow_gpu(flow_h, flow_w, CV_16SC2);
        impl_->flow->calc(prev_gpu, curr_gpu, flow_gpu, impl_->output_stream);

        cv::Mat flow_cpu;
        flow_gpu.download(flow_cpu, impl_->output_stream);
        impl_->output_stream.waitForCompletion();

        if (flow_cpu.empty() || flow_cpu.type() != CV_16SC2) {
            return false;
        }

        constexpr float kScale = 1.0f / 32.0f;
        const int sample_step = std::max(gs, options_.sample_step_px);
        const int half_step = sample_step / 2;
        const bool use_mask =
            !excluded_mask.empty() && excluded_mask.type() == CV_8UC1 &&
            excluded_mask.size() == prev_frame.size();

        src_pts.reserve(static_cast<size_t>((aligned.width / sample_step + 1) *
                                            (aligned.height / sample_step + 1)));
        dst_pts.reserve(src_pts.capacity());

        for (int y = half_step; y < aligned.height; y += sample_step) {
            for (int x = half_step; x < aligned.width; x += sample_step) {
                if (use_mask && excluded_mask.at<uint8_t>(y, x) > 0) {
                    continue;
                }

                const int gx = std::min(flow_w - 1, x / gs);
                const int gy = std::min(flow_h - 1, y / gs);
                const cv::Vec2s& v = flow_cpu.at<cv::Vec2s>(gy, gx);
                const float dx = static_cast<float>(v[0]) * kScale;
                const float dy = static_cast<float>(v[1]) * kScale;
                if (!std::isfinite(dx) || !std::isfinite(dy)) {
                    continue;
                }
                if (std::hypot(dx, dy) < options_.min_flow_magnitude) {
                    continue;
                }

                const cv::Point2f src(static_cast<float>(x), static_cast<float>(y));
                const cv::Point2f dst(src.x + dx, src.y + dy);
                if (dst.x < 0.f || dst.y < 0.f || dst.x >= static_cast<float>(aligned.width) ||
                    dst.y >= static_cast<float>(aligned.height)) {
                    continue;
                }

                src_pts.push_back(src);
                dst_pts.push_back(dst);
            }
        }

        return !src_pts.empty();
    } catch (const cv::Exception& e) {
        std::cerr << "NVIDIA OFA compute failed: " << e.what() << '\n';
        reset();
        return false;
    }
#endif
}

bool computeBackgroundCorrespondences(const cv::Mat& prev_frame, const cv::Mat& curr_frame,
                                      const cv::Mat& excluded_mask,
                                      std::vector<cv::Point2f>& src_pts,
                                      std::vector<cv::Point2f>& dst_pts,
                                      NvOFFlowEngine& engine) {
    return engine.computeBackgroundCorrespondences(prev_frame, curr_frame, excluded_mask, src_pts,
                                                 dst_pts);
}
