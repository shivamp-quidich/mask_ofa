#include "yolo_seg_detector.h"

#include "inference_log.h"
#include "ort_mask_infer.h"

#include <opencv2/imgproc.hpp>
#if defined(MASK_OFA_USE_NVIDIA_OFA)
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

float iou(const cv::Rect& a, const cv::Rect& b) {
    const int x1 = std::max(a.x, b.x);
    const int y1 = std::max(a.y, b.y);
    const int x2 = std::min(a.x + a.width, b.x + b.width);
    const int y2 = std::min(a.y + a.height, b.y + b.height);
    const int inter = std::max(0, x2 - x1) * std::max(0, y2 - y1);
    const int uni = a.area() + b.area() - inter;
    return uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.f;
}

std::vector<int> nms(const std::vector<cv::Rect>& boxes,
                     const std::vector<float>& scores,
                     float iou_threshold) {
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> keep;
    std::vector<bool> suppressed(boxes.size(), false);
    for (size_t i = 0; i < order.size(); ++i) {
        const int idx = order[i];
        if (suppressed[idx]) {
            continue;
        }
        keep.push_back(idx);
        for (size_t j = i + 1; j < order.size(); ++j) {
            const int other = order[j];
            if (!suppressed[other] && iou(boxes[idx], boxes[other]) > iou_threshold) {
                suppressed[other] = true;
            }
        }
    }
    return keep;
}

cv::Rect clip_rect(const cv::Rect& rect, const cv::Size& bounds) {
    const int x = std::clamp(rect.x, 0, bounds.width - 1);
    const int y = std::clamp(rect.y, 0, bounds.height - 1);
    const int w = std::clamp(rect.width, 0, bounds.width - x);
    const int h = std::clamp(rect.height, 0, bounds.height - y);
    return {x, y, w, h};
}

}  // namespace

YoloSegDetector::YoloSegDetector(const std::string& model_path, int input_size)
    : input_size_(input_size),
      num_mask_coeffs_(32),
      num_classes_(1) {
    char error[512] = {};
    session_ = ort_mask_create(model_path.c_str(), error, sizeof(error));
    if (!session_) {
        throw std::runtime_error(error[0] ? error : "Failed to create ONNX session");
    }

    input_size_ = ort_mask_input_size(session_);
    proto_size_ = input_size_ / 4;
    det_buffer_.resize(static_cast<size_t>(ort_mask_det_count(session_)));
    proto_buffer_.resize(static_cast<size_t>(ort_mask_proto_count(session_)));
    uses_cuda_ = ort_mask_uses_cuda(session_) != 0;

#if defined(MASK_OFA_USE_NVIDIA_OFA)
    try {
        if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
            cv::cuda::setDevice(0);
            gpu_channels_.resize(3);
            cv::Mat warm(input_size_, input_size_, CV_8UC3, cv::Scalar(114, 114, 114));
            (void)preprocess_cuda(warm);
            preprocess_uses_cuda_ = true;
            std::cout << "YOLO preprocess: OpenCV CUDA\n";

            Detection warm_det;
            warm_det.mask_coeffs.assign(num_mask_coeffs_, 0.f);
            warm_det.letterbox_box = cv::Rect(0, 0, 8, 8);
            const int proto_area = proto_size_ * proto_size_;
            proto_buffer_.assign(static_cast<size_t>(num_mask_coeffs_) * proto_area, 0.f);
            has_proto_ = true;
            gpu_proto_valid_ = false;
            decode_one_mask_cuda(warm_det);
            postprocess_uses_cuda_ = true;
            std::cout << "YOLO postprocess mask decode: OpenCV CUDA (selected only)\n";
        } else {
            std::cout << "YOLO preprocess/postprocess: CPU (no CUDA device)\n";
        }
    } catch (const cv::Exception& ex) {
        preprocess_uses_cuda_ = false;
        postprocess_uses_cuda_ = false;
        std::cerr << "YOLO OpenCV CUDA unavailable, using CPU: " << ex.what() << '\n';
    }
#else
    std::cout << "YOLO preprocess/postprocess: CPU\n";
#endif
}

YoloSegDetector::~YoloSegDetector() {
    ort_mask_destroy(session_);
}

cv::Mat YoloSegDetector::letterbox(const cv::Mat& src, LetterboxInfo& info) const {
    info.scale = std::min(input_size_ / static_cast<float>(src.cols),
                          input_size_ / static_cast<float>(src.rows));
    const int new_w = static_cast<int>(std::round(src.cols * info.scale));
    const int new_h = static_cast<int>(std::round(src.rows * info.scale));
    info.pad_x = (input_size_ - new_w) / 2;
    info.pad_y = (input_size_ - new_h) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h));
    cv::Mat out(input_size_, input_size_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(info.pad_x, info.pad_y, new_w, new_h)));
    return out;
}

std::vector<float> YoloSegDetector::preprocess_cpu(const cv::Mat& letterboxed) const {
    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
    cv::Mat float_img;
    rgb.convertTo(float_img, CV_32F, 1.0 / 255.0);

    const int h = float_img.rows;
    const int w = float_img.cols;
    std::vector<float> data(static_cast<size_t>(3) * h * w);
    const size_t plane = static_cast<size_t>(h) * w;
    for (int y = 0; y < h; ++y) {
        const cv::Vec3f* row = float_img.ptr<cv::Vec3f>(y);
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            data[idx] = row[x][0];
            data[plane + idx] = row[x][1];
            data[2 * plane + idx] = row[x][2];
        }
    }
    return data;
}

#if defined(MASK_OFA_USE_NVIDIA_OFA)
std::vector<float> YoloSegDetector::preprocess_cuda(const cv::Mat& letterboxed) {
    gpu_bgr_.upload(letterboxed);
    cv::cuda::cvtColor(gpu_bgr_, gpu_rgb_, cv::COLOR_BGR2RGB);
    gpu_rgb_.convertTo(gpu_float_, CV_32FC3, 1.0 / 255.0);
    cv::cuda::split(gpu_float_, gpu_channels_);

    const int h = letterboxed.rows;
    const int w = letterboxed.cols;
    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> data(3 * plane);

    for (int c = 0; c < 3; ++c) {
        cv::Mat host_plane;
        gpu_channels_[c].download(host_plane);
        if (!host_plane.isContinuous()) {
            host_plane = host_plane.clone();
        }
        std::memcpy(data.data() + static_cast<size_t>(c) * plane, host_plane.ptr<float>(),
                    plane * sizeof(float));
    }
    return data;
}
#endif

std::vector<float> YoloSegDetector::preprocess(const cv::Mat& letterboxed) {
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    if (preprocess_uses_cuda_) {
        return preprocess_cuda(letterboxed);
    }
#endif
    return preprocess_cpu(letterboxed);
}

std::vector<Detection> YoloSegDetector::postprocess(const cv::Mat& src,
                                                    const float* det_output,
                                                    const LetterboxInfo& info,
                                                    float conf_threshold,
                                                    float iou_threshold,
                                                    const cv::Rect* decode_mask_for_box) {
    const int channels = 4 + num_classes_ + num_mask_coeffs_;
    const int num_anchors = static_cast<int>(det_buffer_.size()) / channels;

    std::vector<cv::Rect> boxes;
    std::vector<cv::Rect> boxes_letterbox;
    std::vector<float> scores;
    std::vector<int> class_ids;
    std::vector<std::vector<float>> mask_coeffs;

    for (int i = 0; i < num_anchors; ++i) {
        float best_score = 0.f;
        int best_class = 0;
        for (int c = 0; c < num_classes_; ++c) {
            const float score = det_output[(4 + c) * num_anchors + i];
            if (score > best_score) {
                best_score = score;
                best_class = c;
            }
        }
        if (best_score < conf_threshold) {
            continue;
        }

        const float cx = det_output[0 * num_anchors + i];
        const float cy = det_output[1 * num_anchors + i];
        const float w = det_output[2 * num_anchors + i];
        const float h = det_output[3 * num_anchors + i];

        const float lx = cx - w * 0.5f;
        const float ly = cy - h * 0.5f;
        const cv::Rect letterbox_box(static_cast<int>(std::round(lx)),
                                     static_cast<int>(std::round(ly)),
                                     static_cast<int>(std::round(w)),
                                     static_cast<int>(std::round(h)));

        const float x = (lx - info.pad_x) / info.scale;
        const float y = (ly - info.pad_y) / info.scale;
        const float bw = w / info.scale;
        const float bh = h / info.scale;

        const cv::Rect box(static_cast<int>(std::round(x)),
                           static_cast<int>(std::round(y)),
                           static_cast<int>(std::round(bw)),
                           static_cast<int>(std::round(bh)));

        if (box.width <= 0 || box.height <= 0) {
            continue;
        }

        std::vector<float> coeffs(num_mask_coeffs_);
        for (int m = 0; m < num_mask_coeffs_; ++m) {
            coeffs[m] = det_output[(4 + num_classes_ + m) * num_anchors + i];
        }

        boxes.push_back(clip_rect(box, src.size()));
        boxes_letterbox.push_back(letterbox_box);
        scores.push_back(best_score);
        class_ids.push_back(best_class);
        mask_coeffs.push_back(std::move(coeffs));
    }

    const std::vector<int> keep = nms(boxes, scores, iou_threshold);
    std::vector<Detection> detections;
    detections.reserve(keep.size());
    for (const int idx : keep) {
        Detection det;
        det.box = boxes[idx];
        det.confidence = scores[idx];
        det.class_id = class_ids[idx];
        det.letterbox_box = boxes_letterbox[idx];
        det.mask_coeffs = std::move(mask_coeffs[idx]);
        detections.push_back(std::move(det));
    }

    if (decode_mask_for_box != nullptr && !detections.empty()) {
        int best_i = -1;
        float best_iou = 0.3f;
        for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
            const float overlap = iou(detections[i].box, *decode_mask_for_box);
            if (overlap > best_iou) {
                best_iou = overlap;
                best_i = i;
            }
        }
        if (best_i >= 0) {
            decode_one_mask(detections[best_i]);
        }
    }

    return detections;
}

void YoloSegDetector::decode_one_mask_cpu(Detection& detection) const {
    if (detection.mask_coeffs.size() != static_cast<size_t>(num_mask_coeffs_) || !has_proto_) {
        return;
    }

    const int proto_area = proto_size_ * proto_size_;
    const float proto_to_input = static_cast<float>(input_size_) / static_cast<float>(proto_size_);
    const float* proto_output = proto_buffer_.data();

    std::vector<float> mask_flat(proto_area, 0.f);
    for (int c = 0; c < num_mask_coeffs_; ++c) {
        const float coeff = detection.mask_coeffs[c];
        const float* proto_plane = proto_output + c * proto_area;
        for (int p = 0; p < proto_area; ++p) {
            mask_flat[p] += coeff * proto_plane[p];
        }
    }

    cv::Mat mask_proto(proto_size_, proto_size_, CV_32F);
    for (int y = 0; y < proto_size_; ++y) {
        float* row = mask_proto.ptr<float>(y);
        for (int x = 0; x < proto_size_; ++x) {
            row[x] = sigmoid(mask_flat[y * proto_size_ + x]);
        }
    }

    cv::Rect proto_roi(static_cast<int>(detection.letterbox_box.x / proto_to_input),
                       static_cast<int>(detection.letterbox_box.y / proto_to_input),
                       std::max(1, static_cast<int>(detection.letterbox_box.width / proto_to_input)),
                       std::max(1, static_cast<int>(detection.letterbox_box.height / proto_to_input)));
    proto_roi = clip_rect(proto_roi, cv::Size(proto_size_, proto_size_));
    if (proto_roi.width > 0 && proto_roi.height > 0) {
        detection.mask = mask_proto(proto_roi).clone();
    }
}

#if defined(MASK_OFA_USE_NVIDIA_OFA)
void YoloSegDetector::decode_one_mask_cuda(Detection& detection) {
    if (detection.mask_coeffs.size() != static_cast<size_t>(num_mask_coeffs_) || !has_proto_) {
        return;
    }

    const int proto_area = proto_size_ * proto_size_;
    const float proto_to_input = static_cast<float>(input_size_) / static_cast<float>(proto_size_);

    if (!gpu_proto_valid_) {
        cv::Mat proto_host(num_mask_coeffs_, proto_area, CV_32F, proto_buffer_.data());
        gpu_proto_.upload(proto_host);
        gpu_proto_valid_ = true;
    }

    cv::Mat coeffs_host(1, num_mask_coeffs_, CV_32F, detection.mask_coeffs.data());
    gpu_coeffs_.upload(coeffs_host);

    cv::cuda::gemm(gpu_coeffs_, gpu_proto_, 1.0, cv::cuda::GpuMat(), 0.0, gpu_mask_flat_);
    cv::cuda::GpuMat mask_2d = gpu_mask_flat_.reshape(1, proto_size_);

    cv::cuda::multiply(mask_2d, -1.0, gpu_sigmoid_tmp_);
    cv::cuda::exp(gpu_sigmoid_tmp_, gpu_sigmoid_tmp_);
    cv::cuda::add(gpu_sigmoid_tmp_, 1.0, gpu_sigmoid_tmp_);
    cv::cuda::divide(1.0, gpu_sigmoid_tmp_, gpu_mask_);

    cv::Rect proto_roi(static_cast<int>(detection.letterbox_box.x / proto_to_input),
                       static_cast<int>(detection.letterbox_box.y / proto_to_input),
                       std::max(1, static_cast<int>(detection.letterbox_box.width / proto_to_input)),
                       std::max(1, static_cast<int>(detection.letterbox_box.height / proto_to_input)));
    proto_roi = clip_rect(proto_roi, cv::Size(proto_size_, proto_size_));
    if (proto_roi.width > 0 && proto_roi.height > 0) {
        gpu_mask_(proto_roi).download(detection.mask);
    }
}
#endif

bool YoloSegDetector::decode_one_mask(Detection& detection) {
    if (!detection.mask.empty()) {
        return true;
    }
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    if (postprocess_uses_cuda_) {
        decode_one_mask_cuda(detection);
        return !detection.mask.empty();
    }
#endif
    decode_one_mask_cpu(detection);
    return !detection.mask.empty();
}

bool YoloSegDetector::ensure_mask(Detection& detection) {
    return decode_one_mask(detection);
}

std::vector<Detection> YoloSegDetector::detect(const cv::Mat& bgr_image,
                                               float conf_threshold,
                                               float iou_threshold,
                                               const cv::Rect* decode_mask_for_box) {
    if (bgr_image.empty()) {
        return {};
    }

    using clock = std::chrono::steady_clock;
    const auto total_t0 = clock::now();

    LetterboxInfo info;
    const auto letterbox_t0 = clock::now();
    const cv::Mat letterboxed = letterbox(bgr_image, info);
    const auto letterbox_t1 = clock::now();

    const auto preprocess_t0 = clock::now();
    const std::vector<float> input = preprocess(letterboxed);
    const auto preprocess_t1 = clock::now();

    OrtMaskRunTimings ort_timings{};
    char error[512] = {};
    if (!ort_mask_run(session_,
                      input.data(),
                      det_buffer_.data(),
                      static_cast<int>(det_buffer_.size()),
                      proto_buffer_.data(),
                      static_cast<int>(proto_buffer_.size()),
                      error,
                      sizeof(error),
                      &ort_timings)) {
        throw std::runtime_error(error[0] ? error : "ONNX inference failed");
    }
    has_proto_ = true;
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    gpu_proto_valid_ = false;
#endif

    const auto post_t0 = clock::now();
    std::vector<Detection> detections =
        postprocess(bgr_image, det_buffer_.data(), info, conf_threshold, iou_threshold,
                    decode_mask_for_box);
    const auto post_t1 = clock::now();
    const auto total_t1 = clock::now();

    const ComputeDevice ort_device = uses_cuda_ ? ComputeDevice::GPU : ComputeDevice::CPU;
    last_yolo_log_ = {};
    last_yolo_log_.uses_cuda = uses_cuda_;
    last_yolo_log_.input_size = input_size_;
    last_yolo_log_.detection_count = static_cast<int>(detections.size());
    last_yolo_log_.stages = {
        {"letterbox_resize", ComputeDevice::CPU,
         std::chrono::duration<double, std::milli>(letterbox_t1 - letterbox_t0).count()},
        {"preprocess_nchw",
         preprocess_uses_cuda_ ? ComputeDevice::GPU : ComputeDevice::CPU,
         std::chrono::duration<double, std::milli>(preprocess_t1 - preprocess_t0).count()},
        {"ort_create_input_tensor", ComputeDevice::CPU, ort_timings.create_input_tensor_ms},
        {"ort_session_run", ort_device, ort_timings.session_run_ms},
        {"ort_copy_outputs", ComputeDevice::CPU, ort_timings.copy_outputs_ms},
        {"postprocess_decode_nms",
         postprocess_uses_cuda_ ? ComputeDevice::GPU : ComputeDevice::CPU,
         std::chrono::duration<double, std::milli>(post_t1 - post_t0).count()},
    };
    last_yolo_log_.total_ms =
        std::chrono::duration<double, std::milli>(total_t1 - total_t0).count();
    last_yolo_log_valid_ = true;

    return detections;
}

cv::Mat YoloSegDetector::draw(const cv::Mat& bgr_image, const std::vector<Detection>& detections,
                              bool show_boxes, bool show_masks, int selected_index) const {
    cv::Mat vis = bgr_image.clone();
    const cv::Scalar default_color(0, 140, 255);
    const cv::Scalar selected_color(0, 255, 0);

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& det = detections[i];
        const bool is_selected = static_cast<int>(i) == selected_index;
        const cv::Scalar color = is_selected ? selected_color : default_color;

        const cv::Rect roi = clip_rect(det.box, vis.size());
        if (roi.empty()) {
            continue;
        }

        // Only draw a mask when present (selected object is decoded).
        if (show_masks && !det.mask.empty()) {
            cv::Mat mask_resized;
            cv::resize(det.mask, mask_resized, roi.size(), 0, 0, cv::INTER_LINEAR);
            cv::Mat mask_bin;
            cv::threshold(mask_resized, mask_bin, 0.5, 1.0, cv::THRESH_BINARY);
            mask_bin.convertTo(mask_bin, CV_8U, 255);

            cv::Mat tint(roi.size(), vis.type(), color);
            cv::Mat blended;
            cv::addWeighted(vis(roi), 1.f - kMaskAlpha, tint, kMaskAlpha, 0.0, blended);
            blended.copyTo(vis(roi), mask_bin);
        }

        if (!show_boxes) {
            continue;
        }

        const int thickness = is_selected ? 3 : 2;
        cv::rectangle(vis, roi, color, thickness);
        const std::string label = (is_selected ? "selected " : "player ") +
                                  std::to_string(static_cast<int>(det.confidence * 100.f)) + "%";
        cv::putText(vis, label, cv::Point(roi.x, std::max(0, roi.y - 8)), cv::FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2);
    }

    return vis;
}
