#pragma once

#include "inference_log.h"
#include "ort_mask_infer.h"

#include <opencv2/core.hpp>
#if defined(MASK_OFA_USE_NVIDIA_OFA)
#include <opencv2/core/cuda.hpp>
#endif

#include <memory>
#include <string>
#include <vector>

struct Detection {
    cv::Rect box;
    float confidence = 0.f;
    int class_id = 0;
    cv::Mat mask;  // float mask in box coordinates (decoded on demand / for selection)
    std::vector<float> mask_coeffs;
    cv::Rect letterbox_box;
};

class YoloSegDetector {
public:
    YoloSegDetector(const std::string& model_path, int input_size = 1312);
    ~YoloSegDetector();

    YoloSegDetector(const YoloSegDetector&) = delete;
    YoloSegDetector& operator=(const YoloSegDetector&) = delete;

    // If decode_mask_for_box is set, only that matched detection gets a decoded mask.
    // If null, boxes are returned with no masks (faster).
    std::vector<Detection> detect(const cv::Mat& bgr_image,
                                  float conf_threshold = 0.25f,
                                  float iou_threshold = 0.45f,
                                  const cv::Rect* decode_mask_for_box = nullptr);

    // Decode mask for one detection using the last inference proto outputs.
    bool ensure_mask(Detection& detection);

    // YOLO-only stage timings from the most recent detect() call.
    bool has_last_yolo_log() const { return last_yolo_log_valid_; }
    const InferenceFrameLog& last_yolo_log() const { return last_yolo_log_; }
    void clear_last_yolo_log() { last_yolo_log_valid_ = false; }

    cv::Mat draw(const cv::Mat& bgr_image, const std::vector<Detection>& detections,
                 bool show_boxes = true, bool show_masks = true, int selected_index = -1) const;

    static constexpr float kMaskAlpha = 0.75f;

    int input_size() const { return input_size_; }
    bool uses_cuda() const { return uses_cuda_; }
    bool preprocess_uses_cuda() const { return preprocess_uses_cuda_; }
    bool postprocess_uses_cuda() const { return postprocess_uses_cuda_; }

private:
    struct LetterboxInfo {
        float scale = 1.f;
        int pad_x = 0;
        int pad_y = 0;
    };

    cv::Mat letterbox(const cv::Mat& src, LetterboxInfo& info) const;
    std::vector<float> preprocess(const cv::Mat& letterboxed);
    std::vector<float> preprocess_cpu(const cv::Mat& letterboxed) const;
#if defined(MASK_OFA_USE_NVIDIA_OFA)
    std::vector<float> preprocess_cuda(const cv::Mat& letterboxed);
    void decode_one_mask_cuda(Detection& detection);
#endif
    void decode_one_mask_cpu(Detection& detection) const;
    bool decode_one_mask(Detection& detection);
    std::vector<Detection> postprocess(const cv::Mat& src,
                                       const float* det_output,
                                       const LetterboxInfo& info,
                                       float conf_threshold,
                                       float iou_threshold,
                                       const cv::Rect* decode_mask_for_box);

    OrtMaskSession* session_ = nullptr;
    std::vector<float> det_buffer_;
    std::vector<float> proto_buffer_;
    bool has_proto_ = false;
    InferenceFrameLog last_yolo_log_;
    bool last_yolo_log_valid_ = false;

#if defined(MASK_OFA_USE_NVIDIA_OFA)
    cv::cuda::GpuMat gpu_bgr_;
    cv::cuda::GpuMat gpu_rgb_;
    cv::cuda::GpuMat gpu_float_;
    std::vector<cv::cuda::GpuMat> gpu_channels_;

    cv::cuda::GpuMat gpu_proto_;
    cv::cuda::GpuMat gpu_coeffs_;
    cv::cuda::GpuMat gpu_mask_flat_;
    cv::cuda::GpuMat gpu_mask_;
    cv::cuda::GpuMat gpu_sigmoid_tmp_;
    bool gpu_proto_valid_ = false;
#endif

    int input_size_;
    bool uses_cuda_ = false;
    bool preprocess_uses_cuda_ = false;
    bool postprocess_uses_cuda_ = false;
    int num_classes_;
    int num_mask_coeffs_;
    int proto_size_;
};
