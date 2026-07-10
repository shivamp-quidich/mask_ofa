#include "yolo_seg_detector.h"
#include "nv_of_flow.h"
#include "bg_homography.h"
#include "frozen_mask.h"
#include "inference_log.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <GLFW/glfw3.h>
#ifdef __APPLE__
#include <OpenGL/gl3.h>
#else
#include <GL/gl.h>
#endif
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

enum class SourceMode { None, Image, Camera, Video };

struct PreviewOptions {
    bool run_inference = true;
    bool interval_inference = false;
    bool show_detection = true;
    bool show_live_masks = true;
    bool show_stored_masks = true;
    bool show_flow_debug = false;
    bool show_homography_debug = false;
    int mask_store_interval_frames = 30;
    int player_mask_dilation_px = 8;
};

struct SelectedPlayerState {
    bool active = false;
    int detection_index = -1;
    cv::Rect last_box;
};

struct StoredMask {
    cv::Mat binary_mask;
    cv::Mat original_pixels;
    cv::Mat capture_homography;
};

struct KeyState {
    bool space = false;
    bool left = false;
    bool right = false;
    bool r = false;
};

inline constexpr float kStoredMaskOpacity = 0.75f;

GLuint upload_frame_texture(GLuint texture, const cv::Mat& bgr) {
    if (bgr.empty()) {
        return texture;
    }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    if (texture == 0) {
        glGenTextures(1, &texture);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    } else {
        glBindTexture(GL_TEXTURE_2D, texture);
    }

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, rgb.cols, rgb.rows, 0, GL_RGB, GL_UNSIGNED_BYTE,
                 rgb.data);
    return texture;
}

void glfw_error_callback(int error, const char* description) {
    std::cerr << "GLFW error " << error << ": " << description << '\n';
}

std::string default_model_path() {
    return "../seg_v8m_1312_sep22_iter15.onnx";
}

bool key_pressed_once(GLFWwindow* window, int key, bool& previous) {
    const bool now = glfwGetKey(window, key) == GLFW_PRESS;
    const bool pressed = now && !previous;
    previous = now;
    return pressed;
}

bool open_capture(cv::VideoCapture& cap, const std::string& source) {
    if (source.size() == 1 && std::isdigit(static_cast<unsigned char>(source[0]))) {
        return cap.open(std::stoi(source));
    }
    if (source.size() == 2 && std::isdigit(static_cast<unsigned char>(source[0])) &&
        std::isdigit(static_cast<unsigned char>(source[1]))) {
        return cap.open(std::stoi(source));
    }
    return cap.open(source);
}

std::string format_time(double seconds) {
    const int total_ms = static_cast<int>(seconds * 1000.0);
    const int ms = total_ms % 1000;
    const int total_s = total_ms / 1000;
    const int s = total_s % 60;
    const int m = (total_s / 60) % 60;
    const int h = total_s / 3600;

    char buffer[32];
    if (h > 0) {
        std::snprintf(buffer, sizeof(buffer), "%02d:%02d:%02d.%03d", h, m, s, ms);
    } else {
        std::snprintf(buffer, sizeof(buffer), "%02d:%02d.%03d", m, s, ms);
    }
    return buffer;
}

void draw_playback_overlay(cv::Mat& frame, bool paused, double position_s, double duration_s,
                           int frame_index, int total_frames, double fps) {
    const std::string status = paused ? "PAUSED" : "PLAYING";
    const std::string time_text =
        format_time(position_s) + " / " + (duration_s > 0 ? format_time(duration_s) : "--:--.---");
    const std::string frame_text =
        "Frame " + std::to_string(frame_index) +
        (total_frames > 0 ? " / " + std::to_string(total_frames) : "");
    const std::string fps_text = "FPS: " + std::to_string(static_cast<int>(fps + 0.5));

    cv::rectangle(frame, cv::Point(8, 8), cv::Point(360, 92), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(frame, status, cv::Point(16, 32), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                paused ? cv::Scalar(0, 200, 255) : cv::Scalar(0, 255, 0), 2);
    cv::putText(frame, time_text, cv::Point(16, 56), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(220, 220, 220), 1);
    cv::putText(frame, frame_text + "  " + fps_text, cv::Point(16, 78), cv::FONT_HERSHEY_SIMPLEX,
                0.55, cv::Scalar(220, 220, 220), 1);
}

cv::Rect clip_rect(const cv::Rect& rect, const cv::Size& bounds) {
    const int x = std::clamp(rect.x, 0, bounds.width - 1);
    const int y = std::clamp(rect.y, 0, bounds.height - 1);
    const int w = std::clamp(rect.width, 0, bounds.width - x);
    const int h = std::clamp(rect.height, 0, bounds.height - y);
    return {x, y, w, h};
}

float box_iou(const cv::Rect& a, const cv::Rect& b) {
    const cv::Rect inter = a & b;
    const float inter_area = static_cast<float>(inter.area());
    if (inter_area <= 0.f) {
        return 0.f;
    }
    const float union_area = static_cast<float>(a.area() + b.area() - inter.area());
    return union_area > 0.f ? inter_area / union_area : 0.f;
}

bool is_valid_homography(const cv::Mat& H) {
    return !H.empty() && H.rows == 3 && H.cols == 3 && H.type() == CV_64F;
}

void append_stored_mask(const cv::Mat& source_frame, const cv::Mat& scene_mask,
                        const cv::Mat& capture_homography,
                        std::vector<StoredMask>& stored_masks) {
    if (source_frame.empty() || scene_mask.empty() || scene_mask.type() != CV_8UC1 ||
        scene_mask.size() != source_frame.size() || !is_valid_homography(capture_homography)) {
        return;
    }

    StoredMask stored;
    stored.binary_mask = scene_mask.clone();
    stored.capture_homography = capture_homography.clone();
    stored.original_pixels = cv::Mat(source_frame.size(), source_frame.type(), cv::Scalar::all(0));
    source_frame.copyTo(stored.original_pixels, scene_mask);
    stored_masks.push_back(std::move(stored));

    constexpr size_t kMaxStoredMasks = 2000;
    if (stored_masks.size() > kMaxStoredMasks) {
        stored_masks.erase(stored_masks.begin(),
                           stored_masks.begin() + (stored_masks.size() - kMaxStoredMasks));
    }
}

void draw_stored_masks(cv::Mat& frame, const cv::Mat& source_frame,
                       const std::vector<StoredMask>& stored_masks,
                       const cv::Mat& current_homography) {
    const cv::Mat active_homography =
        is_valid_homography(current_homography) ? current_homography
                                                : cv::Mat::eye(3, 3, CV_64F);
    const cv::Mat& base_frame =
        (!source_frame.empty() && source_frame.size() == frame.size() &&
         source_frame.type() == frame.type())
            ? source_frame
            : frame;
    cv::Mat occupied_mask(frame.size(), CV_8U, cv::Scalar(0));

    for (const StoredMask& item : stored_masks) {
        if (item.binary_mask.empty() || item.original_pixels.empty() ||
            !is_valid_homography(item.capture_homography)) {
            continue;
        }

        cv::Mat capture_H_inv;
        if (!cv::invert(item.capture_homography, capture_H_inv)) {
            continue;
        }
        const cv::Mat H_rel = active_homography * capture_H_inv;

        cv::Mat warped_mask;
        cv::warpPerspective(item.binary_mask, warped_mask, H_rel, frame.size(), cv::INTER_NEAREST,
                            cv::BORDER_CONSTANT, cv::Scalar(0));
        if (warped_mask.empty() || cv::countNonZero(warped_mask) == 0) {
            continue;
        }

        cv::Mat draw_mask;
        cv::bitwise_not(occupied_mask, draw_mask);
        cv::bitwise_and(warped_mask, draw_mask, draw_mask);
        if (cv::countNonZero(draw_mask) == 0) {
            continue;
        }

        cv::Mat warped_pixels;
        cv::warpPerspective(item.original_pixels, warped_pixels, H_rel, frame.size(),
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));

        cv::Mat blended;
        cv::addWeighted(base_frame, 1.f - kStoredMaskOpacity, warped_pixels,
                        kStoredMaskOpacity, 0.f, blended);
        blended.copyTo(frame, draw_mask);
        cv::bitwise_or(occupied_mask, draw_mask, occupied_mask);
    }
}

void maybe_store_scene_mask(int& store_counter, int store_interval_frames, bool selection_active,
                            const cv::Mat& frame, const Detection* detection,
                            const cv::Mat& capture_homography,
                            std::vector<StoredMask>& stored_masks) {
    if (!selection_active || frame.empty() || detection == nullptr ||
        !is_valid_homography(capture_homography)) {
        return;
    }

    const int interval = std::max(1, store_interval_frames);
    store_counter += 1;
    if (store_counter % interval != 0) {
        return;
    }

    // Store the live player mask in capture-frame coordinates. draw_stored_masks then
    // applies H_now * inv(H_capture) so only camera motion is compensated — not a
    // second warp of an already-warped frozen mask (which collapses all ghosts).
    const cv::Mat scene_mask = buildFullFramePlayerMask(frame.size(), *detection);
    if (scene_mask.empty() || cv::countNonZero(scene_mask) == 0) {
        return;
    }
    append_stored_mask(frame, scene_mask, capture_homography, stored_masks);
}

int match_selected_detection(const SelectedPlayerState& selected,
                             const std::vector<Detection>& detections);

bool maybe_start_scene_mask_tracking(SelectedPlayerState& selected,
                                     const std::vector<Detection>& detections,
                                     int& store_counter, int /*store_interval_frames*/,
                                     const cv::Mat& frame, FrozenMaskTracker& frozen_mask_tracker,
                                     cv::Mat& warped_mask, cv::Mat& prev_frame,
                                     std::vector<cv::Point2f>& flow_src_pts,
                                     std::vector<cv::Point2f>& flow_dst_pts,
                                     std::vector<uchar>& homography_inlier_mask, cv::Mat& H_bg,
                                     NvOFFlowEngine& ofa_engine,
                                     BackgroundHomographyTracker& homography_tracker,
                                     double& ofa_ms, double& homography_ms,
                                     std::vector<StoredMask>& stored_masks) {
    if (!selected.active || frozen_mask_tracker.active() || frame.empty()) {
        return false;
    }

    const int matched = match_selected_detection(selected, detections);
    if (matched < 0) {
        return false;
    }

    selected.detection_index = matched;
    selected.last_box = detections[matched].box;

    // Start mask generation on the current frame; later masks still use the store interval.
    store_counter = 0;
    frozen_mask_tracker.initialize(frame.size(), detections[matched]);
    if (!frozen_mask_tracker.warpToCurrentFrame(frame.size(), warped_mask)) {
        frozen_mask_tracker.reset();
        return false;
    }

    const cv::Mat scene_mask = buildFullFramePlayerMask(frame.size(), detections[matched]);
    append_stored_mask(frame, scene_mask, frozen_mask_tracker.cumulativeHomography(),
                       stored_masks);

    prev_frame = frame.clone();
    flow_src_pts.clear();
    flow_dst_pts.clear();
    homography_inlier_mask.clear();
    H_bg.release();
    ofa_engine.reset();
    homography_tracker.reset();
    ofa_ms = 0.0;
    homography_ms = 0.0;
    return true;
}

int find_clicked_detection(const std::vector<Detection>& detections, const cv::Point& click) {
    int best_index = -1;
    float best_conf = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
        if (detections[i].box.contains(click) && detections[i].confidence > best_conf) {
            best_conf = detections[i].confidence;
            best_index = i;
        }
    }
    return best_index;
}

int match_selected_detection(const SelectedPlayerState& selected,
                             const std::vector<Detection>& detections) {
    if (!selected.active || selected.last_box.width <= 0 || selected.last_box.height <= 0) {
        return -1;
    }

    if (selected.detection_index >= 0 &&
        selected.detection_index < static_cast<int>(detections.size()) &&
        box_iou(detections[selected.detection_index].box, selected.last_box) > 0.3f) {
        return selected.detection_index;
    }

    int best_index = -1;
    float best_iou = 0.05f;
    for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
        const float overlap = box_iou(detections[i].box, selected.last_box);
        if (overlap > best_iou) {
            best_iou = overlap;
            best_index = i;
        }
    }
    return best_index;
}

void update_selected_player(SelectedPlayerState& selected, const std::vector<Detection>& detections) {
    if (!selected.active) {
        return;
    }

    const int matched = match_selected_detection(selected, detections);
    if (matched < 0) {
        return;
    }

    selected.detection_index = matched;
    selected.last_box = detections[matched].box;
}

void clear_selection(SelectedPlayerState& selected, std::vector<StoredMask>& stored_masks,
                     int& store_counter) {
    selected.active = false;
    selected.detection_index = -1;
    selected.last_box = cv::Rect();
    stored_masks.clear();
    store_counter = 0;
}

void drawFlowDebug(cv::Mat& frame, const std::vector<cv::Point2f>& src_pts,
                   const std::vector<cv::Point2f>& dst_pts, bool filter_inliers,
                   const std::vector<uchar>& inlier_mask) {
    if (src_pts.size() != dst_pts.size() || src_pts.empty()) {
        return;
    }

    for (size_t i = 0; i < src_pts.size(); ++i) {
        if (filter_inliers && !inlier_mask.empty() && i < inlier_mask.size() &&
            inlier_mask[i] == 0) {
            continue;
        }
        cv::arrowedLine(frame, src_pts[i], dst_pts[i], cv::Scalar(0, 255, 255), 1, cv::LINE_AA,
                        0, 0.25);
    }
}

void drawHomographyDebug(cv::Mat& frame, const std::vector<cv::Point2f>& src_pts,
                         const std::vector<cv::Point2f>& dst_pts,
                         const std::vector<uchar>& inlier_mask) {
    if (src_pts.size() != dst_pts.size() || src_pts.empty()) {
        return;
    }

    for (size_t i = 0; i < src_pts.size(); ++i) {
        const bool inlier =
            inlier_mask.empty() || (i < inlier_mask.size() && inlier_mask[i] != 0);
        const cv::Scalar color = inlier ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        cv::circle(frame, src_pts[i], 2, color, cv::FILLED, cv::LINE_AA);
        cv::circle(frame, dst_pts[i], 2, color, cv::FILLED, cv::LINE_AA);
        cv::line(frame, src_pts[i], dst_pts[i], color, 1, cv::LINE_AA);
    }
}

void reset_motion_tracking(cv::Mat& prev_frame, std::vector<cv::Point2f>& flow_src_pts,
                           std::vector<cv::Point2f>& flow_dst_pts,
                           std::vector<uchar>& homography_inlier_mask, cv::Mat& H_bg,
                           cv::Mat& warped_mask, NvOFFlowEngine& ofa_engine,
                           BackgroundHomographyTracker& homography_tracker,
                           FrozenMaskTracker& frozen_mask_tracker, double& ofa_ms,
                           double& homography_ms) {
    prev_frame.release();
    flow_src_pts.clear();
    flow_dst_pts.clear();
    homography_inlier_mask.clear();
    H_bg.release();
    warped_mask.release();
    ofa_engine.reset();
    homography_tracker.reset();
    frozen_mask_tracker.reset();
    ofa_ms = 0.0;
    homography_ms = 0.0;
}

void begin_player_selection(int detection_index, const cv::Mat& frame,
                            const Detection& detection, SelectedPlayerState& selected,
                            std::vector<StoredMask>& stored_masks, int& store_counter,
                            FrozenMaskTracker& frozen_mask_tracker, cv::Mat& warped_mask,
                            cv::Mat& prev_frame, NvOFFlowEngine& ofa_engine,
                            BackgroundHomographyTracker& homography_tracker,
                            std::vector<cv::Point2f>& flow_src_pts,
                            std::vector<cv::Point2f>& flow_dst_pts,
                            std::vector<uchar>& homography_inlier_mask, cv::Mat& H_bg,
                            double& ofa_ms, double& homography_ms) {
    selected.active = true;
    selected.detection_index = detection_index;
    selected.last_box = detection.box;

    stored_masks.clear();
    store_counter = 0;
    frozen_mask_tracker.reset();
    warped_mask.release();

    ofa_engine.reset();
    homography_tracker.reset();
    flow_src_pts.clear();
    flow_dst_pts.clear();
    homography_inlier_mask.clear();
    H_bg.release();
    ofa_ms = 0.0;
    homography_ms = 0.0;
    prev_frame = frame.clone();

    // Generate the first mask immediately on the clicked/current frame.
    frozen_mask_tracker.initialize(frame.size(), detection);
    if (frozen_mask_tracker.warpToCurrentFrame(frame.size(), warped_mask)) {
        const cv::Mat scene_mask = buildFullFramePlayerMask(frame.size(), detection);
        append_stored_mask(frame, scene_mask, frozen_mask_tracker.cumulativeHomography(),
                           stored_masks);
    } else {
        frozen_mask_tracker.reset();
        warped_mask.release();
    }
}

cv::Mat render_frame(const cv::Mat& frame, const std::vector<Detection>& detections,
                     YoloSegDetector* detector, const PreviewOptions& options,
                     int selected_index,
                     const std::vector<StoredMask>& stored_masks,
                     const cv::Mat& current_homography,
                     const std::vector<cv::Point2f>& flow_src_pts,
                     const std::vector<cv::Point2f>& flow_dst_pts,
                     const std::vector<uchar>& homography_inlier_mask) {
    if (frame.empty()) {
        return {};
    }

    const cv::Mat source_frame = frame.clone();
    cv::Mat vis = source_frame.clone();
    if (options.run_inference && detector) {
        const bool show_live_masks = options.show_live_masks;
        const bool show_yolo_overlay = options.show_detection || show_live_masks;
        if (show_yolo_overlay) {
            vis = detector->draw(vis, detections, options.show_detection, show_live_masks,
                                   selected_index);
        }
    }
    if (options.show_stored_masks && !stored_masks.empty()) {
        draw_stored_masks(vis, source_frame, stored_masks, current_homography);
    }

    if (options.show_flow_debug) {
        drawFlowDebug(vis, flow_src_pts, flow_dst_pts, options.show_homography_debug,
                      homography_inlier_mask);
    }
    if (options.show_homography_debug) {
        drawHomographyDebug(vis, flow_src_pts, flow_dst_pts, homography_inlier_mask);
    }

    return vis;
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program
              << " [--model path.onnx] [--video path | --image path | --camera index]\n"
              << "\n"
              << "Video controls:\n"
              << "  Space       pause / resume\n"
              << "  Left/Right  step one frame (paused)\n"
              << "  R           restart video\n"
              << "\n"
              << "Selection:\n"
              << "  Pause video (or use image), then click a player in the preview\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = default_model_path();
    std::string image_path;
    std::string video_path;
    int camera_index = -1;
    SourceMode source_mode = SourceMode::None;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "--video" || arg == "-v") && i + 1 < argc) {
            video_path = argv[++i];
            source_mode = SourceMode::Video;
        } else if ((arg == "--image" || arg == "-i") && i + 1 < argc) {
            image_path = argv[++i];
            source_mode = SourceMode::Image;
        } else if ((arg == "--camera" || arg == "-c") && i + 1 < argc) {
            camera_index = std::stoi(argv[++i]);
            source_mode = SourceMode::Camera;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            print_usage(argv[0]);
            return 1;
        }
    }

    glfwSetErrorCallback(glfw_error_callback);
    if (!glfwInit()) {
        return 1;
    }

    const char* glsl_version = "#version 130";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

    GLFWwindow* window =
        glfwCreateWindow(1600, 900, "Mask OFA - YOLO Seg Preview", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl_version);

    InferenceLogger inference_logger("logs/inference");
    std::cout << "Full-pipeline timing logs: logs/inference/inference_XXXXXX.log\n";

    enum class DetectorLoadState { Loading, Ready, Failed };
    std::unique_ptr<YoloSegDetector> detector;
    std::mutex detector_mutex;
    std::atomic<DetectorLoadState> detector_state{DetectorLoadState::Loading};
    std::string detector_error;
    std::thread detector_load_thread([&]() {
        try {
            auto loaded = std::make_unique<YoloSegDetector>(model_path);
            std::lock_guard<std::mutex> lock(detector_mutex);
            detector = std::move(loaded);
            detector_state = DetectorLoadState::Ready;
        } catch (const std::exception& e) {
            detector_error = e.what();
            detector_state = DetectorLoadState::Failed;
        }
    });

    cv::VideoCapture capture;
    cv::Mat frame;
    cv::Mat display;
    std::vector<Detection> detections;
    SelectedPlayerState selected;
    std::vector<StoredMask> stored_masks;
    int store_counter = 0;

    NvOFFlowEngine ofa_engine;
    BackgroundHomographyTracker homography_tracker;
    FrozenMaskTracker frozen_mask_tracker;
    cv::Mat prev_frame;
    std::vector<cv::Point2f> flow_src_pts;
    std::vector<cv::Point2f> flow_dst_pts;
    std::vector<uchar> homography_inlier_mask;
    cv::Mat H_bg;
    cv::Mat warped_mask;
    double ofa_ms = 0.0;
    double homography_ms = 0.0;

    PreviewOptions options;
    float conf_threshold = 0.65f;
    float iou_threshold = 0.65f;
    double inference_ms = 0.0;

    bool video_mode = false;
    bool paused = false;
    bool restart = false;
    int step = 0;
    int frame_index = 0;
    int total_frames = 0;
    double source_fps = 30.0;
    double frame_delay_ms = 1000.0 / 30.0;
    double duration_s = 0.0;
    KeyState key_state;

    char path_buffer[512] = {};
    char video_buffer[512] = {};

    if (source_mode == SourceMode::Video) {
        if (!open_capture(capture, video_path) || !capture.isOpened()) {
            std::cerr << "Failed to open video: " << video_path << '\n';
            glfwTerminate();
            return 1;
        }
        video_mode = true;
        std::strncpy(video_buffer, video_path.c_str(), sizeof(video_buffer) - 1);
        source_fps = capture.get(cv::CAP_PROP_FPS);
        if (source_fps <= 1.0) {
            source_fps = 30.0;
        }
        frame_delay_ms = 1000.0 / source_fps;
        total_frames = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_COUNT));
        duration_s = (total_frames > 0) ? (total_frames / source_fps) : 0.0;
    } else if (source_mode == SourceMode::Image) {
        std::strncpy(path_buffer, image_path.c_str(), sizeof(path_buffer) - 1);
        frame = cv::imread(image_path);
        if (frame.empty()) {
            std::cerr << "Failed to load image: " << image_path << '\n';
        }
    } else if (source_mode == SourceMode::Camera) {
        if (!capture.open(camera_index)) {
            std::cerr << "Failed to open camera: " << camera_index << '\n';
        }
    } else if (source_mode == SourceMode::None) {
        if (!capture.open(0)) {
            std::cerr << "No source specified; webcam unavailable.\n";
        } else {
            source_mode = SourceMode::Camera;
            camera_index = 0;
        }
    }

    GLuint tex_preview = 0;
    auto last_tick = std::chrono::steady_clock::now();
    int inference_frame_counter = 0;

    auto run_detection = [&](bool force = false) {
        if (frame.empty() || !options.run_inference ||
            detector_state != DetectorLoadState::Ready) {
            if (!options.run_inference) {
                detections.clear();
            }
            return;
        }

        if (!force && options.interval_inference) {
            const int interval = std::max(1, options.mask_store_interval_frames);
            inference_frame_counter += 1;
            if (inference_frame_counter % interval != 0) {
                return;  // keep previous detections / masks
            }
        }

        std::lock_guard<std::mutex> lock(detector_mutex);
        if (!detector) {
            detections.clear();
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const cv::Rect* mask_target =
            selected.active ? &selected.last_box : nullptr;
        detections = detector->detect(frame, conf_threshold, iou_threshold, mask_target);
        const auto t1 = std::chrono::steady_clock::now();
        inference_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        // std::cout << "YOLO inference frame " << frame_index << ": " << inference_ms << " ms\n";
    };

    bool detector_was_ready = false;

    while (!glfwWindowShouldClose(window)) {
        const auto loop_start = std::chrono::steady_clock::now();
        glfwPollEvents();

        bool frame_changed = false;

        if (video_mode) {
            if (key_pressed_once(window, GLFW_KEY_SPACE, key_state.space)) {
                paused = !paused;
            } else if (key_pressed_once(window, GLFW_KEY_R, key_state.r)) {
                restart = true;
                paused = false;
            } else if (paused && key_pressed_once(window, GLFW_KEY_LEFT, key_state.left)) {
                step = -1;
            } else if (paused && key_pressed_once(window, GLFW_KEY_RIGHT, key_state.right)) {
                step = 1;
            }

            if (restart) {
                capture.set(cv::CAP_PROP_POS_FRAMES, 0);
                frame_index = 0;
                restart = false;
                detections.clear();
                inference_frame_counter = 0;
                clear_selection(selected, stored_masks, store_counter);
                reset_motion_tracking(prev_frame, flow_src_pts, flow_dst_pts, homography_inlier_mask,
                                      H_bg, warped_mask, ofa_engine, homography_tracker,
                                      frozen_mask_tracker, ofa_ms, homography_ms);
            }

            if (!paused || step != 0) {
                if (step < 0) {
                    const int target = std::max(0, frame_index + step);
                    capture.set(cv::CAP_PROP_POS_FRAMES, target);
                    frame_index = target;
                    step = 0;
                } else if (step > 0) {
                    step = 0;
                }

                cv::Mat next_frame;
                if (!capture.read(next_frame) || next_frame.empty()) {
                    if (!paused) {
                        capture.set(cv::CAP_PROP_POS_FRAMES, 0);
                        frame_index = 0;
                        detections.clear();
                        if (!capture.read(next_frame) || next_frame.empty()) {
                            break;
                        }
                        frame_changed = true;
                    }
                } else {
                    frame = next_frame;
                    frame_index = static_cast<int>(capture.get(cv::CAP_PROP_POS_FRAMES));
                    frame_changed = true;
                }
            }
        } else if (source_mode == SourceMode::Camera && capture.isOpened()) {
            cv::Mat cam_frame;
            if (capture.read(cam_frame) && !cam_frame.empty()) {
                frame = cam_frame;
                frame_changed = true;
            }
        }

        const bool detector_ready = detector_state == DetectorLoadState::Ready;
        if (detector_ready && !detector_was_ready && !frame.empty() && options.run_inference) {
            run_detection(true);
        }
        detector_was_ready = detector_ready;

        if (frame_changed && !frame.empty()) {
            const auto pipeline_t0 = std::chrono::steady_clock::now();
            if (detector_ready) {
                std::lock_guard<std::mutex> lock(detector_mutex);
                if (detector) {
                    detector->clear_last_yolo_log();
                }
            }
            run_detection();
            update_selected_player(selected, detections);

            const bool started_tracking = maybe_start_scene_mask_tracking(
                selected, detections, store_counter, options.mask_store_interval_frames, frame,
                frozen_mask_tracker, warped_mask, prev_frame, flow_src_pts, flow_dst_pts,
                homography_inlier_mask, H_bg, ofa_engine, homography_tracker, ofa_ms,
                homography_ms, stored_masks);

            if (!prev_frame.empty() && frozen_mask_tracker.active() && !started_tracking) {
                cv::Mat excluded_mask;
                if (selected.active) {
                    const int matched = match_selected_detection(selected, detections);
                    if (matched >= 0) {
                        excluded_mask = buildExcludedPlayerMask(
                            frame.size(), detections[matched], options.player_mask_dilation_px);
                    }
                }

                const auto ofa_t0 = std::chrono::steady_clock::now();
                computeBackgroundCorrespondences(prev_frame, frame, excluded_mask, flow_src_pts,
                                                 flow_dst_pts, ofa_engine);
                const auto ofa_t1 = std::chrono::steady_clock::now();
                ofa_ms = std::chrono::duration<double, std::milli>(ofa_t1 - ofa_t0).count();

                const auto hg_t0 = std::chrono::steady_clock::now();
                homography_tracker.update(flow_src_pts, flow_dst_pts, H_bg, homography_inlier_mask);
                const auto hg_t1 = std::chrono::steady_clock::now();
                homography_ms = std::chrono::duration<double, std::milli>(hg_t1 - hg_t0).count();

                if (frozen_mask_tracker.active()) {
                    frozen_mask_tracker.updateCumulativeHomography(
                        H_bg, homography_tracker.last_estimate_accepted());
                    frozen_mask_tracker.warpToCurrentFrame(frame.size(), warped_mask);

                    const Detection* store_detection = nullptr;
                    if (selected.active) {
                        const int matched = match_selected_detection(selected, detections);
                        if (matched >= 0) {
                            store_detection = &detections[matched];
                        }
                    }
                    maybe_store_scene_mask(store_counter, options.mask_store_interval_frames,
                                           selected.active, frame, store_detection,
                                           frozen_mask_tracker.cumulativeHomography(),
                                           stored_masks);
                }
            } else {
                flow_src_pts.clear();
                flow_dst_pts.clear();
                homography_inlier_mask.clear();
                ofa_ms = 0.0;
                homography_ms = 0.0;
            }
            prev_frame = frame.clone();

            const int selected_index_for_render =
                selected.active ? match_selected_detection(selected, detections) : -1;
            if (selected.active && selected_index_for_render >= 0) {
                selected.detection_index = selected_index_for_render;
                selected.last_box = detections[selected_index_for_render].box;
            }

            YoloSegDetector* detector_ptr = nullptr;
            if (detector_ready) {
                std::lock_guard<std::mutex> lock(detector_mutex);
                detector_ptr = detector.get();
            }
            const auto render_t0 = std::chrono::steady_clock::now();
            display = render_frame(frame, detections, detector_ptr, options,
                                   selected_index_for_render, stored_masks,
                                   frozen_mask_tracker.cumulativeHomography(), flow_src_pts,
                                   flow_dst_pts, homography_inlier_mask);
            const auto render_t1 = std::chrono::steady_clock::now();
            const double render_ms =
                std::chrono::duration<double, std::milli>(render_t1 - render_t0).count();
            const auto pipeline_t1 = std::chrono::steady_clock::now();
            const double pipeline_ms =
                std::chrono::duration<double, std::milli>(pipeline_t1 - pipeline_t0).count();

            InferenceFrameLog entry;
            entry.detection_count = static_cast<int>(detections.size());
            entry.total_ms = pipeline_ms;
            if (detector_ptr && detector_ptr->has_last_yolo_log()) {
                const auto& yolo = detector_ptr->last_yolo_log();
                entry.uses_cuda = yolo.uses_cuda;
                entry.input_size = yolo.input_size;
                entry.detection_count = yolo.detection_count;
                entry.stages = yolo.stages;
            }
#if defined(MASK_OFA_USE_NVIDIA_OFA)
            const ComputeDevice ofa_device = ComputeDevice::GPU;
#else
            const ComputeDevice ofa_device = ComputeDevice::CPU;
#endif
            entry.stages.push_back({"ofa_background_flow", ofa_device, ofa_ms});
            entry.stages.push_back({"homography_update", ComputeDevice::CPU, homography_ms});
            entry.stages.push_back({"render_overlays", ComputeDevice::CPU, render_ms});
            inference_logger.write(entry);

            if (video_mode) {
                const auto now = std::chrono::steady_clock::now();
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(now - last_tick).count();
                const double display_fps = (elapsed_ms > 0.0) ? (1000.0 / elapsed_ms) : 0.0;
                last_tick = now;
                const double position_s = frame_index / source_fps;
                draw_playback_overlay(display, paused, position_s, duration_s, frame_index,
                                      total_frames, display_fps);
            }
        } else if (!options.run_inference) {
            detections.clear();
        }

        const int selected_index =
            selected.active ? match_selected_detection(selected, detections) : -1;
        if (selected.active && selected_index >= 0) {
            selected.detection_index = selected_index;
            selected.last_box = detections[selected_index].box;
        }

        if (!frame.empty() && !frame_changed) {
            YoloSegDetector* detector_ptr = nullptr;
            if (detector_ready) {
                std::lock_guard<std::mutex> lock(detector_mutex);
                detector_ptr = detector.get();
            }
            display = render_frame(frame, detections, detector_ptr, options, selected_index,
                                   stored_masks, frozen_mask_tracker.cumulativeHomography(),
                                   flow_src_pts, flow_dst_pts, homography_inlier_mask);
            if (video_mode) {
                const auto now = std::chrono::steady_clock::now();
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(now - last_tick).count();
                const double display_fps = (elapsed_ms > 0.0) ? (1000.0 / elapsed_ms) : 0.0;
                last_tick = now;
                const double position_s = frame_index / source_fps;
                draw_playback_overlay(display, paused, position_s, duration_s, frame_index,
                                      total_frames, display_fps);
            }
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        constexpr float kControlsWidth = 420.f;
        ImGui::SetNextWindowPos(ImVec2(0, 0), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(kControlsWidth, io.DisplaySize.y), ImGuiCond_Always);
        ImGui::Begin("Controls", nullptr,
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
        ImGui::Text("Model: %s", model_path.c_str());
        if (detector_state == DetectorLoadState::Loading) {
            ImGui::TextColored(ImVec4(1.f, 0.85f, 0.3f, 1.f), "Loading...");
        } else if (detector_state == DetectorLoadState::Ready) {
            ImGui::TextColored(ImVec4(0.4f, 1.f, 0.4f, 1.f), "Ready");
        } else {
            ImGui::TextColored(ImVec4(1.f, 0.3f, 0.3f, 1.f), "Failed: %s",
                               detector_error.empty() ? "unknown error" : detector_error.c_str());
        }
        ImGui::Separator();

        ImGui::InputText("Video path", video_buffer, sizeof(video_buffer));
        if (ImGui::Button("Load video")) {
            if (capture.isOpened()) {
                capture.release();
            }
            if (open_capture(capture, video_buffer) && capture.isOpened()) {
                video_mode = true;
                source_mode = SourceMode::Video;
                video_path = video_buffer;
                paused = false;
                restart = false;
                step = 0;
                frame_index = 0;
                detections.clear();
                inference_frame_counter = 0;
                clear_selection(selected, stored_masks, store_counter);
                reset_motion_tracking(prev_frame, flow_src_pts, flow_dst_pts, homography_inlier_mask,
                                      H_bg, warped_mask, ofa_engine, homography_tracker,
                                      frozen_mask_tracker, ofa_ms, homography_ms);
                source_fps = capture.get(cv::CAP_PROP_FPS);
                if (source_fps <= 1.0) {
                    source_fps = 30.0;
                }
                frame_delay_ms = 1000.0 / source_fps;
                total_frames = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_COUNT));
                duration_s = (total_frames > 0) ? (total_frames / source_fps) : 0.0;
            } else {
                ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "Failed to open video");
            }
        }

        ImGui::InputText("Image path", path_buffer, sizeof(path_buffer));
        if (ImGui::Button("Load image")) {
            frame = cv::imread(path_buffer);
            video_mode = false;
            source_mode = SourceMode::Image;
            if (capture.isOpened()) {
                capture.release();
            }
            if (frame.empty()) {
                ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "Failed to load image");
            } else {
                inference_frame_counter = 0;
                clear_selection(selected, stored_masks, store_counter);
                reset_motion_tracking(prev_frame, flow_src_pts, flow_dst_pts, homography_inlier_mask,
                                      H_bg, warped_mask, ofa_engine, homography_tracker,
                                      frozen_mask_tracker, ofa_ms, homography_ms);
                run_detection(true);
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Webcam")) {
            if (capture.isOpened()) {
                capture.release();
            }
            video_mode = false;
            source_mode = SourceMode::Camera;
            if (!capture.open(0)) {
                ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "Webcam unavailable");
            }
        }

        ImGui::Separator();
        ImGui::SliderFloat("Confidence", &conf_threshold, 0.05f, 0.95f, "%.2f");
        ImGui::SliderFloat("IoU", &iou_threshold, 0.05f, 0.95f, "%.2f");
        ImGui::Checkbox("Run inference", &options.run_inference);
        ImGui::Checkbox("YOLO every N frames", &options.interval_inference);
        if (options.interval_inference) {
            ImGui::TextDisabled("Uses Store every N frames (%d)",
                                std::max(1, options.mask_store_interval_frames));
        }
        ImGui::Checkbox("Player boxes", &options.show_detection);

        ImGui::Separator();
        ImGui::Text("Visualization");
        ImGui::Checkbox("Live player masks (orange/green)", &options.show_live_masks);
        ImGui::Checkbox("Stored mask trail", &options.show_stored_masks);
        ImGui::Checkbox("Flow debug vectors", &options.show_flow_debug);
        ImGui::Checkbox("Homography inlier debug", &options.show_homography_debug);
        if (options.show_flow_debug && options.show_homography_debug) {
            ImGui::TextDisabled("Flow debug uses inlier filtering when homography debug is on.");
        }

        ImGui::Separator();
        ImGui::Text("Optical flow (NVIDIA OFA)");
        ImGui::Text("Status: %s", ofa_engine.available() ? "available" : "unavailable");
        ImGui::Text("Background correspondences: %d", static_cast<int>(flow_src_pts.size()));
        ImGui::Text("OFA compute: %.1f ms", ofa_ms);
        ImGui::SliderInt("Player mask dilation", &options.player_mask_dilation_px, 0, 64);

        ImGui::Separator();
        ImGui::Text("Background homography");
        if (homography_tracker.last_estimate_accepted()) {
            ImGui::TextColored(ImVec4(0.4f, 1.f, 0.4f, 1.f), "Status: accepted");
        } else if (homography_tracker.used_fallback()) {
            ImGui::TextColored(ImVec4(1.f, 0.8f, 0.3f, 1.f), "Status: fallback (%s)",
                                homography_tracker.has_valid_homography() ? "previous H"
                                                                          : "identity");
        } else {
            ImGui::TextDisabled("Status: waiting");
        }
        ImGui::Text("Inliers: %d / %d (%.0f%%)", homography_tracker.last_inlier_count(),
                    static_cast<int>(flow_src_pts.size()),
                    homography_tracker.last_inlier_ratio() * 100.0);
        ImGui::Text("Homography compute: %.1f ms", homography_ms);
        if (!H_bg.empty() && H_bg.rows == 3 && H_bg.cols == 3) {
            ImGui::Text("H_bg[0]: %.3f %.3f %.3f", H_bg.at<double>(0, 0), H_bg.at<double>(0, 1),
                        H_bg.at<double>(0, 2));
            ImGui::Text("H_bg[1]: %.3f %.3f %.3f", H_bg.at<double>(1, 0), H_bg.at<double>(1, 1),
                        H_bg.at<double>(1, 2));
            ImGui::Text("H_bg[2]: %.3f %.3f %.3f", H_bg.at<double>(2, 0), H_bg.at<double>(2, 1),
                        H_bg.at<double>(2, 2));
        }

        ImGui::Separator();
        ImGui::Text("Frozen scene mask");
        ImGui::Text("Tracker: %s", frozen_mask_tracker.active() ? "active" : "inactive");
        if (frozen_mask_tracker.active()) {
            const cv::Mat& cum_H = frozen_mask_tracker.cumulativeHomography();
            if (!cum_H.empty() && cum_H.rows == 3 && cum_H.cols == 3) {
                ImGui::Text("cumulative_H[0]: %.3f %.3f %.3f", cum_H.at<double>(0, 0),
                            cum_H.at<double>(0, 1), cum_H.at<double>(0, 2));
                ImGui::Text("cumulative_H[1]: %.3f %.3f %.3f", cum_H.at<double>(1, 0),
                            cum_H.at<double>(1, 1), cum_H.at<double>(1, 2));
                ImGui::Text("cumulative_H[2]: %.3f %.3f %.3f", cum_H.at<double>(2, 0),
                            cum_H.at<double>(2, 1), cum_H.at<double>(2, 2));
            }
            ImGui::Text("Warped mask pixels: %d",
                        warped_mask.empty() ? 0 : cv::countNonZero(warped_mask));
        }

        ImGui::Separator();
        ImGui::Text("Player selection");
        if (selected.active) {
            float conf = 0.f;
            if (selected.detection_index >= 0 &&
                selected.detection_index < static_cast<int>(detections.size())) {
                conf = detections[selected.detection_index].confidence;
            }
            ImGui::Text("Selected: player %d%%  [%d,%d %dx%d]",
                        static_cast<int>(conf * 100.f), selected.last_box.x, selected.last_box.y,
                        selected.last_box.width, selected.last_box.height);
            if (!frozen_mask_tracker.active()) {
                ImGui::Text("Starting mask on current frame...");
            }
            if (ImGui::Button("Clear selection")) {
                clear_selection(selected, stored_masks, store_counter);
                reset_motion_tracking(prev_frame, flow_src_pts, flow_dst_pts, homography_inlier_mask,
                                      H_bg, warped_mask, ofa_engine, homography_tracker,
                                      frozen_mask_tracker, ofa_ms, homography_ms);
            }
        } else {
            ImGui::TextWrapped("Pause (video) and click a player in the preview to select.");
        }
        ImGui::SliderInt("Store every N frames (OFA)", &options.mask_store_interval_frames, 1, 120);
        if (source_fps > 0.0) {
            ImGui::Text("Store every %.2f sec", options.mask_store_interval_frames / source_fps);
        }
        ImGui::Text("Stored scene masks: %d", static_cast<int>(stored_masks.size()));
        if (ImGui::Button("Clear stored masks")) {
            stored_masks.clear();
            store_counter = 0;
        }

        ImGui::Separator();
        ImGui::Text("Detections: %d", static_cast<int>(detections.size()));
        if (detector_ready) {
            std::lock_guard<std::mutex> lock(detector_mutex);
            if (detector) {
                ImGui::Text("Device: %s", detector->uses_cuda() ? "CUDA" : "CPU");
                ImGui::Text("Input size: %d", detector->input_size());
            }
        }
        ImGui::Text("Inference: %.1f ms", inference_ms);

        if (video_mode) {
            ImGui::Separator();
            ImGui::Text("Playback");
            if (ImGui::Button(paused ? "Resume" : "Pause")) {
                paused = !paused;
            }
            ImGui::SameLine();
            if (ImGui::Button("Restart")) {
                restart = true;
            }
            ImGui::TextWrapped("Space: pause/resume");
            ImGui::TextWrapped("Left/Right: step frame (paused)");
            ImGui::TextWrapped("R: restart");
        }

        if (!detections.empty()) {
            ImGui::Separator();
            ImGui::Text("Results:");
            for (size_t i = 0; i < detections.size(); ++i) {
                const auto& d = detections[i];
                ImGui::BulletText("player %d%%  [%d,%d %dx%d]",
                                  static_cast<int>(d.confidence * 100.f), d.box.x, d.box.y,
                                  d.box.width, d.box.height);
            }
        }

        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(kControlsWidth + 10.f, 0), ImGuiCond_Always);
        ImGui::SetNextWindowSize(
            ImVec2(std::max(100.f, io.DisplaySize.x - kControlsWidth - 10.f), io.DisplaySize.y),
            ImGuiCond_Always);
        ImGui::Begin("Preview", nullptr,
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
        if (!display.empty()) {
            const float panel_w = ImGui::GetContentRegionAvail().x;
            const float max_h = ImGui::GetContentRegionAvail().y - 10.f;
            const float scale = std::min(panel_w / display.cols, max_h / display.rows);
            const ImVec2 img_size(display.cols * scale, display.rows * scale);
            tex_preview = upload_frame_texture(tex_preview, display);
            ImGui::Image(reinterpret_cast<void*>(static_cast<intptr_t>(tex_preview)), img_size);

            const bool can_select =
                detector_ready &&
                ((video_mode && paused) || source_mode == SourceMode::Image ||
                 (!video_mode && source_mode != SourceMode::Image && !frame.empty()));
            if (can_select && options.run_inference && ImGui::IsItemHovered() &&
                ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !detections.empty()) {
                const ImVec2 item_min = ImGui::GetItemRectMin();
                const ImVec2 mouse = ImGui::GetMousePos();
                const float local_x = (mouse.x - item_min.x) / std::max(1.0f, img_size.x);
                const float local_y = (mouse.y - item_min.y) / std::max(1.0f, img_size.y);
                const int px = std::clamp(static_cast<int>(std::round(local_x * display.cols)), 0,
                                          std::max(0, display.cols - 1));
                const int py = std::clamp(static_cast<int>(std::round(local_y * display.rows)), 0,
                                          std::max(0, display.rows - 1));
                const int picked = find_clicked_detection(detections, cv::Point(px, py));
                if (picked >= 0) {
                    {
                        std::lock_guard<std::mutex> lock(detector_mutex);
                        if (detector) {
                            detector->ensure_mask(detections[picked]);
                        }
                    }
                    begin_player_selection(picked, frame, detections[picked], selected, stored_masks,
                                           store_counter, frozen_mask_tracker, warped_mask,
                                           prev_frame, ofa_engine, homography_tracker,
                                           flow_src_pts, flow_dst_pts, homography_inlier_mask, H_bg,
                                           ofa_ms, homography_ms);
                }
            }
        } else {
            ImGui::TextWrapped("Load a video, image, or enable webcam to start.");
        }
        ImGui::End();

        ImGui::Render();
        const int display_w = static_cast<int>(io.DisplaySize.x);
        const int display_h = static_cast<int>(io.DisplaySize.y);
        glViewport(0, 0, display_w, display_h);
        glClearColor(0.12f, 0.12f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);

        if (video_mode && !paused) {
            const auto target_frame_time =
                std::chrono::milliseconds(static_cast<int>(frame_delay_ms));
            const auto used = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - loop_start);
            if (used < target_frame_time) {
                std::this_thread::sleep_for(target_frame_time - used);
            }
        }
    }

    if (detector_load_thread.joinable()) {
        detector_load_thread.join();
    }

    if (capture.isOpened()) {
        capture.release();
    }
    if (tex_preview) {
        glDeleteTextures(1, &tex_preview);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
