#include "gesture/GestureEngine.h"
#include "vision/CameraCapture.h"
#include "vision/LatestFrameGrabber.h"
#include "vision/OverlayRenderer.h"
#include "vision/VisionEngine.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    int cameraIndex = 0;
    int width = 1280;
    int height = 720;
    double fps = 30.0;
    double captureSeconds = 3.0;
    double inferenceSeconds = 6.0;
    aether::BackendPreference backend = aether::BackendPreference::Auto;
    std::string outputDir = "outputs/probe";
    std::string modelsDir;
    std::string imagePath;
    float palmThreshold = 0.5F;
    float handThreshold = 0.8F;
    bool inferenceEnabled = true;
    bool mirror = true;
};

struct Distribution {
    double p50 = 0.0;
    double p95 = 0.0;
    double mean = 0.0;
};

Distribution summarize(std::vector<double> values) {
    Distribution result;
    if (values.empty()) {
        return result;
    }
    std::sort(values.begin(), values.end());
    const auto percentile = [&](double fraction) {
        const std::size_t index = static_cast<std::size_t>(
            std::clamp(std::round(fraction * static_cast<double>(values.size() - 1)),
                       0.0, static_cast<double>(values.size() - 1)));
        return values[index];
    };
    result.p50 = percentile(0.50);
    result.p95 = percentile(0.95);
    double sum = 0.0;
    for (double value : values) {
        sum += value;
    }
    result.mean = sum / static_cast<double>(values.size());
    return result;
}

std::string jsonEscape(const std::string& input) {
    std::ostringstream output;
    for (char c : input) {
        switch (c) {
            case '\\': output << "\\\\"; break;
            case '"': output << "\\\""; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default: output << c; break;
        }
    }
    return output.str();
}

std::string pathText(const std::filesystem::path& path) {
    return path.lexically_normal().generic_string();
}

bool parseDouble(const std::string& text, double& target) {
    try {
        std::size_t consumed = 0;
        const double value = std::stod(text, &consumed);
        if (consumed != text.size() || !std::isfinite(value)) {
            return false;
        }
        target = value;
        return true;
    } catch (...) {
        return false;
    }
}

bool parseInt(const std::string& text, int& target) {
    try {
        std::size_t consumed = 0;
        const int value = std::stoi(text, &consumed);
        if (consumed != text.size()) {
            return false;
        }
        target = value;
        return true;
    } catch (...) {
        return false;
    }
}

Options parseOptions(int argc, char** argv, std::string& error) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto needValue = [&](std::string& value) -> bool {
            if (i + 1 >= argc) {
                error = "Missing value after " + arg;
                return false;
            }
            value = argv[++i];
            return true;
        };

        if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage: aether_probe [options]\n"
                << "  --camera N              Camera index (default 0)\n"
                << "  --width N --height N    Requested resolution (default 1280x720)\n"
                << "  --fps N                 Requested camera FPS (default 30)\n"
                << "  --capture-seconds N     Capture-only benchmark duration (default 3)\n"
                << "  --inference-seconds N   Capture+model benchmark duration (default 6)\n"
                << "  --backend auto|msmf|dshow|any\n"
                << "  --models DIR            Directory containing the two ONNX models\n"
                << "  --output-dir DIR        Artifact directory (default outputs/probe)\n"
                << "  --image FILE            Run both models on one image instead of camera\n"
                << "  --palm-threshold N      Palm score threshold (default 0.5)\n"
                << "  --hand-threshold N      Hand confidence threshold (default 0.8)\n"
                << "  --no-inference          Only measure camera capture FPS\n"
                << "  --no-mirror             Do not mirror camera frames\n";
            std::exit(0);
        } else if (arg == "--camera") {
            std::string value;
            if (!needValue(value) || !parseInt(value, options.cameraIndex)) {
                error = error.empty() ? "Invalid camera index" : error;
                return options;
            }
        } else if (arg == "--width") {
            std::string value;
            if (!needValue(value) || !parseInt(value, options.width)) {
                error = error.empty() ? "Invalid width" : error;
                return options;
            }
        } else if (arg == "--height") {
            std::string value;
            if (!needValue(value) || !parseInt(value, options.height)) {
                error = error.empty() ? "Invalid height" : error;
                return options;
            }
        } else if (arg == "--fps") {
            std::string value;
            if (!needValue(value) || !parseDouble(value, options.fps)) {
                error = error.empty() ? "Invalid fps" : error;
                return options;
            }
        } else if (arg == "--capture-seconds") {
            std::string value;
            if (!needValue(value) || !parseDouble(value, options.captureSeconds)) {
                error = error.empty() ? "Invalid capture duration" : error;
                return options;
            }
        } else if (arg == "--inference-seconds") {
            std::string value;
            if (!needValue(value) || !parseDouble(value, options.inferenceSeconds)) {
                error = error.empty() ? "Invalid inference duration" : error;
                return options;
            }
        } else if (arg == "--backend") {
            std::string value;
            if (!needValue(value)) {
                return options;
            }
            options.backend = aether::parseBackendPreference(value);
        } else if (arg == "--models") {
            if (!needValue(options.modelsDir)) {
                return options;
            }
        } else if (arg == "--output-dir") {
            if (!needValue(options.outputDir)) {
                return options;
            }
        } else if (arg == "--image") {
            if (!needValue(options.imagePath)) {
                return options;
            }
        } else if (arg == "--palm-threshold") {
            std::string value;
            double parsed = 0.0;
            if (!needValue(value) || !parseDouble(value, parsed)) {
                error = error.empty() ? "Invalid palm threshold" : error;
                return options;
            }
            options.palmThreshold = static_cast<float>(parsed);
        } else if (arg == "--hand-threshold") {
            std::string value;
            double parsed = 0.0;
            if (!needValue(value) || !parseDouble(value, parsed)) {
                error = error.empty() ? "Invalid hand threshold" : error;
                return options;
            }
            options.handThreshold = static_cast<float>(parsed);
        } else if (arg == "--no-inference") {
            options.inferenceEnabled = false;
        } else if (arg == "--no-mirror") {
            options.mirror = false;
        } else {
            error = "Unknown argument: " + arg;
            return options;
        }
    }
    return options;
}

std::filesystem::path findModelsDirectory(const Options& options, const char* argv0) {
    std::vector<std::filesystem::path> candidates;
    if (!options.modelsDir.empty()) {
        candidates.emplace_back(options.modelsDir);
    }
    if (const char* env = std::getenv("AETHER_MODELS_DIR"); env != nullptr && *env != '\0') {
        candidates.emplace_back(env);
    }
    std::error_code error;
    const std::filesystem::path executable = std::filesystem::absolute(argv0, error);
    if (!error) {
        candidates.push_back(executable.parent_path() / "assets" / "models");
        candidates.push_back(executable.parent_path().parent_path() / "assets" / "models");
    }
    candidates.push_back(std::filesystem::current_path() / "assets" / "models");
#ifdef AETHER_DEFAULT_ASSETS_DIR
    candidates.emplace_back(std::filesystem::path(AETHER_DEFAULT_ASSETS_DIR) / "models");
#endif

    const std::string palm = "palm_detection_mediapipe_2023feb.onnx";
    const std::string hand = "handpose_estimation_mediapipe_2023feb.onnx";
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate / palm) &&
            std::filesystem::exists(candidate / hand)) {
            return candidate;
        }
    }
    return {};
}

bool handOutputFinite(const aether::HandLandmarks& hand) {
    for (const cv::Point3f& point : hand.screen) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
            return false;
        }
    }
    for (const cv::Point3f& point : hand.world) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
            return false;
        }
    }
    return std::isfinite(hand.confidence) && hand.confidence >= 0.0F && hand.confidence <= 1.0F &&
           std::isfinite(hand.handedness) && hand.handedness >= 0.0F && hand.handedness <= 1.0F;
}

struct RunSummary {
    bool cameraOk = false;
    bool modelsLoaded = false;
    aether::CameraSessionInfo camera;
    double captureDuration = 0.0;
    int captureFrames = 0;
    double captureFps = 0.0;
    Distribution captureReadMs;
    double inferenceDuration = 0.0;
    double inferenceCaptureFps = 0.0;
    int inferenceFrames = 0;
    double pipelineFps = 0.0;
    Distribution pipelineMs;
    Distribution palmMs;
    Distribution handMs;
    int framesWithPalms = 0;
    int framesWithHands = 0;
    int palmDetections = 0;
    int palmDetectionRuns = 0;
    int palmReuseFrames = 0;
    int trackingFallbacks = 0;
    int attemptedHands = 0;
    int validHandResults = 0;
    int maxHands = 0;
    int leftLabels = 0;
    int rightLabels = 0;
    bool gestureUnlocked = false;
    std::string gestureFinalMode = "waiting_for_unlock";
    std::map<std::string, int> gestureEventCounts;
    std::filesystem::path annotatedImage;
};

void writeSingleImageReport(const Options& options, const std::filesystem::path& modelDir,
                            const std::filesystem::path& outputDir,
                            int width, int height, const aether::FrameAnalysis& analysis,
                            const std::filesystem::path& annotatedPath) {
    const std::filesystem::path reportPath = outputDir / "probe_report.json";
    std::ofstream report(reportPath, std::ios::binary | std::ios::trunc);
    report << std::fixed << std::setprecision(4);
    report << "{\n"
           << "  \"status\": \"ok\",\n"
           << "  \"mode\": \"image\",\n"
           << "  \"image\": {\"path\": \"" << jsonEscape(options.imagePath)
           << "\", \"width\": " << width << ", \"height\": " << height << "},\n"
           << "  \"models\": {\"directory\": \"" << jsonEscape(pathText(modelDir))
           << "\", \"palm\": \"palm_detection_mediapipe_2023feb.onnx\", "
           << "\"handpose\": \"handpose_estimation_mediapipe_2023feb.onnx\"},\n"
           << "  \"inference\": {\"palms\": " << analysis.palms.size()
           << ", \"hands\": " << analysis.hands.size()
           << ", \"attempted_hands\": " << analysis.attemptedHands
           << ", \"palm_ms\": " << analysis.palmMs
           << ", \"hand_ms\": " << analysis.handMs << "},\n"
           << "  \"annotated_image\": \"" << jsonEscape(pathText(annotatedPath)) << "\"\n"
           << "}\n";
}

void writeCameraReport(const Options& options, const std::filesystem::path& modelDir,
                       const std::filesystem::path& outputDir,
                       const RunSummary& summary) {
    const std::filesystem::path reportPath = outputDir / "probe_report.json";
    std::ofstream report(reportPath, std::ios::binary | std::ios::trunc);
    report << std::fixed << std::setprecision(4);
    report << "{\n"
           << "  \"status\": \"ok\",\n"
           << "  \"mode\": \"camera\",\n"
           << "  \"camera\": {\n"
           << "    \"index\": " << options.cameraIndex << ",\n"
           << "    \"backend_preference\": \"" << aether::backendPreferenceName(options.backend) << "\",\n"
           << "    \"backend_actual\": \"" << jsonEscape(summary.camera.backendName) << "\",\n"
           << "    \"requested\": {\"width\": " << summary.camera.requestedWidth
           << ", \"height\": " << summary.camera.requestedHeight
           << ", \"fps\": " << summary.camera.requestedFps << "},\n"
           << "    \"actual\": {\"width\": " << summary.camera.actualWidth
           << ", \"height\": " << summary.camera.actualHeight
           << ", \"reported_fps\": " << summary.camera.actualFps
           << ", \"fourcc\": \"" << jsonEscape(summary.camera.fourcc) << "\"},\n"
           << "    \"capture_only\": {\"frames\": " << summary.captureFrames
           << ", \"duration_s\": " << summary.captureDuration
           << ", \"fps\": " << summary.captureFps
           << ", \"read_ms_mean\": " << summary.captureReadMs.mean
           << ", \"read_ms_p50\": " << summary.captureReadMs.p50
           << ", \"read_ms_p95\": " << summary.captureReadMs.p95 << "}\n"
           << "  },\n"
           << "  \"models\": {\n"
           << "    \"directory\": \"" << jsonEscape(pathText(modelDir)) << "\",\n"
           << "    \"palm_model\": \"palm_detection_mediapipe_2023feb.onnx\",\n"
           << "    \"handpose_model\": \"handpose_estimation_mediapipe_2023feb.onnx\",\n"
           << "    \"palm_score_threshold\": " << options.palmThreshold << ",\n"
           << "    \"hand_confidence_threshold\": " << options.handThreshold << "\n"
           << "  },\n"
           << "  \"inference\": {\n"
           << "    \"enabled\": " << (options.inferenceEnabled ? "true" : "false") << ",\n"
           << "    \"capture_grab_fps\": " << summary.inferenceCaptureFps << ",\n"
           << "    \"frames\": " << summary.inferenceFrames << ",\n"
           << "    \"duration_s\": " << summary.inferenceDuration << ",\n"
           << "    \"pipeline_fps\": " << summary.pipelineFps << ",\n"
           << "    \"pipeline_ms_p50\": " << summary.pipelineMs.p50 << ",\n"
           << "    \"pipeline_ms_p95\": " << summary.pipelineMs.p95 << ",\n"
           << "    \"palm_ms_mean\": " << summary.palmMs.mean << ",\n"
           << "    \"palm_ms_p50\": " << summary.palmMs.p50 << ",\n"
           << "    \"palm_ms_p95\": " << summary.palmMs.p95 << ",\n"
           << "    \"hand_ms_mean\": " << summary.handMs.mean << ",\n"
           << "    \"hand_ms_p50\": " << summary.handMs.p50 << ",\n"
           << "    \"hand_ms_p95\": " << summary.handMs.p95 << ",\n"
           << "    \"frames_with_palms\": " << summary.framesWithPalms << ",\n"
           << "    \"frames_with_hands\": " << summary.framesWithHands << ",\n"
           << "    \"palm_detections\": " << summary.palmDetections << ",\n"
            << "    \"palm_detection_runs\": " << summary.palmDetectionRuns << ",\n"
            << "    \"palm_reuse_frames\": " << summary.palmReuseFrames << ",\n"
            << "    \"tracking_fallbacks\": " << summary.trackingFallbacks << ",\n"
           << "    \"attempted_hand_estimates\": " << summary.attemptedHands << ",\n"
           << "    \"valid_hand_results\": " << summary.validHandResults << ",\n"
           << "    \"max_hands_in_frame\": " << summary.maxHands << ",\n"
           << "    \"raw_left_labels\": " << summary.leftLabels << ",\n"
           << "    \"raw_right_labels\": " << summary.rightLabels << "\n"
           << "  },\n"
           << "  \"gesture\": {\"unlocked\": "
           << (summary.gestureUnlocked ? "true" : "false")
           << ", \"final_mode\": \"" << jsonEscape(summary.gestureFinalMode)
           << "\", \"events\": {";
    bool firstEvent = true;
    for (const auto& [name, count] : summary.gestureEventCounts) {
        if (!firstEvent) {
            report << ", ";
        }
        firstEvent = false;
        report << "\"" << jsonEscape(name) << "\": " << count;
    }
    report << "}},\n"
           << "  \"artifacts\": {\"annotated_image\": \"" << jsonEscape(pathText(summary.annotatedImage)) << "\"},\n"
           << "  \"verdict\": {\n"
           << "    \"camera_opened\": " << (summary.cameraOk ? "true" : "false") << ",\n"
           << "    \"models_loaded\": " << (summary.modelsLoaded ? "true" : "false") << ",\n"
           << "    \"capture_fps_ge_25\": " << (summary.captureFps >= 25.0 ? "true" : "false") << ",\n"
           << "    \"hand_outputs_observed\": " << (summary.validHandResults > 0 ? "true" : "false") << "\n"
           << "  }\n"
           << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string parseError;
    Options options = parseOptions(argc, argv, parseError);
    if (!parseError.empty()) {
        std::cerr << "Argument error: " << parseError << '\n';
        return 1;
    }

    try {
        const std::filesystem::path modelDir = findModelsDirectory(options, argc > 0 ? argv[0] : "aether_probe");
        if (modelDir.empty()) {
            std::cerr << "Could not find both ONNX models. Pass --models DIR.\n";
            return 1;
        }

        const std::filesystem::path palmPath = modelDir / "palm_detection_mediapipe_2023feb.onnx";
        const std::filesystem::path handPath = modelDir / "handpose_estimation_mediapipe_2023feb.onnx";
        const std::filesystem::path outputDir = std::filesystem::absolute(options.outputDir);
        std::filesystem::create_directories(outputDir);

        aether::VisionEngine engine(pathText(palmPath), pathText(handPath),
                                     options.palmThreshold, options.handThreshold);
        std::cout << "Models loaded:\n  " << pathText(palmPath) << "\n  " << pathText(handPath) << '\n';

        if (!options.imagePath.empty()) {
            cv::Mat image = cv::imread(options.imagePath, cv::IMREAD_COLOR);
            if (image.empty()) {
                std::cerr << "Could not read image: " << options.imagePath << '\n';
                return 1;
            }
            if (options.mirror) {
                cv::flip(image, image, 1);
            }
            const aether::FrameAnalysis analysis = engine.analyze(image, options.mirror);
            aether::gesture::GestureEngine gestureEngine;
            const aether::gesture::GestureSnapshot gestureSnapshot =
                gestureEngine.update(0.0, analysis.hands);
            aether::FrameMetrics metrics;
            metrics.inferenceEnabled = true;
            metrics.mirrored = options.mirror;
            metrics.palmMs = analysis.palmMs;
            metrics.handMs = analysis.handMs;
            metrics.palmDetectionRan = analysis.palmDetectionRan;
            metrics.palmsReused = analysis.palmsReused;
            metrics.trackingFallback = analysis.trackingFallback;
            aether::drawOverlay(image, analysis, metrics, &gestureSnapshot);
            const std::filesystem::path annotated = outputDir / "latest_annotated.jpg";
            cv::imwrite(annotated.string(), image);
            writeSingleImageReport(options, modelDir, outputDir, image.cols, image.rows,
                                   analysis, annotated);
            std::cout << "Image inference: palms=" << analysis.palms.size()
                      << " hands=" << analysis.hands.size()
                      << " palm_ms=" << analysis.palmMs
                      << " hand_ms=" << analysis.handMs << '\n'
                      << "Annotated image: " << pathText(annotated) << '\n';
            return 0;
        }

        RunSummary summary;
        summary.modelsLoaded = true;

        cv::VideoCapture capture;
        if (!aether::openCameraWithFallback(options.cameraIndex, options.width, options.height,
                                            options.fps, options.backend, capture, summary.camera)) {
            std::cerr << "Could not open camera " << options.cameraIndex << ".\n"
                      << summary.camera.error << '\n';
            return 2;
        }
        summary.cameraOk = true;
        std::cout << "Camera opened: backend=" << summary.camera.backendName
                  << " actual=" << summary.camera.actualWidth << 'x' << summary.camera.actualHeight
                  << " reported_fps=" << summary.camera.actualFps
                  << " fourcc=" << summary.camera.fourcc << '\n';

        if (!options.inferenceEnabled) {
            options.captureSeconds = std::max(options.captureSeconds, options.inferenceSeconds);
            options.inferenceSeconds = 0.0;
        }

        cv::Mat frame;
        cv::Mat lastAnnotated;
        const auto captureStart = Clock::now();
        std::vector<double> readTimes;
        double previousRead = 0.0;
        while (true) {
            const double elapsed = std::chrono::duration<double>(Clock::now() - captureStart).count();
            if (elapsed >= options.captureSeconds) {
                break;
            }
            const auto readStart = Clock::now();
            if (!capture.read(frame) || frame.empty()) {
                break;
            }
            const double readDone = std::chrono::duration<double>(Clock::now() - captureStart).count();
            if (previousRead > 0.0) {
                readTimes.push_back((readDone - previousRead) * 1000.0);
            }
            previousRead = readDone;
            ++summary.captureFrames;
        }
        summary.captureDuration = std::chrono::duration<double>(Clock::now() - captureStart).count();
        summary.captureFps = summary.captureDuration > 0.0
                                 ? summary.captureFrames / summary.captureDuration
                                 : 0.0;
        summary.captureReadMs = summarize(readTimes);

        std::cout << "Capture-only: " << summary.captureFrames << " frames / "
                  << std::fixed << std::setprecision(3) << summary.captureDuration
                  << " s = " << summary.captureFps << " fps\n";

        if (options.inferenceEnabled) {
            std::vector<double> pipelineTimes;
            std::vector<double> palmTimes;
            std::vector<double> handTimes;
            double previousFrame = 0.0;
            int bestHandCount = -1;
            cv::Mat bestAnnotated;
            aether::gesture::GestureEngine gestureEngine;
            aether::LatestFrameGrabber grabber(capture);
            grabber.start();
            const auto inferenceStart = Clock::now();
            while (true) {
                const double elapsed = std::chrono::duration<double>(Clock::now() - inferenceStart).count();
                if (elapsed >= options.inferenceSeconds) {
                    break;
                }
                if (!grabber.waitCopy(frame, 500)) {
                    if (std::chrono::duration<double>(Clock::now() - inferenceStart).count() >=
                        options.inferenceSeconds) {
                        break;
                    }
                    continue;
                }
                if (options.mirror) {
                    cv::flip(frame, frame, 1);
                }

                const aether::FrameAnalysis analysis = engine.analyze(frame, options.mirror);
                const aether::gesture::GestureSnapshot gestureSnapshot =
                    gestureEngine.update(elapsed, analysis.hands);
                summary.gestureUnlocked = gestureSnapshot.unlocked;
                summary.gestureFinalMode =
                    aether::gesture::toString(gestureSnapshot.mode);
                for (const aether::gesture::GestureEvent& event : gestureSnapshot.events) {
                    ++summary.gestureEventCounts[aether::gesture::toString(event.type)];
                }
                ++summary.inferenceFrames;
                summary.palmDetections += static_cast<int>(analysis.palms.size());
                if (analysis.palmDetectionRan) {
                    ++summary.palmDetectionRuns;
                } else {
                    ++summary.palmReuseFrames;
                }
                if (analysis.trackingFallback) {
                    ++summary.trackingFallbacks;
                }
                summary.attemptedHands += analysis.attemptedHands;
                summary.validHandResults += static_cast<int>(analysis.hands.size());
                summary.maxHands = std::max(summary.maxHands, static_cast<int>(analysis.hands.size()));
                if (!analysis.palms.empty()) {
                    ++summary.framesWithPalms;
                }
                if (!analysis.hands.empty()) {
                    ++summary.framesWithHands;
                }
                for (const aether::HandLandmarks& hand : analysis.hands) {
                    if (handOutputFinite(hand)) {
                        if (hand.handedness >= 0.5F) {
                            ++summary.rightLabels;
                        } else {
                            ++summary.leftLabels;
                        }
                    }
                }

                palmTimes.push_back(analysis.palmMs);
                handTimes.push_back(analysis.handMs);
                const double frameDone = std::chrono::duration<double>(Clock::now() - inferenceStart).count();
                if (previousFrame > 0.0) {
                    pipelineTimes.push_back((frameDone - previousFrame) * 1000.0);
                }
                previousFrame = frameDone;

                aether::FrameMetrics metrics;
                metrics.inferenceEnabled = true;
                metrics.mirrored = options.mirror;
                metrics.palmMs = analysis.palmMs;
                metrics.handMs = analysis.handMs;
                metrics.palmDetectionRan = analysis.palmDetectionRan;
                metrics.palmsReused = analysis.palmsReused;
                metrics.trackingFallback = analysis.trackingFallback;
                metrics.pipelineFps = summary.inferenceFrames > 1 && frameDone > 0.0
                                          ? static_cast<double>(summary.inferenceFrames - 1) / frameDone
                                          : 0.0;
                metrics.captureFps = grabber.measuredFps() > 0.0
                                         ? grabber.measuredFps()
                                         : summary.camera.actualFps;
                aether::drawOverlay(frame, analysis, metrics, &gestureSnapshot);
                lastAnnotated = frame.clone();
                if (static_cast<int>(analysis.hands.size()) >= bestHandCount) {
                    bestHandCount = static_cast<int>(analysis.hands.size());
                    bestAnnotated = frame.clone();
                }
            }
            summary.inferenceCaptureFps = grabber.measuredFps();
            grabber.stop();
            summary.inferenceDuration =
                std::chrono::duration<double>(Clock::now() - inferenceStart).count();
            summary.pipelineFps = summary.inferenceFrames > 0 && summary.inferenceDuration > 0.0
                                      ? static_cast<double>(summary.inferenceFrames) /
                                            summary.inferenceDuration
                                      : 0.0;
            summary.pipelineMs = summarize(pipelineTimes);
            summary.palmMs = summarize(palmTimes);
            summary.handMs = summarize(handTimes);

            if (!bestAnnotated.empty() || !lastAnnotated.empty()) {
                summary.annotatedImage = outputDir / "latest_annotated.jpg";
                cv::imwrite(summary.annotatedImage.string(),
                            bestAnnotated.empty() ? lastAnnotated : bestAnnotated);
            }
            writeCameraReport(options, modelDir, outputDir, summary);

            std::cout << "Pipeline: " << summary.inferenceFrames << " frames / "
                      << summary.inferenceDuration << " s = " << summary.pipelineFps << " fps\n"
                      << "Capture while inferring: " << summary.inferenceCaptureFps << " fps\n"
                      << "Frame interval: p50=" << summary.pipelineMs.p50
                      << " ms p95=" << summary.pipelineMs.p95 << " ms\n"
                      << "Palm: mean=" << summary.palmMs.mean << " ms p95=" << summary.palmMs.p95 << " ms\n"
                      << "Hand: mean=" << summary.handMs.mean << " ms p95=" << summary.handMs.p95 << " ms\n"
                      << "Palm detector: runs=" << summary.palmDetectionRuns
                      << " reuse_frames=" << summary.palmReuseFrames
                      << " fallbacks=" << summary.trackingFallbacks << '\n'
                      << "Hands observed: frames=" << summary.framesWithHands
                      << " valid_results=" << summary.validHandResults
                      << " left=" << summary.leftLabels << " right=" << summary.rightLabels << '\n';
            std::cout << "Gesture: unlocked=" << (summary.gestureUnlocked ? "true" : "false")
                      << " mode=" << summary.gestureFinalMode;
            for (const auto& [name, count] : summary.gestureEventCounts) {
                std::cout << ' ' << name << '=' << count;
            }
            std::cout << '\n';
            if (!summary.annotatedImage.empty()) {
                std::cout << "Annotated image: " << pathText(summary.annotatedImage) << '\n';
            }
            std::cout << "Report: " << pathText(outputDir / "probe_report.json") << '\n';
        } else {
            writeCameraReport(options, modelDir, outputDir, summary);
            std::cout << "Report: " << pathText(outputDir / "probe_report.json") << '\n';
        }

        capture.release();
        return 0;
    } catch (const cv::Exception& exception) {
        std::cerr << "OpenCV error: " << exception.what() << '\n';
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
}
