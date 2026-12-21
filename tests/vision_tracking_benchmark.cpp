#include "vision/VisionEngine.h"
#include "gesture/HandPosture.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Distribution {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
};

double quantile(std::vector<double> values, double q) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double rank = std::ceil(q * static_cast<double>(values.size()));
    const std::size_t index = static_cast<std::size_t>(
        std::clamp(rank - 1.0, 0.0, static_cast<double>(values.size() - 1)));
    return values[index];
}

Distribution summarize(std::vector<double> values) {
    Distribution result;
    if (values.empty()) {
        return result;
    }
    double sum = 0.0;
    for (double value : values) {
        sum += value;
    }
    result.mean = sum / static_cast<double>(values.size());
    result.p50 = quantile(values, 0.50);
    result.p95 = quantile(values, 0.95);
    return result;
}

struct Result {
    int interval = 1;
    int frames = 0;
    int handsExpected = 0;
    int fullPalmRuns = 0;
    int palmReuseFrames = 0;
    int fallbacks = 0;
    int openHands = 0;
    double effectivePalmHzAt30 = 0.0;
    Distribution totalMs;
    Distribution palmMs;
    Distribution handMs;
    double processFps = 0.0;
};

Result benchmarkInterval(int interval, const std::vector<cv::Mat>& frames,
                         const std::filesystem::path& palmPath,
                         const std::filesystem::path& handPath) {
    aether::VisionEngine engine(palmPath.string(), handPath.string(), 0.5F, 0.8F, interval);
    // Warm all OpenCV DNN kernels before collecting timing samples.
    for (int i = 0; i < 4; ++i) {
        engine.analyze(frames[0], false);
    }
    engine.resetTracking();

    Result result;
    result.interval = interval;
    result.frames = static_cast<int>(frames.size());
    std::vector<double> total;
    std::vector<double> palm;
    std::vector<double> hand;
    total.reserve(frames.size());
    palm.reserve(frames.size());
    hand.reserve(frames.size());
    const auto runStart = std::chrono::steady_clock::now();
    for (const cv::Mat& frame : frames) {
        const auto start = std::chrono::steady_clock::now();
        const aether::FrameAnalysis analysis = engine.analyze(frame, false);
        const double totalMs = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        total.push_back(totalMs);
        palm.push_back(analysis.palmMs);
        hand.push_back(analysis.handMs);
        result.handsExpected += 2;
        if (analysis.palmDetectionRan) {
            ++result.fullPalmRuns;
        } else {
            ++result.palmReuseFrames;
        }
        if (analysis.trackingFallback) {
            ++result.fallbacks;
        }
        if (analysis.hands.size() == 2) {
            for (const auto& tracked : analysis.hands) {
                if (aether::gesture::classifyHandPosture(
                        aether::gesture::extractHandFeatures(tracked, 0.0F),
                        aether::gesture::HandPosture::Unknown) ==
                    aether::gesture::HandPosture::Open) {
                    ++result.openHands;
                }
            }
        }
    }
    const double elapsedSec = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - runStart)
                                  .count();
    result.processFps = elapsedSec > 0.0 ? static_cast<double>(frames.size()) / elapsedSec : 0.0;
    result.totalMs = summarize(total);
    result.palmMs = summarize(palm);
    result.handMs = summarize(hand);
    result.effectivePalmHzAt30 = 30.0 / static_cast<double>(interval);
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int frameCount = 180;
        std::filesystem::path outputPath;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--frames" && i + 1 < argc) {
                frameCount = std::max(30, std::stoi(argv[++i]));
            } else if (argument == "--output" && i + 1 < argc) {
                outputPath = argv[++i];
            }
        }

        const std::filesystem::path root = std::filesystem::path(AETHER_DEFAULT_ASSETS_DIR);
        const std::filesystem::path palmPath = root / "models" / "palm_detection_mediapipe_2023feb.onnx";
        const std::filesystem::path handPath = root / "models" / "handpose_estimation_mediapipe_2023feb.onnx";
        const cv::Mat source = cv::imread(
            (root / "testdata" / "two_open_hands_pexels_2281768.jpg").string(),
            cv::IMREAD_COLOR);
        if (source.empty()) {
            throw std::runtime_error("could not load two-hand benchmark image");
        }

        // Small deterministic translation approximates ordinary 30 FPS camera
        // hand motion while keeping the same ground-truth open-hand poses.
        const std::array<cv::Point2d, 9> offsets{{
            {0, 0}, {1, 0}, {2, 1}, {3, 1}, {4, 2},
            {4, 2}, {3, 1}, {2, 1}, {1, 0},
        }};
        std::vector<cv::Mat> motionFrames;
        motionFrames.reserve(offsets.size());
        for (const cv::Point2d offset : offsets) {
            cv::Mat moved;
            const cv::Mat matrix = (cv::Mat_<double>(2, 3) <<
                                    1.0, 0.0, offset.x, 0.0, 1.0, offset.y);
            cv::warpAffine(source, moved, matrix, source.size(), cv::INTER_LINEAR,
                           cv::BORDER_CONSTANT, cv::Scalar::all(0));
            motionFrames.push_back(std::move(moved));
        }
        std::vector<cv::Mat> frames;
        frames.reserve(static_cast<std::size_t>(frameCount));
        for (int i = 0; i < frameCount; ++i) {
            frames.push_back(motionFrames[static_cast<std::size_t>(i % motionFrames.size())]);
        }

        std::ofstream csv;
        if (!outputPath.empty()) {
            if (!outputPath.parent_path().empty()) {
                std::filesystem::create_directories(outputPath.parent_path());
            }
            csv.open(outputPath);
            csv << "palm_interval,effective_hz_at_30fps,frames,expected_hands,open_hands,full_palm_runs,palm_reuse_frames,fallbacks,total_mean_ms,total_p50_ms,total_p95_ms,palm_mean_ms,hand_mean_ms,process_fps\n";
        }
        std::cout << "interval,hz@30,total_mean,total_p50,total_p95,palm_mean,hand_mean,fps,runs,reuse,fallbacks,open/expected\n";
        for (int interval : {1, 2, 3, 4}) {
            const Result result = benchmarkInterval(interval, frames, palmPath, handPath);
            if (result.fallbacks != 0 || result.openHands != result.handsExpected) {
                throw std::runtime_error("tracking benchmark lost a hand or changed Open classification");
            }
            std::cout << std::fixed << std::setprecision(2) << interval << ','
                      << result.effectivePalmHzAt30 << ',' << result.totalMs.mean << ','
                      << result.totalMs.p50 << ',' << result.totalMs.p95 << ','
                      << result.palmMs.mean << ',' << result.handMs.mean << ','
                      << result.processFps << ',' << result.fullPalmRuns << ','
                      << result.palmReuseFrames << ',' << result.fallbacks << ','
                      << result.openHands << '/' << result.handsExpected << '\n';
            if (csv.is_open()) {
                csv << interval << ',' << result.effectivePalmHzAt30 << ',' << result.frames << ','
                    << result.handsExpected << ',' << result.openHands << ','
                    << result.fullPalmRuns << ',' << result.palmReuseFrames << ','
                    << result.fallbacks << ',' << result.totalMs.mean << ','
                    << result.totalMs.p50 << ',' << result.totalMs.p95 << ','
                    << result.palmMs.mean << ',' << result.handMs.mean << ','
                    << result.processFps << '\n';
            }
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Vision tracking benchmark failed: " << exception.what() << '\n';
        return 1;
    }
}
