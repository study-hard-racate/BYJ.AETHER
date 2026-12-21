#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <string>
#include <vector>

namespace aether {

constexpr int kPalmLandmarkCount = 7;
constexpr int kHandLandmarkCount = 21;

struct PalmDetection {
    cv::Rect2f box;
    std::array<cv::Point2f, kPalmLandmarkCount> landmarks{};
    float score = 0.0F;
};

struct HandLandmarks {
    cv::Rect2f box;
    std::array<cv::Point3f, kHandLandmarkCount> screen{};
    std::array<cv::Point3f, kHandLandmarkCount> world{};
    float handedness = 0.0F;
    float confidence = 0.0F;
    int palmIndex = -1;

    const char* handednessLabel() const {
        return handedness >= 0.5F ? "R" : "L";
    }
};

struct FrameAnalysis {
    std::vector<PalmDetection> palms;
    std::vector<HandLandmarks> hands;
    double palmMs = 0.0;
    double handMs = 0.0;
    int attemptedHands = 0;
    bool modelsRan = false;
    bool palmDetectionRan = false;
    int palmsReused = 0;
    bool trackingFallback = false;
};

struct FrameMetrics {
    double captureFps = 0.0;
    double pipelineFps = 0.0;
    double palmMs = 0.0;
    double handMs = 0.0;
    bool inferenceEnabled = true;
    bool mirrored = true;
    bool palmDetectionRan = true;
    int palmsReused = 0;
    bool trackingFallback = false;
};

}  // namespace aether
