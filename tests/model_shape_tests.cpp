#include "vision/VisionEngine.h"
#include "gesture/HandPosture.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::filesystem::path findModelsDirectory(const char* argv0) {
    std::vector<std::filesystem::path> candidates;
    if (const char* env = std::getenv("AETHER_MODELS_DIR"); env != nullptr && *env != '\0') {
        candidates.emplace_back(env);
    }
    std::error_code error;
    const auto executable = std::filesystem::absolute(argv0, error);
    if (!error) {
        candidates.push_back(executable.parent_path() / "assets" / "models");
        candidates.push_back(executable.parent_path().parent_path() / "assets" / "models");
    }
    candidates.push_back(std::filesystem::current_path() / "assets" / "models");
#ifdef AETHER_DEFAULT_ASSETS_DIR
    candidates.emplace_back(std::filesystem::path(AETHER_DEFAULT_ASSETS_DIR) / "models");
#endif

    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate / "palm_detection_mediapipe_2023feb.onnx") &&
            std::filesystem::exists(candidate / "handpose_estimation_mediapipe_2023feb.onnx")) {
            return candidate;
        }
    }
    return {};
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool finiteHand(const aether::HandLandmarks& hand) {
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
    return std::isfinite(hand.confidence) && std::isfinite(hand.handedness);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto modelDir = findModelsDirectory(argc > 0 ? argv[0] : "aether_model_tests");
        require(!modelDir.empty(), "Could not locate ONNX models");
        const std::string palm = (modelDir / "palm_detection_mediapipe_2023feb.onnx").string();
        const std::string hand = (modelDir / "handpose_estimation_mediapipe_2023feb.onnx").string();

        aether::PalmDetector detector(palm, 0.9F);
        require(detector.anchorCount() == 2016, "Palm anchor count must be 2016");

        // Static smoke images are independent inputs; exercise the model
        // contract on every call. Temporal palm reuse is covered separately.
        aether::VisionEngine engine(palm, hand, 0.5F, 0.8F, 1);

        cv::Mat black(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
        const auto blackStart = std::chrono::steady_clock::now();
        const aether::FrameAnalysis blackResult = engine.analyze(black);
        const double elapsedMs = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - blackStart)
                                     .count();

        require(blackResult.modelsRan, "Vision engine did not report completed model run");
        require(std::isfinite(blackResult.palmMs) && blackResult.palmMs >= 0.0,
                "Invalid palm timing");
        require(std::isfinite(blackResult.handMs) && blackResult.handMs >= 0.0,
                "Invalid hand timing");
        require(blackResult.hands.empty(), "Black frame should not produce hand results");
        require(std::isfinite(elapsedMs) && elapsedMs < 5000.0,
                "Blank model warm-up took unexpectedly long");

        const std::filesystem::path testData = modelDir.parent_path() / "testdata";
        const cv::Mat twoHands = cv::imread(
            (testData / "two_open_hands_pexels_2281768.jpg").string(), cv::IMREAD_COLOR);
        require(!twoHands.empty(), "Could not read two-hand positive test image");
        const aether::FrameAnalysis twoHandResult = engine.analyze(twoHands, false);
        require(twoHandResult.palms.size() == 2,
                "Two-hand image should produce two palm detections");
        require(twoHandResult.hands.size() == 2,
                "Two-hand image should produce two 21-landmark results");
        for (const aether::HandLandmarks& handResult : twoHandResult.hands) {
            require(finiteHand(handResult), "Two-hand positive result contains non-finite values");
            require(handResult.confidence >= 0.8F, "Positive hand confidence below threshold");
            const aether::gesture::HandFeatures features =
                aether::gesture::extractHandFeatures(handResult, 0.0F);
            const aether::gesture::HandPosture posture =
                aether::gesture::classifyHandPosture(features,
                                                     aether::gesture::HandPosture::Unknown);
            std::cout << "Open-palm image features: posture="
                      << aether::gesture::toString(posture)
                      << " extended=" << features.extendedFingerCount
                      << " curled=" << features.curledFingerCount
                      << " meanTip=" << features.meanTipToPalmRatio
                      << " thumbTip=" << features.thumbTipToPalmRatio
                      << " pinch=" << features.pinchDistanceRatio << '\n';
            require(posture == aether::gesture::HandPosture::Open,
                    "Real open-palm image was not classified as Open");
        }

        const cv::Mat fistImage = cv::imread(
            (testData / "fist_pexels_9017431.jpg").string(), cv::IMREAD_COLOR);
        require(!fistImage.empty(), "Could not read fist positive test image");
        const aether::FrameAnalysis fistResult = engine.analyze(fistImage, false);
        require(fistResult.hands.size() == 1, "Fist image should produce one hand result");
        const aether::gesture::HandFeatures fistFeatures =
            aether::gesture::extractHandFeatures(fistResult.hands[0], 0.0F);
        const aether::gesture::HandPosture fistPosture =
            aether::gesture::classifyHandPosture(fistFeatures,
                                                 aether::gesture::HandPosture::Unknown);
        std::cout << "Fist image features: posture="
                  << aether::gesture::toString(fistPosture)
                  << " extended=" << fistFeatures.extendedFingerCount
                  << " curled=" << fistFeatures.curledFingerCount
                  << " meanTip=" << fistFeatures.meanTipToPalmRatio
                  << " thumbTip=" << fistFeatures.thumbTipToPalmRatio
                  << " pinch=" << fistFeatures.pinchDistanceRatio << '\n';
        require(fistPosture == aether::gesture::HandPosture::Fist,
                "Real fist image was not classified as Fist");

        cv::Mat victory = cv::imread((testData / "victory.jpg").string(), cv::IMREAD_COLOR);
        require(!victory.empty(), "Could not read single-hand positive test image");
        const aether::FrameAnalysis directResult = engine.analyze(victory, false);
        require(directResult.hands.size() == 1 && directResult.hands[0].handedness >= 0.5F,
                "Direct single-hand image should yield a right-hand result");
        const aether::gesture::HandFeatures victoryFeatures =
            aether::gesture::extractHandFeatures(directResult.hands[0], 0.0F);
        const aether::gesture::HandPosture victoryPosture =
            aether::gesture::classifyHandPosture(victoryFeatures,
                                                 aether::gesture::HandPosture::Unknown);
        std::cout << "Victory-sign features: posture="
                  << aether::gesture::toString(victoryPosture)
                  << " extended=" << victoryFeatures.extendedFingerCount
                  << " curled=" << victoryFeatures.curledFingerCount
                  << " meanTip=" << victoryFeatures.meanTipToPalmRatio << '\n';
        require(victoryPosture == aether::gesture::HandPosture::Unknown,
                "Non-neutral two-finger gesture must not unlock the system as Neutral");
        cv::flip(victory, victory, 1);
        const aether::FrameAnalysis mirroredResult = engine.analyze(victory, true);
        require(mirroredResult.hands.size() == 1 && mirroredResult.hands[0].handedness >= 0.5F,
                "Mirrored single-hand image should swap handedness back to right");

        std::cout << "Model shape smoke test passed: anchors=2016, blank analysis="
                  << elapsedMs << " ms (palm=" << blackResult.palmMs
                  << " ms, hand=" << blackResult.handMs
                  << " ms), two-hand positive=2, mirrored handedness=right\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Model shape test failed: " << exception.what() << '\n';
        return 1;
    }
}
