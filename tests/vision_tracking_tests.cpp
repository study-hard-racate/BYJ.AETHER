#include "vision/VisionEngine.h"
#include "gesture/HandPosture.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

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

cv::Point2f wristAverage(const aether::FrameAnalysis& analysis) {
    require(!analysis.hands.empty(), "cannot average an empty hand result");
    cv::Point2f sum{};
    for (const auto& hand : analysis.hands) {
        sum += cv::Point2f(hand.screen[0].x, hand.screen[0].y);
    }
    return sum * (1.0F / static_cast<float>(analysis.hands.size()));
}

void requireOpenHands(const aether::FrameAnalysis& analysis, const char* context) {
    require(analysis.hands.size() == 2, std::string(context) + ": did not keep two hands");
    for (const auto& hand : analysis.hands) {
        const auto posture = aether::gesture::classifyHandPosture(
            aether::gesture::extractHandFeatures(hand, 0.0F),
            aether::gesture::HandPosture::Unknown);
        require(posture == aether::gesture::HandPosture::Open,
                std::string(context) + ": tracked hand lost Open classification");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto modelDir = findModelsDirectory(argc > 0 ? argv[0] : "aether_vision_tracking_tests");
        require(!modelDir.empty(), "Could not locate ONNX models");
        const std::filesystem::path palm = modelDir / "palm_detection_mediapipe_2023feb.onnx";
        const std::filesystem::path hand = modelDir / "handpose_estimation_mediapipe_2023feb.onnx";
        const std::filesystem::path imagePath =
            modelDir.parent_path() / "testdata" / "two_open_hands_pexels_2281768.jpg";
        const cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
        require(!image.empty(), "Could not load two-hand tracking image");

        aether::VisionEngine engine(palm.string(), hand.string(), 0.5F, 0.8F, 3);
        const aether::FrameAnalysis first = engine.analyze(image, false);
        require(first.palmDetectionRan && first.palmsReused == 0 && !first.trackingFallback,
                "first frame did not run a full palm refresh");
        requireOpenHands(first, "initial detection");

        for (int frame = 0; frame < 2; ++frame) {
            const aether::FrameAnalysis reused = engine.analyze(image, false);
            require(!reused.palmDetectionRan && reused.palmsReused == 2 &&
                        !reused.trackingFallback,
                    "stable frame did not reuse both tracked palms");
            require(reused.modelsRan && reused.palmMs == 0.0 && reused.handMs > 0.0,
                    "tracked frame did not report hand-only inference");
            requireOpenHands(reused, "stable tracked frame");
        }
        const aether::FrameAnalysis refresh = engine.analyze(image, false);
        require(refresh.palmDetectionRan && refresh.palmsReused == 0,
                "palm detector did not refresh on the configured third frame boundary");
        const auto cadence = engine.trackingStats();
        require(cadence.frames == 4 && cadence.palmDetections == 2 &&
                    cadence.palmReuseFrames == 2 && cadence.trackingFallbacks == 0 &&
                    cadence.handEstimates == 8,
                "tracking cadence counters are incorrect");

        // Small deterministic camera motion must be followed from the hand
        // landmarks without waiting for the next full palm refresh.
        const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1.0, 0.0, 7.0, 0.0, 1.0, 5.0);
        cv::Mat moved;
        cv::warpAffine(image, moved, shift, image.size(), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar::all(0));
        const cv::Point2f before = wristAverage(first);
        aether::VisionEngine movingEngine(palm.string(), hand.string(), 0.5F, 0.8F, 6);
        const aether::FrameAnalysis anchor = movingEngine.analyze(image, false);
        requireOpenHands(anchor, "moving anchor");
        const cv::Point2f anchorCenter = wristAverage(anchor);
        const aether::FrameAnalysis trackedMove = movingEngine.analyze(moved, false);
        requireOpenHands(trackedMove, "tracked movement");
        require(!trackedMove.palmDetectionRan && trackedMove.palmsReused == 2 &&
                    !trackedMove.trackingFallback,
                "small inter-frame motion incorrectly triggered full detection");
        const cv::Point2f movedCenter = wristAverage(trackedMove);
        require(std::abs((movedCenter.x - anchorCenter.x) - 7.0F) < 4.0F &&
                    std::abs((movedCenter.y - anchorCenter.y) - 5.0F) < 4.0F,
                "tracked landmarks did not follow the translated image");
        (void)before;

        // If a tracked crop no longer contains a valid hand, fail open by doing
        // a full palm refresh in the same frame and clear stale tracks.
        aether::VisionEngine fallbackEngine(palm.string(), hand.string(), 0.5F, 0.8F, 6);
        const aether::FrameAnalysis seeded = fallbackEngine.analyze(image, false);
        requireOpenHands(seeded, "fallback seed");
        const cv::Mat empty(image.rows, image.cols, CV_8UC3, cv::Scalar(16, 16, 16));
        const aether::FrameAnalysis fallback = fallbackEngine.analyze(empty, false);
        require(fallback.trackingFallback && fallback.palmDetectionRan,
                "failed tracked crop did not trigger same-frame palm fallback");
        require(fallback.hands.empty() && fallback.palms.empty(),
                "fallback kept a stale hand after the subject disappeared");
        require(fallbackEngine.trackingStats().trackingFallbacks == 1,
                "fallback counter did not record the recovery");

        aether::VisionEngine everyFrame(palm.string(), hand.string(), 0.5F, 0.8F, 1);
        for (int frame = 0; frame < 2; ++frame) {
            const aether::FrameAnalysis result = everyFrame.analyze(image, false);
            require(result.palmDetectionRan && result.palmsReused == 0,
                    "interval=1 did not preserve every-frame palm detection");
        }

        const cv::Mat fistImage = cv::imread(
            (modelDir.parent_path() / "testdata" / "fist_pexels_9017431.jpg").string(),
            cv::IMREAD_COLOR);
        require(!fistImage.empty(), "Could not load fist tracking image");
        aether::VisionEngine fistEngine(palm.string(), hand.string(), 0.5F, 0.8F, 4);
        const aether::FrameAnalysis fistAnchor = fistEngine.analyze(fistImage, false);
        require(fistAnchor.palmDetectionRan && fistAnchor.hands.size() == 1,
                "fist tracking setup did not produce one hand");
        const aether::FrameAnalysis fistTracked = fistEngine.analyze(fistImage, false);
        require(!fistTracked.palmDetectionRan && fistTracked.hands.size() == 1 &&
                    !fistTracked.trackingFallback,
                "curled-hand pose did not stay on hand-only tracking");
        const auto fistPosture = aether::gesture::classifyHandPosture(
            aether::gesture::extractHandFeatures(fistTracked.hands[0], 0.0F),
            aether::gesture::HandPosture::Unknown);
        require(fistPosture == aether::gesture::HandPosture::Fist,
                "tracked fist lost its Fist classification");

        std::cout << "Vision tracking tests passed: 1-of-3 palm cadence, hand-only reused frames, "
                     "open/fist classification, translation following, same-frame fallback "
                     "and interval=1 compatibility.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Vision tracking test failed: " << exception.what() << '\n';
        return 1;
    }
}
