#include "vision/VisionEngine.h"

#include <algorithm>
#include <chrono>

namespace aether {

VisionEngine::VisionEngine(const std::string& palmModelPath,
                           const std::string& handPoseModelPath,
                           float palmScoreThreshold,
                           float handConfidenceThreshold)
    : palmDetector_(palmModelPath, palmScoreThreshold),
      handPoseEstimator_(handPoseModelPath, handConfidenceThreshold) {}

FrameAnalysis VisionEngine::analyze(const cv::Mat& bgrImage,
                                    bool swapHandednessForMirroredInput) {
    FrameAnalysis result;
    if (bgrImage.empty()) {
        return result;
    }

    using Clock = std::chrono::steady_clock;
    const auto palmStart = Clock::now();
    result.palms = palmDetector_.detect(bgrImage, 2);
    const auto palmEnd = Clock::now();

    result.attemptedHands = static_cast<int>(result.palms.size());
    for (std::size_t i = 0; i < result.palms.size(); ++i) {
        HandLandmarks hand;
        if (handPoseEstimator_.estimate(bgrImage, result.palms[i],
                                        static_cast<int>(i), hand)) {
            if (swapHandednessForMirroredInput) {
                hand.handedness = 1.0F - std::clamp(hand.handedness, 0.0F, 1.0F);
            }
            result.hands.push_back(hand);
        }
    }
    const auto handEnd = Clock::now();

    result.palmMs = std::chrono::duration<double, std::milli>(palmEnd - palmStart).count();
    result.handMs = std::chrono::duration<double, std::milli>(handEnd - palmEnd).count();
    result.modelsRan = true;
    return result;
}

}  // namespace aether
