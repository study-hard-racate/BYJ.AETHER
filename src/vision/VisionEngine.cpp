#include "vision/VisionEngine.h"

#include <algorithm>
#include <array>
#include <chrono>

namespace aether {

VisionEngine::VisionEngine(const std::string& palmModelPath,
                           const std::string& handPoseModelPath,
                           float palmScoreThreshold,
                           float handConfidenceThreshold,
                           int palmDetectionInterval)
    : palmDetector_(palmModelPath, palmScoreThreshold),
      handPoseEstimator_(handPoseModelPath, handConfidenceThreshold) {
    setPalmDetectionInterval(palmDetectionInterval);
    resetTracking();
}

void VisionEngine::setPalmDetectionInterval(int frames) {
    palmDetectionInterval_ = std::clamp(frames, 1, 6);
}

void VisionEngine::resetTracking() {
    trackedPalms_.clear();
    framesSincePalmDetection_ = palmDetectionInterval_;
    trackingStats_ = {};
}

void VisionEngine::estimateHands(const cv::Mat& bgrImage,
                                 const std::vector<PalmDetection>& palms,
                                 bool swapHandednessForMirroredInput,
                                 FrameAnalysis& result) {
    result.attemptedHands += static_cast<int>(palms.size());
    for (std::size_t i = 0; i < palms.size(); ++i) {
        ++trackingStats_.handEstimates;
        HandLandmarks hand;
        if (handPoseEstimator_.estimate(bgrImage, palms[i], static_cast<int>(i), hand)) {
            if (swapHandednessForMirroredInput) {
                hand.handedness = 1.0F - std::clamp(hand.handedness, 0.0F, 1.0F);
            }
            result.hands.push_back(hand);
        }
    }
}

PalmDetection VisionEngine::palmFromHand(const HandLandmarks& hand) {
    // MediaPipe hand landmarks [0,5,9,13,17,1,2] are the wrist,
    // four finger MCPs and the two palm-base points used by the palm model.
    constexpr std::array<int, kPalmLandmarkCount> kPalmIds{0, 5, 9, 13, 17, 1, 2};
    PalmDetection palm;
    float left = hand.screen[0].x;
    float right = left;
    float top = hand.screen[0].y;
    float bottom = top;
    for (std::size_t i = 0; i < kPalmIds.size(); ++i) {
        const cv::Point3f& point = hand.screen[static_cast<std::size_t>(kPalmIds[i])];
        palm.landmarks[i] = {point.x, point.y};
        left = std::min(left, point.x);
        right = std::max(right, point.x);
        top = std::min(top, point.y);
        bottom = std::max(bottom, point.y);
    }
    // The hand model's box is intentionally larger than the palm. Rebuild the
    // tighter detector-style square around the seven tracked palm points.
    const float width = std::max(2.0F, right - left);
    const float height = std::max(2.0F, bottom - top);
    const float side = std::max(width, height);
    const cv::Point2f center((left + right) * 0.5F, (top + bottom) * 0.5F);
    palm.box = cv::Rect2f(center.x - side * 0.5F, center.y - side * 0.5F,
                          side, side);
    palm.score = std::clamp(hand.confidence, 0.0F, 1.0F);
    return palm;
}

FrameAnalysis VisionEngine::analyze(const cv::Mat& bgrImage,
                                    bool swapHandednessForMirroredInput) {
    FrameAnalysis result;
    if (bgrImage.empty()) {
        return result;
    }

    ++trackingStats_.frames;
    using Clock = std::chrono::steady_clock;
    double palmElapsedMs = 0.0;
    double handElapsedMs = 0.0;
    const bool fullPalmDetection =
        framesSincePalmDetection_ >= palmDetectionInterval_ - 1;
    std::vector<PalmDetection> candidates;
    if (fullPalmDetection) {
        result.palmDetectionRan = true;
        const auto palmStart = Clock::now();
        candidates = palmDetector_.detect(bgrImage, 2);
        palmElapsedMs = std::chrono::duration<double, std::milli>(
                            Clock::now() - palmStart)
                            .count();
        result.palms = candidates;
        framesSincePalmDetection_ = 0;
        ++trackingStats_.palmDetections;
        const auto handStart = Clock::now();
        estimateHands(bgrImage, candidates, swapHandednessForMirroredInput, result);
        handElapsedMs = std::chrono::duration<double, std::milli>(
                            Clock::now() - handStart)
                            .count();
    } else {
        candidates = trackedPalms_;
        result.palms = candidates;
        result.palmsReused = static_cast<int>(candidates.size());
        ++framesSincePalmDetection_;
        ++trackingStats_.palmReuseFrames;
        const auto trackedHandStart = Clock::now();
        estimateHands(bgrImage, candidates, swapHandednessForMirroredInput, result);
        handElapsedMs += std::chrono::duration<double, std::milli>(
                             Clock::now() - trackedHandStart)
                             .count();

        // A low-confidence/failed hand estimate may mean fast motion or a new
        // hand entering. Re-detect palms in the same frame rather than letting
        // the stale track survive until the next scheduled refresh.
        if (!candidates.empty() && result.hands.size() < candidates.size()) {
            result.trackingFallback = true;
            ++trackingStats_.trackingFallbacks;
            const auto palmStart = Clock::now();
            result.palms = palmDetector_.detect(bgrImage, 2);
            palmElapsedMs = std::chrono::duration<double, std::milli>(
                                Clock::now() - palmStart)
                                .count();
            result.palmDetectionRan = true;
            result.hands.clear();
            result.attemptedHands = 0;
            framesSincePalmDetection_ = 0;
            ++trackingStats_.palmDetections;
            const auto redetectHandStart = Clock::now();
            estimateHands(bgrImage, result.palms, swapHandednessForMirroredInput, result);
            handElapsedMs += std::chrono::duration<double, std::milli>(
                                 Clock::now() - redetectHandStart)
                                 .count();
        }
    }

    result.palmMs = palmElapsedMs;
    result.handMs = handElapsedMs;
    result.modelsRan = result.palmDetectionRan || result.attemptedHands > 0;

    if (!result.hands.empty()) {
        trackedPalms_.clear();
        trackedPalms_.reserve(result.hands.size());
        for (const HandLandmarks& hand : result.hands) {
            trackedPalms_.push_back(palmFromHand(hand));
        }
        // On reused frames expose the freshly estimated palm geometry so boxes
        // and landmark overlays describe the current frame, not the previous.
        if (!result.palmDetectionRan) {
            result.palms = trackedPalms_;
        }
    } else {
        trackedPalms_.clear();
    }
    return result;
}

}  // namespace aether
