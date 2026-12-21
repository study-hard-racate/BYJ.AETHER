#pragma once

#include "vision/HandPoseEstimator.h"
#include "vision/PalmDetector.h"
#include "vision/Types.h"

#include <string>
#include <cstdint>
#include <vector>

namespace aether {

class VisionEngine {
public:
    VisionEngine(const std::string& palmModelPath,
                 const std::string& handPoseModelPath,
                 float palmScoreThreshold = 0.5F,
                 float handConfidenceThreshold = 0.8F,
                 int palmDetectionInterval = 3);

    FrameAnalysis analyze(const cv::Mat& bgrImage, bool swapHandednessForMirroredInput = false);
    void resetTracking();
    void setPalmDetectionInterval(int frames);
    int palmDetectionInterval() const { return palmDetectionInterval_; }

    struct TrackingStats {
        std::uint64_t frames = 0;
        std::uint64_t palmDetections = 0;
        std::uint64_t palmReuseFrames = 0;
        std::uint64_t trackingFallbacks = 0;
        std::uint64_t handEstimates = 0;
    };
    TrackingStats trackingStats() const { return trackingStats_; }

    const std::string& palmModelPath() const { return palmDetector_.modelPath(); }
    const std::string& handPoseModelPath() const { return handPoseEstimator_.modelPath(); }

private:
    void estimateHands(const cv::Mat& bgrImage, const std::vector<PalmDetection>& palms,
                       bool swapHandednessForMirroredInput, FrameAnalysis& result);
    static PalmDetection palmFromHand(const HandLandmarks& hand);

    PalmDetector palmDetector_;
    HandPoseEstimator handPoseEstimator_;
    int palmDetectionInterval_ = 3;
    int framesSincePalmDetection_ = 3;
    std::vector<PalmDetection> trackedPalms_;
    TrackingStats trackingStats_;
};

}  // namespace aether
