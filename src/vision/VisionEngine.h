#pragma once

#include "vision/HandPoseEstimator.h"
#include "vision/PalmDetector.h"
#include "vision/Types.h"

#include <string>

namespace aether {

class VisionEngine {
public:
    VisionEngine(const std::string& palmModelPath,
                 const std::string& handPoseModelPath,
                 float palmScoreThreshold = 0.5F,
                 float handConfidenceThreshold = 0.8F);

    FrameAnalysis analyze(const cv::Mat& bgrImage, bool swapHandednessForMirroredInput = false);

    const std::string& palmModelPath() const { return palmDetector_.modelPath(); }
    const std::string& handPoseModelPath() const { return handPoseEstimator_.modelPath(); }

private:
    PalmDetector palmDetector_;
    HandPoseEstimator handPoseEstimator_;
};

}  // namespace aether
