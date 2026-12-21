#pragma once

#include "vision/Types.h"

#include <opencv2/dnn.hpp>

#include <string>
#include <vector>

namespace aether {

class PalmDetector {
public:
    PalmDetector(const std::string& modelPath, float scoreThreshold = 0.5F,
                 float nmsThreshold = 0.3F);

    std::vector<PalmDetection> detect(const cv::Mat& bgrImage, int maxHands = 2);

    const std::string& modelPath() const { return modelPath_; }
    std::size_t anchorCount() const { return anchors_.size(); }

private:
    std::string modelPath_;
    float scoreThreshold_;
    float nmsThreshold_;
    cv::Size inputSize_{192, 192};
    std::vector<cv::Point2f> anchors_;
    cv::dnn::Net net_;
};

}  // namespace aether
