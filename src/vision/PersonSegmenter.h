#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <string>

namespace aether {

// Lightweight MediaPipe selfie segmentation wrapper used to build a soft,
// temporally stable person matte for depth-correct particle compositing.
class PersonSegmenter {
public:
    PersonSegmenter() = default;

    bool load(const std::string& modelPath);
    bool ready() const { return ready_; }
    const std::string& error() const { return error_; }
    const std::string& modelPath() const { return modelPath_; }

    // Returns a CV_32FC1 alpha matte in [0, 1] at the input resolution.
    // An empty matrix means segmentation was unavailable for this frame.
    cv::Mat estimate(const cv::Mat& bgrImage, double* inferenceMs = nullptr);
    void reset();

    double lastInferenceMs() const { return lastInferenceMs_; }
    float lastCoverage() const { return lastCoverage_; }

private:
    cv::dnn::Net net_;
    std::string modelPath_;
    std::string error_;
    cv::Mat smoothedProbability_;
    bool ready_ = false;
    double lastInferenceMs_ = 0.0;
    float lastCoverage_ = 0.0F;
};

}  // namespace aether
