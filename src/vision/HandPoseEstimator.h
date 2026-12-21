#pragma once

#include "vision/Types.h"

#include <opencv2/dnn.hpp>

#include <string>

namespace aether {

class HandPoseEstimator {
public:
    HandPoseEstimator(const std::string& modelPath, float confidenceThreshold = 0.8F);

    bool estimate(const cv::Mat& bgrImage, const PalmDetection& palm,
                  int palmIndex, HandLandmarks& output);

    const std::string& modelPath() const { return modelPath_; }

private:
    struct CropResult {
        cv::Mat image;
        cv::Point2f topLeft;
        cv::Point2f bottomRight;
        cv::Point2f bias;
        bool ok = false;
    };

    static CropResult cropAndPadFromPalm(const cv::Mat& image,
                                         const cv::Point2f& topLeft,
                                         const cv::Point2f& bottomRight,
                                         bool forRotation);

    std::string modelPath_;
    float confidenceThreshold_;
    cv::Size inputSize_{224, 224};
    cv::dnn::Net net_;
};

}  // namespace aether
