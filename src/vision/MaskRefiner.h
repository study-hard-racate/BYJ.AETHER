#pragma once

#include <opencv2/core.hpp>

namespace aether::vision {

// Edge-aligns the low-frequency selfie probability map to the current camera
// frame. It deliberately stays cheap enough for a 30 FPS CPU pipeline: the
// guided filter runs at quarter resolution, then blends with the original soft
// matte at full resolution.
class MaskRefiner {
public:
    cv::Mat refine(const cv::Mat& bgrImage, const cv::Mat& rawAlpha);
    void reset();

    double lastTimeMs() const { return lastTimeMs_; }
    float lastMotion() const { return lastMotion_; }

private:
    cv::Mat previousSmallRefined_;
    cv::Mat previousSmallGray_;
    double lastTimeMs_ = 0.0;
    float lastMotion_ = 0.0F;
};

}  // namespace aether::vision
