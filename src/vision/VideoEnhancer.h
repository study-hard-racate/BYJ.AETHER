#pragma once

#include <opencv2/core.hpp>

namespace aether::vision {

// CPU reference implementation of the camera grade. It only touches the frame
// after hand/gesture inference and before particle composition. Exposure and
// white balance targets are time-smoothed; a zero strength leaves pixels
// untouched, and an optional person matte protects the subject from the
// cinematic background treatment.
class VideoEnhancer {
public:
    struct GradeParameters {
        float exposureEv = 0.0F;
        float whiteBalanceB = 1.0F;
        float whiteBalanceG = 1.0F;
        float whiteBalanceR = 1.0F;
        float enhancementStrength = 0.0F;
        float cinematicStrength = 0.0F;
    };

    // Runs only the small analysis/state-update part of the grade. The D3D11
    // backend uses this once per frame and performs the full-resolution tone,
    // softness and vignette work on the GPU.
    GradeParameters analyzeForGpu(const cv::Mat& bgrImage, const cv::Mat& personAlpha,
                                  float dtSeconds, float enhancementStrength,
                                  float cinematicStrength);

    void process(cv::Mat& bgrImage, const cv::Mat& personAlpha, float dtSeconds,
                 float enhancementStrength, float cinematicStrength);
    void reset();

    float currentExposureEv() const { return exposureEv_; }
    float lastSubjectLuma() const { return lastSubjectLuma_; }
    float lastHighlightRatio() const { return lastHighlightRatio_; }
    double lastTimeMs() const { return lastTimeMs_; }
    double lastAnalysisMs() const { return lastAnalysisMs_; }
    double lastToneMs() const { return lastToneMs_; }
    double lastSharpenMs() const { return lastSharpenMs_; }
    double lastBackdropMs() const { return lastBackdropMs_; }
    double lastCompositeMs() const { return lastCompositeMs_; }

private:
    cv::Mat mapped_;
    cv::Mat blurred_;
    cv::Mat output_;
    cv::Mat smallFrame_;
    cv::Mat smallWeighted_;
    cv::Mat smallWeightedBlurred_;
    cv::Mat smallBackgroundBlurred_;
    cv::Mat smallBackground8_;
    cv::Mat smallWeightBlurred_;
    cv::Mat blurredBackground_;
    cv::Mat blendWeightBackground_;
    cv::Mat blendWeightForeground_;

    bool initialized_ = false;
    float exposureEv_ = 0.0F;
    float whiteBalanceB_ = 1.0F;
    float whiteBalanceG_ = 1.0F;
    float whiteBalanceR_ = 1.0F;
    float lastSubjectLuma_ = 0.0F;
    float lastHighlightRatio_ = 0.0F;
    double lastTimeMs_ = 0.0;
    double lastAnalysisMs_ = 0.0;
    double lastToneMs_ = 0.0;
    double lastSharpenMs_ = 0.0;
    double lastBackdropMs_ = 0.0;
    double lastCompositeMs_ = 0.0;
};

}  // namespace aether::vision
