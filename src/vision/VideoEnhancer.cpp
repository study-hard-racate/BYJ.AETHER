#include "vision/VideoEnhancer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>

namespace aether::vision {
namespace {

float smoothstep(float value) {
    const float t = std::clamp(value, 0.0F, 1.0F);
    return t * t * (3.0F - 2.0F * t);
}

float medianOf(std::vector<float>& values, float fallback) {
    if (values.empty()) {
        return fallback;
    }
    const std::size_t middle = values.size() / 2U;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle),
                     values.end());
    return values[middle];
}

}  // namespace

void VideoEnhancer::reset() {
    initialized_ = false;
    exposureEv_ = 0.0F;
    whiteBalanceB_ = whiteBalanceG_ = whiteBalanceR_ = 1.0F;
    lastSubjectLuma_ = 0.0F;
    lastHighlightRatio_ = 0.0F;
    lastTimeMs_ = 0.0;
    lastAnalysisMs_ = 0.0;
    lastToneMs_ = 0.0;
    lastSharpenMs_ = 0.0;
    lastBackdropMs_ = 0.0;
    lastCompositeMs_ = 0.0;
    smallFrame_.release();
    smallWeighted_.release();
    smallWeightedBlurred_.release();
    smallBackgroundBlurred_.release();
    smallBackground8_.release();
    smallWeightBlurred_.release();
    blurredBackground_.release();
    blendWeightBackground_.release();
    blendWeightForeground_.release();
}

VideoEnhancer::GradeParameters VideoEnhancer::analyzeForGpu(
    const cv::Mat& bgrImage, const cv::Mat& personAlpha, float dtSeconds,
    float enhancementStrength, float cinematicStrength) {
    GradeParameters result;
    result.enhancementStrength = std::clamp(enhancementStrength, 0.0F, 1.5F);
    result.cinematicStrength = std::clamp(cinematicStrength, 0.0F, 1.2F);
    if (bgrImage.empty() || bgrImage.type() != CV_8UC3) return result;
    const auto started = std::chrono::steady_clock::now();
    const bool maskValid = personAlpha.type() == CV_32FC1 &&
                           personAlpha.size() == bgrImage.size();
    const cv::Size analysisSize(std::min(bgrImage.cols, 160),
                                std::max(1, static_cast<int>(std::lround(
                                                160.0 * bgrImage.rows / bgrImage.cols))));
    cv::Mat analysis;
    cv::Mat gray;
    cv::Mat smallAlpha;
    cv::resize(bgrImage, analysis, analysisSize, 0.0, 0.0, cv::INTER_AREA);
    cv::cvtColor(analysis, gray, cv::COLOR_BGR2GRAY);
    if (maskValid) cv::resize(personAlpha, smallAlpha, analysisSize, 0.0, 0.0, cv::INTER_AREA);
    std::vector<float> subject;
    double blue = 0.0, green = 0.0, red = 0.0;
    int backgroundCount = 0;
    subject.reserve(static_cast<std::size_t>(gray.total()));
    for (int y = 0; y < gray.rows; ++y) {
        const unsigned char* grayRow = gray.ptr<unsigned char>(y);
        const cv::Vec3b* colorRow = analysis.ptr<cv::Vec3b>(y);
        const float* alphaRow = maskValid ? smallAlpha.ptr<float>(y) : nullptr;
        for (int x = 0; x < gray.cols; ++x) {
            const float luma = static_cast<float>(grayRow[x]) / 255.0F;
            const float alpha = alphaRow != nullptr ? alphaRow[x] : 0.0F;
            if (alphaRow == nullptr || alpha > 0.52F) subject.push_back(luma);
            if (alphaRow == nullptr || alpha < 0.28F) {
                blue += colorRow[x][0];
                green += colorRow[x][1];
                red += colorRow[x][2];
                ++backgroundCount;
            }
        }
    }
    if (subject.size() < 24U) {
        subject.clear();
        for (int y = 0; y < gray.rows; ++y) {
            const unsigned char* row = gray.ptr<unsigned char>(y);
            for (int x = 0; x < gray.cols; ++x) {
                const float luma = static_cast<float>(row[x]) / 255.0F;
                if (luma < 0.94F) subject.push_back(luma);
            }
        }
    }
    const float median = medianOf(subject, 0.5F);
    const float desiredEv = std::clamp(std::log2(0.54F / std::max(0.055F, median)),
                                       -0.42F, 0.98F) * result.enhancementStrength;
    const float dt = std::clamp(dtSeconds, 1.0F / 240.0F, 0.20F);
    const float response = std::max(0.035F, 1.0F - std::exp(-dt / 0.48F));
    if (!initialized_) exposureEv_ = desiredEv * 0.55F;
    else exposureEv_ += (desiredEv - exposureEv_) * response;
    float targetB = 1.0F, targetG = 1.0F, targetR = 1.0F;
    if (backgroundCount > 0) {
        const double average = (blue + green + red) / (3.0 * backgroundCount);
        targetB = 1.0F + (std::clamp(static_cast<float>(average / std::max(1.0, blue / backgroundCount)),
                                     0.92F, 1.08F) - 1.0F) * 0.38F * result.enhancementStrength;
        targetG = 1.0F + (std::clamp(static_cast<float>(average / std::max(1.0, green / backgroundCount)),
                                     0.94F, 1.06F) - 1.0F) * 0.38F * result.enhancementStrength;
        targetR = 1.0F + (std::clamp(static_cast<float>(average / std::max(1.0, red / backgroundCount)),
                                     0.92F, 1.08F) - 1.0F) * 0.38F * result.enhancementStrength;
    }
    if (!initialized_) {
        whiteBalanceB_ = targetB;
        whiteBalanceG_ = targetG;
        whiteBalanceR_ = targetR;
    } else {
        whiteBalanceB_ += (targetB - whiteBalanceB_) * response * 0.72F;
        whiteBalanceG_ += (targetG - whiteBalanceG_) * response * 0.72F;
        whiteBalanceR_ += (targetR - whiteBalanceR_) * response * 0.72F;
    }
    initialized_ = true;
    result.exposureEv = exposureEv_;
    result.whiteBalanceB = whiteBalanceB_;
    result.whiteBalanceG = whiteBalanceG_;
    result.whiteBalanceR = whiteBalanceR_;
    lastAnalysisMs_ = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started).count();
    return result;
}

void VideoEnhancer::process(cv::Mat& bgrImage, const cv::Mat& personAlpha,
                            float dtSeconds, float enhancementStrength,
                            float cinematicStrength) {
    if (bgrImage.empty() || bgrImage.type() != CV_8UC3) {
        return;
    }
    const float strength = std::clamp(enhancementStrength, 0.0F, 1.5F);
    const float cinematic = std::clamp(cinematicStrength, 0.0F, 1.2F);
    if (strength <= 0.001F && cinematic <= 0.001F) {
        return;
    }
    const auto started = std::chrono::steady_clock::now();
    const bool maskValid = personAlpha.type() == CV_32FC1 &&
                           personAlpha.size() == bgrImage.size();
    const cv::Size analysisSize(std::min(bgrImage.cols, 160),
                                std::max(1, static_cast<int>(std::lround(
                                                160.0 * bgrImage.rows / bgrImage.cols))));
    cv::Mat analysis;
    cv::resize(bgrImage, analysis, analysisSize, 0.0, 0.0, cv::INTER_AREA);
    cv::Mat analysisGray;
    cv::cvtColor(analysis, analysisGray, cv::COLOR_BGR2GRAY);
    cv::Mat analysisAlpha;
    if (maskValid) {
        cv::resize(personAlpha, analysisAlpha, analysis.size(), 0.0, 0.0, cv::INTER_AREA);
    }

    std::vector<float> subjectSamples;
    std::vector<float> backgroundSamples;
    subjectSamples.reserve(static_cast<std::size_t>(analysis.total() * 0.7));
    backgroundSamples.reserve(static_cast<std::size_t>(analysis.total() * 0.8));
    double backgroundBlue = 0.0;
    double backgroundGreen = 0.0;
    double backgroundRed = 0.0;
    int subjectCount = 0;
    for (int y = 0; y < analysis.rows; ++y) {
        const unsigned char* grayRow = analysisGray.ptr<unsigned char>(y);
        const cv::Vec3b* colorRow = analysis.ptr<cv::Vec3b>(y);
        const float* alphaRow = maskValid ? analysisAlpha.ptr<float>(y) : nullptr;
        for (int x = 0; x < analysis.cols; ++x) {
            const float luma = static_cast<float>(grayRow[x]) / 255.0F;
            const float alpha = alphaRow != nullptr ? alphaRow[x] : 0.0F;
            if (alphaRow != nullptr && alpha > 0.52F) {
                subjectSamples.push_back(luma);
                ++subjectCount;
            }
            if (alphaRow == nullptr || alpha < 0.28F) {
                backgroundSamples.push_back(luma);
                const cv::Vec3b& pixel = colorRow[x];
                backgroundBlue += pixel[0];
                backgroundGreen += pixel[1];
                backgroundRed += pixel[2];
            }
        }
    }
    if (subjectSamples.size() < 24U) {
        subjectSamples.clear();
        for (int y = 0; y < analysisGray.rows; ++y) {
            const unsigned char* row = analysisGray.ptr<unsigned char>(y);
            for (int x = 0; x < analysisGray.cols; ++x) {
                const float luma = static_cast<float>(row[x]) / 255.0F;
                // Ignore already clipped windows when choosing whole-frame
                // fallback exposure; they otherwise dominate a backlit scene.
                if (luma < 0.94F) {
                    subjectSamples.push_back(luma);
                }
            }
        }
        subjectCount = static_cast<int>(subjectSamples.size());
    }

    const float subjectMedian = medianOf(subjectSamples, 0.5F);
    const float desiredEv = std::clamp(std::log2(0.54F / std::max(0.055F, subjectMedian)),
                                       -0.42F, 0.98F) * strength;
    const float clampedDt = std::clamp(dtSeconds, 1.0F / 240.0F, 0.20F);
    const float response = std::max(0.035F, 1.0F - std::exp(-clampedDt / 0.48F));
    if (!initialized_) {
        // Reach a useful backlit exposure quickly, then settle through the
        // normal time constant instead of flashing once per frame.
        exposureEv_ = desiredEv * 0.55F;
    } else {
        exposureEv_ += (desiredEv - exposureEv_) * response;
    }

    float targetB = 1.0F;
    float targetG = 1.0F;
    float targetR = 1.0F;
    if (!backgroundSamples.empty()) {
        const double count = static_cast<double>(backgroundSamples.size());
        const double average = (backgroundBlue + backgroundGreen + backgroundRed) / (3.0 * count);
        targetB = static_cast<float>(average / std::max(1.0, backgroundBlue / count));
        targetG = static_cast<float>(average / std::max(1.0, backgroundGreen / count));
        targetR = static_cast<float>(average / std::max(1.0, backgroundRed / count));
        // Partial gray-world correction avoids cooling naturally warm skin or
        // coloured practical lights. The mathematical correction is small.
        targetB = 1.0F + (std::clamp(targetB, 0.92F, 1.08F) - 1.0F) * 0.38F * strength;
        targetG = 1.0F + (std::clamp(targetG, 0.94F, 1.06F) - 1.0F) * 0.38F * strength;
        targetR = 1.0F + (std::clamp(targetR, 0.92F, 1.08F) - 1.0F) * 0.38F * strength;
    }
    if (!initialized_) {
        whiteBalanceB_ = targetB;
        whiteBalanceG_ = targetG;
        whiteBalanceR_ = targetR;
    } else {
        whiteBalanceB_ += (targetB - whiteBalanceB_) * response * 0.72F;
        whiteBalanceG_ += (targetG - whiteBalanceG_) * response * 0.72F;
        whiteBalanceR_ += (targetR - whiteBalanceR_) * response * 0.72F;
    }
    initialized_ = true;

    const auto analysisFinished = std::chrono::steady_clock::now();

    cv::Mat lookup(1, 256, CV_8UC3);
    const float filmGain = std::pow(2.0F, exposureEv_ * 0.88F);
    const float normalization = std::max(1.0e-5F, 1.0F - std::exp(-filmGain));
    const std::array<float, 3> whiteBalance{whiteBalanceB_, whiteBalanceG_, whiteBalanceR_};
    for (int value = 0; value < 256; ++value) {
        cv::Vec3b& entry = lookup.at<cv::Vec3b>(0, value);
        for (int channel = 0; channel < 3; ++channel) {
            const float linear = std::clamp(static_cast<float>(value) / 255.0F *
                                                whiteBalance[static_cast<std::size_t>(channel)],
                                            0.0F, 1.0F);
            const float mapped = (1.0F - std::exp(-filmGain * linear)) / normalization;
            entry[channel] = cv::saturate_cast<unsigned char>(mapped * 255.0F);
        }
    }
    cv::LUT(bgrImage, lookup, mapped_);
    const auto toneFinished = std::chrono::steady_clock::now();

    // Thresholded-looking edges are avoided; this is a very light unsharp
    // pass after the tone curve and before the background-only lens softness.
    const float sharpen = std::clamp(0.11F * strength, 0.0F, 0.16F);
    if (sharpen > 0.002F) {
        cv::GaussianBlur(mapped_, blurred_, cv::Size(3, 3), 0.0);
        cv::addWeighted(mapped_, 1.0F + sharpen, blurred_, -sharpen, 0.0, mapped_);
    }
    const auto sharpenFinished = std::chrono::steady_clock::now();

    const bool backdrop = maskValid && cinematic > 0.001F;
    if (backdrop) {
        const cv::Size smallSize(std::max(1, (bgrImage.cols + 7) / 8),
                                 std::max(1, (bgrImage.rows + 7) / 8));
        cv::Mat smallColor;
        cv::Mat smallColorFloat;
        cv::Mat smallAlpha;
        cv::resize(mapped_, smallColor, smallSize, 0.0, 0.0, cv::INTER_AREA);
        cv::resize(personAlpha, smallAlpha, smallSize, 0.0, 0.0, cv::INTER_AREA);
        smallColor.convertTo(smallColorFloat, CV_32FC3);
        cv::Mat backgroundWeight;
        cv::subtract(cv::Scalar(1.0), smallAlpha, backgroundWeight);
        std::vector<cv::Mat> weightChannels(3, backgroundWeight);
        cv::Mat weight3;
        cv::merge(weightChannels, weight3);
        smallWeighted_ = smallColorFloat.mul(weight3);
        const double sigma = 1.15 + 2.15 * cinematic;
        cv::GaussianBlur(smallWeighted_, smallWeightedBlurred_, cv::Size(0, 0), sigma);
        cv::GaussianBlur(backgroundWeight, smallWeightBlurred_, cv::Size(0, 0), sigma);
        cv::Mat denominator = smallWeightBlurred_ + 0.004F;
        std::vector<cv::Mat> denominatorChannels(3, denominator);
        cv::Mat denominator3;
        cv::merge(denominatorChannels, denominator3);
        cv::divide(smallWeightedBlurred_, denominator3, smallBackgroundBlurred_);
        // Ink colour and vignette only need to be evaluated for background
        // pixels at quarter resolution. The person receives the full-res tone
        // curve and sharpening above and stays outside this treatment.
        const float inkMix = std::min(0.38F, cinematic * 0.44F);
        for (int y = 0; y < smallBackgroundBlurred_.rows; ++y) {
            float* row = smallBackgroundBlurred_.ptr<float>(y);
            const float normalizedY = (static_cast<float>(y) + 0.5F) /
                                      smallBackgroundBlurred_.rows * 2.0F - 1.0F;
            for (int x = 0; x < smallBackgroundBlurred_.cols; ++x) {
                float& blue = row[x * 3];
                float& green = row[x * 3 + 1];
                float& red = row[x * 3 + 2];
                const float luminance = 0.114F * blue + 0.587F * green + 0.299F * red;
                const float gradedBlue = (luminance + (blue - luminance) * 0.84F) * 0.94F;
                const float gradedGreen = (luminance + (green - luminance) * 0.84F) * 0.94F;
                const float gradedRed = (luminance + (red - luminance) * 0.84F) * 0.94F;
                blue += (gradedBlue - blue) * inkMix;
                green += (gradedGreen - green) * inkMix;
                red += (gradedRed - red) * inkMix;
                const float normalizedX = (static_cast<float>(x) + 0.5F) /
                                          smallBackgroundBlurred_.cols * 2.0F - 1.0F;
                const float radius = std::sqrt(normalizedX * normalizedX +
                                               normalizedY * normalizedY);
                const float vignette = 1.0F - cinematic * 0.26F *
                                                  smoothstep((radius - 0.34F) / 0.86F);
                blue *= vignette;
                green *= vignette;
                red *= vignette;
            }
        }
        smallBackgroundBlurred_.convertTo(smallBackground8_, CV_8UC3);
        cv::resize(smallBackground8_, blurredBackground_, bgrImage.size(), 0.0, 0.0,
                   cv::INTER_LINEAR);
    }
    const auto backdropFinished = std::chrono::steady_clock::now();

    const float blurLimit = std::min(0.40F, cinematic * 0.72F);
    output_.create(bgrImage.size(), CV_8UC3);
    if (backdrop && blurLimit > 0.001F) {
        cv::Mat backgroundVisibility;
        cv::subtract(cv::Scalar(1.0), personAlpha, backgroundVisibility);
        cv::multiply(backgroundVisibility, cv::Scalar(blurLimit), blendWeightBackground_);
        cv::subtract(cv::Scalar(1.0), blendWeightBackground_, blendWeightForeground_);
        // blendLinear is vectorised and operates directly on 8-bit frames. It
        // replaces the former full-resolution scalar grading loop (~9 ms).
        cv::blendLinear(mapped_, blurredBackground_, blendWeightForeground_,
                       blendWeightBackground_, output_);
    } else {
        output_ = mapped_;
    }
    output_.copyTo(bgrImage);
    const auto compositeFinished = std::chrono::steady_clock::now();

    double subjectLumaSum = 0.0;
    int subjectPixels = 0;
    int highlightPixels = 0;
    cv::Mat metricFrame;
    cv::resize(output_, metricFrame, analysisSize, 0.0, 0.0, cv::INTER_AREA);
    cv::Mat metricAlpha;
    if (maskValid) {
        cv::resize(personAlpha, metricAlpha, metricFrame.size(), 0.0, 0.0, cv::INTER_AREA);
    }
    for (int y = 0; y < metricFrame.rows; ++y) {
        const cv::Vec3b* row = metricFrame.ptr<cv::Vec3b>(y);
        const float* alphaRow = maskValid ? metricAlpha.ptr<float>(y) : nullptr;
        for (int x = 0; x < metricFrame.cols; ++x) {
            if (alphaRow != nullptr && alphaRow[x] <= 0.52F) {
                continue;
            }
            const float outputLuma = (0.114F * row[x][0] + 0.587F * row[x][1] +
                                      0.299F * row[x][2]) / 255.0F;
            subjectLumaSum += outputLuma;
            ++subjectPixels;
            if (outputLuma >= 0.96F) {
                ++highlightPixels;
            }
        }
    }
    lastSubjectLuma_ = subjectPixels > 0
                           ? static_cast<float>(subjectLumaSum / subjectPixels)
                           : 0.0F;
    lastHighlightRatio_ = subjectPixels > 0
                              ? static_cast<float>(highlightPixels) / subjectPixels
                              : 0.0F;
    lastTimeMs_ = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - started)
                      .count();
    lastAnalysisMs_ = std::chrono::duration<double, std::milli>(analysisFinished - started).count();
    lastToneMs_ = std::chrono::duration<double, std::milli>(toneFinished - analysisFinished).count();
    lastSharpenMs_ = std::chrono::duration<double, std::milli>(sharpenFinished - toneFinished).count();
    lastBackdropMs_ = std::chrono::duration<double, std::milli>(backdropFinished - sharpenFinished).count();
    lastCompositeMs_ = std::chrono::duration<double, std::milli>(compositeFinished - backdropFinished).count();
}

}  // namespace aether::vision
