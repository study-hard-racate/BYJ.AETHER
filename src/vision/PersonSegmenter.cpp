#include "vision/PersonSegmenter.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aether {
namespace {

constexpr int kInputWidth = 256;
constexpr int kInputHeight = 144;
constexpr float kProbabilityLow = 0.28F;
constexpr float kProbabilityHigh = 0.78F;
constexpr float kTemporalCurrentWeight = 0.62F;

float smoothstep(float value) {
    const float t = std::clamp(value, 0.0F, 1.0F);
    return t * t * (3.0F - 2.0F * t);
}

}  // namespace

bool PersonSegmenter::load(const std::string& modelPath) {
    ready_ = false;
    error_.clear();
    modelPath_.clear();
    smoothedProbability_.release();
    try {
        net_ = cv::dnn::readNet(modelPath);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        if (net_.getUnconnectedOutLayersNames().empty()) {
            throw std::runtime_error("selfie segmentation model exposes no outputs");
        }
        modelPath_ = modelPath;
        ready_ = true;
    } catch (const std::exception& exception) {
        error_ = exception.what();
        ready_ = false;
    }
    return ready_;
}

void PersonSegmenter::reset() {
    smoothedProbability_.release();
    lastCoverage_ = 0.0F;
}

cv::Mat PersonSegmenter::estimate(const cv::Mat& bgrImage, double* inferenceMs) {
    auto reportTiming = [&](double milliseconds) {
        lastInferenceMs_ = milliseconds;
        if (inferenceMs != nullptr) {
            *inferenceMs = milliseconds;
        }
    };
    if (!ready_ || bgrImage.empty() || bgrImage.type() != CV_8UC3) {
        reportTiming(0.0);
        return {};
    }

    try {
        const auto started = std::chrono::steady_clock::now();
        cv::dnn::Image2BlobParams params;
        params.datalayout = cv::dnn::DNN_LAYOUT_NHWC;
        params.ddepth = CV_32F;
        params.mean = cv::Scalar::all(0.0);
        params.scalefactor = cv::Scalar::all(1.0 / 255.0);
        params.size = cv::Size(kInputWidth, kInputHeight);
        params.swapRB = true;
        params.paddingmode = cv::dnn::DNN_PMODE_NULL;
        const cv::Mat blob = cv::dnn::blobFromImageWithParams(bgrImage, params);

        net_.setInput(blob);
        cv::Mat output = net_.forward();
        if (output.total() != static_cast<std::size_t>(kInputWidth * kInputHeight)) {
            return {};
        }
        cv::Mat current = output.reshape(1, kInputHeight);
        current.convertTo(current, CV_32FC1);
        cv::max(current, 0.0, current);
        cv::min(current, 1.0, current);

        if (smoothedProbability_.empty() || smoothedProbability_.size() != current.size()) {
            smoothedProbability_ = current.clone();
        } else {
            cv::addWeighted(smoothedProbability_, 1.0F - kTemporalCurrentWeight,
                            current, kTemporalCurrentWeight, 0.0, smoothedProbability_);
        }

        cv::Mat alpha(kInputHeight, kInputWidth, CV_32FC1);
        int covered = 0;
        for (int y = 0; y < alpha.rows; ++y) {
            const float* source = smoothedProbability_.ptr<float>(y);
            float* destination = alpha.ptr<float>(y);
            for (int x = 0; x < alpha.cols; ++x) {
                const float probability = source[x];
                destination[x] = smoothstep((probability - kProbabilityLow) /
                                            (kProbabilityHigh - kProbabilityLow));
                if (destination[x] >= 0.5F) {
                    ++covered;
                }
            }
        }
        lastCoverage_ = static_cast<float>(covered) /
                        static_cast<float>(kInputWidth * kInputHeight);
        cv::GaussianBlur(alpha, alpha, cv::Size(0, 0), 0.72);

        cv::Mat fullResolution;
        cv::resize(alpha, fullResolution, bgrImage.size(), 0.0, 0.0, cv::INTER_LINEAR);
        const double elapsedMs = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
        reportTiming(elapsedMs);
        return fullResolution;
    } catch (const std::exception& exception) {
        error_ = exception.what();
        reportTiming(0.0);
        return {};
    }
}

}  // namespace aether
