#include "vision/MaskRefiner.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace aether::vision {

void MaskRefiner::reset() {
    previousSmallRefined_.release();
    previousSmallGray_.release();
    lastTimeMs_ = 0.0;
    lastMotion_ = 0.0F;
}

cv::Mat MaskRefiner::refine(const cv::Mat& bgrImage, const cv::Mat& rawAlpha) {
    if (bgrImage.empty() || bgrImage.type() != CV_8UC3 ||
        rawAlpha.empty() || rawAlpha.type() != CV_32FC1 || rawAlpha.size() != bgrImage.size()) {
        lastTimeMs_ = 0.0;
        return {};
    }
    const auto started = std::chrono::steady_clock::now();
    // The segmentation model itself runs at 256x144. Guiding at roughly the
    // same scale avoids paying for invented detail while still aligning real
    // silhouette edges with the camera colour.
    const cv::Size smallSize(std::max(1, (bgrImage.cols + 7) / 8),
                             std::max(1, (bgrImage.rows + 7) / 8));

    cv::Mat smallColor;
    cv::Mat smallAlpha;
    cv::resize(bgrImage, smallColor, smallSize, 0.0, 0.0, cv::INTER_AREA);
    cv::resize(rawAlpha, smallAlpha, smallSize, 0.0, 0.0, cv::INTER_AREA);

    cv::Mat smallGray;
    cv::cvtColor(smallColor, smallGray, cv::COLOR_BGR2GRAY);
    smallGray.convertTo(smallGray, CV_32FC1, 1.0 / 255.0);

    float motion = 0.0F;
    if (!previousSmallGray_.empty() && previousSmallGray_.size() == smallGray.size()) {
        cv::Mat difference;
        cv::absdiff(previousSmallGray_, smallGray, difference);
        motion = std::clamp(static_cast<float>(cv::mean(difference)[0]) * 9.0F, 0.0F, 1.0F);
    }
    previousSmallGray_ = smallGray.clone();
    lastMotion_ = motion;

    // Colour guided filter: I is the low-resolution luminance guide, p is the
    // model probability. A small regularizer aligns edges without turning soft
    // hair and finger boundaries into binary cutouts.
    const int radius = 2;
    const cv::Size window(radius * 2 + 1, radius * 2 + 1);
    const float epsilon = 0.0028F;
    cv::Mat meanI;
    cv::Mat meanP;
    cv::Mat correlationI;
    cv::Mat correlationIP;
    cv::boxFilter(smallGray, meanI, CV_32F, window);
    cv::boxFilter(smallAlpha, meanP, CV_32F, window);
    const cv::Mat graySquared = smallGray.mul(smallGray);
    const cv::Mat grayAlpha = smallGray.mul(smallAlpha);
    cv::boxFilter(graySquared, correlationI, CV_32F, window);
    cv::boxFilter(grayAlpha, correlationIP, CV_32F, window);

    cv::Mat coefficientA;
    cv::Mat coefficientB;
    cv::Mat varianceRaw;
    cv::Mat covarianceRaw;
    cv::subtract(correlationI, meanI.mul(meanI), varianceRaw);
    cv::subtract(correlationIP, meanI.mul(meanP), covarianceRaw);
    cv::Mat regularized;
    cv::add(varianceRaw, cv::Scalar(epsilon), regularized);
    cv::divide(covarianceRaw, regularized, coefficientA);
    cv::subtract(meanP, coefficientA.mul(meanI), coefficientB);

    cv::Mat meanA;
    cv::Mat meanB;
    cv::boxFilter(coefficientA, meanA, CV_32F, window);
    cv::boxFilter(coefficientB, meanB, CV_32F, window);
    cv::Mat guidedSmall;
    cv::add(meanA.mul(smallGray), meanB, guidedSmall);
    cv::max(guidedSmall, 0.0, guidedSmall);
    cv::min(guidedSmall, 1.0, guidedSmall);

    cv::Mat refinedSmall;
    cv::addWeighted(guidedSmall, 0.68, smallAlpha, 0.32, 0.0, refinedSmall);
    cv::max(refinedSmall, 0.0, refinedSmall);
    cv::min(refinedSmall, 1.0, refinedSmall);

    if (!previousSmallRefined_.empty() && previousSmallRefined_.size() == refinedSmall.size()) {
        // Static scenes keep more history to suppress edge crawl. Real hand or
        // head motion increases the current-frame weight immediately.
        const float currentWeight = std::clamp(0.58F + 0.34F * motion, 0.58F, 0.92F);
        cv::addWeighted(previousSmallRefined_, 1.0F - currentWeight,
                        refinedSmall, currentWeight, 0.0, refinedSmall);
    }
    previousSmallRefined_ = refinedSmall.clone();
    cv::Mat refined;
    cv::resize(refinedSmall, refined, bgrImage.size(), 0.0, 0.0, cv::INTER_LINEAR);
    lastTimeMs_ = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - started)
                      .count();
    return refined;
}

}  // namespace aether::vision
