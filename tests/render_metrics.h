#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

struct CenterMetrics {
    int pixels = 0;
    int white = 0;
    int warm = 0;
    double meanRedMinusBlue = 0.0;

    double whiteRatio() const { return pixels > 0 ? static_cast<double>(white) / pixels : 1.0; }
    double warmRatio() const { return pixels > 0 ? static_cast<double>(warm) / pixels : 0.0; }
};

inline CenterMetrics measureCenter(const cv::Mat& frame, cv::Point2f center, int radius) {
    CenterMetrics result;
    const int left = std::max(0, static_cast<int>(std::floor(center.x)) - radius);
    const int right = std::min(frame.cols - 1, static_cast<int>(std::ceil(center.x)) + radius);
    const int top = std::max(0, static_cast<int>(std::floor(center.y)) - radius);
    const int bottom = std::min(frame.rows - 1, static_cast<int>(std::ceil(center.y)) + radius);
    for (int y = top; y <= bottom; ++y) {
        for (int x = left; x <= right; ++x) {
            const float dx = static_cast<float>(x) - center.x;
            const float dy = static_cast<float>(y) - center.y;
            if (dx * dx + dy * dy > static_cast<float>(radius * radius)) continue;
            const cv::Vec3b pixel = frame.at<cv::Vec3b>(y, x);
            ++result.pixels;
            if (pixel[0] >= 250 && pixel[1] >= 250 && pixel[2] >= 250) ++result.white;
            const int redMinusBlue = static_cast<int>(pixel[2]) - static_cast<int>(pixel[0]);
            if (redMinusBlue >= 12) ++result.warm;
            result.meanRedMinusBlue += redMinusBlue;
        }
    }
    if (result.pixels > 0) result.meanRedMinusBlue /= result.pixels;
    return result;
}

inline double blurredMeanAbsoluteDifference(const cv::Mat& first, const cv::Mat& second) {
    cv::Mat a;
    cv::Mat b;
    cv::GaussianBlur(first, a, cv::Size(9, 9), 0.0);
    cv::GaussianBlur(second, b, cv::Size(9, 9), 0.0);
    cv::Mat difference;
    cv::absdiff(a, b, difference);
    return (cv::mean(difference)[0] + cv::mean(difference)[1] + cv::mean(difference)[2]) / 3.0;
}
