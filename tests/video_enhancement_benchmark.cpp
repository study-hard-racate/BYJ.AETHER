#include "vision/MaskRefiner.h"
#include "vision/VideoEnhancer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

struct Timing {
    double p50 = 0.0;
    double p95 = 0.0;
    double mean = 0.0;
};

Timing summarize(std::vector<double> values) {
    if (values.empty()) {
        return {};
    }
    std::sort(values.begin(), values.end());
    double sum = 0.0;
    for (double value : values) {
        sum += value;
    }
    Timing result;
    result.mean = sum / values.size();
    result.p50 = values[values.size() * 50 / 100];
    result.p95 = values[std::min(values.size() - 1U, values.size() * 95 / 100)];
    return result;
}

void print(const char* name, const Timing& timing) {
    std::cout << std::left << std::setw(18) << name
              << " mean=" << std::fixed << std::setprecision(2) << std::setw(6) << timing.mean
              << " ms  p50=" << std::setw(6) << timing.p50
              << " ms  p95=" << std::setw(6) << timing.p95 << " ms\n";
}

}  // namespace

int main() {
    constexpr int width = 1280;
    constexpr int height = 720;
    constexpr int warmup = 12;
    constexpr int iterations = 120;
    cv::Mat base(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
        cv::Vec3b* row = base.ptr<cv::Vec3b>(y);
        for (int x = 0; x < width; ++x) {
            const int texture = ((x / 21) ^ (y / 17)) & 7;
            row[x] = cv::Vec3b(cv::saturate_cast<unsigned char>(22 + texture * 2),
                               cv::saturate_cast<unsigned char>(28 + texture * 2),
                               cv::saturate_cast<unsigned char>(35 + texture * 3));
        }
    }
    cv::rectangle(base, cv::Rect(940, 65, 290, 330), cv::Vec3b(243, 247, 250), cv::FILLED);
    cv::ellipse(base, cv::Point(560, 350), cv::Size(165, 275), 0.0, 0.0, 360.0,
                cv::Vec3b(72, 88, 108), cv::FILLED, cv::LINE_AA);
    cv::Mat rawAlpha(height, width, CV_32FC1, cv::Scalar(0.0));
    cv::ellipse(rawAlpha, cv::Point(560, 350), cv::Size(168, 278), 0.0, 0.0, 360.0,
                cv::Scalar(1.0), cv::FILLED, cv::LINE_AA);

    aether::vision::MaskRefiner refiner;
    aether::vision::VideoEnhancer enhancer;
    std::vector<double> refineTimes;
    std::vector<double> gradeTimes;
    cv::Mat refined;
    for (int i = 0; i < warmup + iterations; ++i) {
        const auto refineStarted = std::chrono::steady_clock::now();
        refined = refiner.refine(base, rawAlpha);
        const double refineMs = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - refineStarted)
                                    .count();
        cv::Mat frame = base.clone();
        const auto gradeStarted = std::chrono::steady_clock::now();
        enhancer.process(frame, refined, 1.0F / 30.0F, 0.85F, 0.55F);
        const double gradeMs = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - gradeStarted)
                                   .count();
        if (i >= warmup) {
            refineTimes.push_back(refineMs);
            gradeTimes.push_back(gradeMs);
        }
    }
    print("mask refine", summarize(refineTimes));
    print("video grade", summarize(gradeTimes));
    std::cout << "last breakdown: analysis=" << enhancer.lastAnalysisMs()
              << " ms tone=" << enhancer.lastToneMs()
              << " ms sharpen=" << enhancer.lastSharpenMs()
              << " ms backdrop=" << enhancer.lastBackdropMs()
              << " ms composite=" << enhancer.lastCompositeMs() << " ms\n";
    std::cout << "1280x720 CPU reference, 240 displayed frames; frame clone excluded from grade time.\n";
    return 0;
}
