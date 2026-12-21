#include "vision/PersonSegmenter.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testMissingModelFailsSoftly() {
    aether::PersonSegmenter segmenter;
    require(!segmenter.load("assets/models/does-not-exist.onnx"),
            "missing segmentation model should not report ready");
    require(!segmenter.error().empty(), "missing model should expose a diagnostic");
    double milliseconds = 123.0;
    const cv::Mat mask = segmenter.estimate(cv::Mat::zeros(64, 64, CV_8UC3), &milliseconds);
    require(mask.empty() && milliseconds == 0.0, "unavailable segmenter should fail soft");
}

void testBundledModelProducesStableSoftMatte() {
    const std::filesystem::path assets = AETHER_DEFAULT_ASSETS_DIR;
    aether::PersonSegmenter segmenter;
    require(segmenter.load((assets / "models" / "selfie_segmentation_landscape.onnx").string()),
            "bundled selfie segmentation model failed to load: " + segmenter.error());
    const cv::Mat image = cv::imread(
        (assets / "testdata" / "victory.jpg").string(), cv::IMREAD_COLOR);
    require(!image.empty(), "segmentation fixture image is missing");

    double firstMs = 0.0;
    const cv::Mat first = segmenter.estimate(image, &firstMs);
    require(first.size() == image.size() && first.type() == CV_32FC1,
            "segmenter returned the wrong matte shape or type");
    require(firstMs > 0.0 && firstMs < 500.0,
            "segmentation inference timing is outside the expected range");
    require(segmenter.lastCoverage() > 0.10F && segmenter.lastCoverage() < 0.90F,
            "segmentation coverage is implausible for the fixture person");

    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(first, &minValue, &maxValue);
    require(minValue >= 0.0 && maxValue <= 1.0 && maxValue > 0.5,
            "segmentation matte values are not normalized");

    const cv::Mat second = segmenter.estimate(image);
    require(second.size() == first.size() && cv::norm(second - first, cv::NORM_INF) < 0.02,
            "temporal matte smoothing is unstable on an identical frame");
    segmenter.reset();
    require(segmenter.lastCoverage() == 0.0F, "reset did not clear temporal matte state");
}

}  // namespace

int main() {
    try {
        testMissingModelFailsSoftly();
        testBundledModelProducesStableSoftMatte();
        std::cout << "Person segmenter tests passed: bundled model, soft matte bounds, "
                     "coverage and temporal stability.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Person segmenter test failed: " << exception.what() << '\n';
        return 1;
    }
}
