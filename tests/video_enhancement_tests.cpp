#include "vision/MaskRefiner.h"
#include "vision/VideoEnhancer.h"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct SyntheticBacklight {
    cv::Mat frame;
    cv::Mat alpha;
};

SyntheticBacklight makeBacklitPerson() {
    SyntheticBacklight sample;
    sample.frame.create(180, 320, CV_8UC3);
    sample.frame.setTo(cv::Vec3b(25, 29, 34));
    // Bright window on the right; a correct grade protects, rather than
    // blooms or further whitens it.
    cv::rectangle(sample.frame, cv::Rect(218, 24, 78, 104), cv::Vec3b(242, 246, 248), cv::FILLED);
    // Underexposed skin-tone region in front of the window.
    cv::ellipse(sample.frame, cv::Point(132, 98), cv::Size(43, 58), 0.0, 0.0, 360.0,
                cv::Vec3b(78, 93, 112), cv::FILLED, cv::LINE_AA);
    sample.alpha = cv::Mat::zeros(sample.frame.size(), CV_32FC1);
    cv::ellipse(sample.alpha, cv::Point(132, 98), cv::Size(45, 60), 0.0, 0.0, 360.0,
                cv::Scalar(1.0), cv::FILLED, cv::LINE_AA);
    return sample;
}

double subjectMean(const cv::Mat& frame, const cv::Mat& alpha) {
    double sum = 0.0;
    int count = 0;
    for (int y = 0; y < frame.rows; ++y) {
        const cv::Vec3b* row = frame.ptr<cv::Vec3b>(y);
        const float* mask = alpha.ptr<float>(y);
        for (int x = 0; x < frame.cols; ++x) {
            if (mask[x] < 0.8F) {
                continue;
            }
            sum += 0.114 * row[x][0] + 0.587 * row[x][1] + 0.299 * row[x][2];
            ++count;
        }
    }
    return count > 0 ? sum / count : 0.0;
}

double totalDifference(const cv::Mat& lhs, const cv::Mat& rhs) {
    cv::Mat difference;
    cv::absdiff(lhs, rhs, difference);
    const cv::Scalar sum = cv::sum(difference);
    return sum[0] + sum[1] + sum[2];
}

void testMaskRefinerKeepsSoftPersonMatte() {
    const SyntheticBacklight sample = makeBacklitPerson();
    aether::vision::MaskRefiner refiner;
    cv::Mat refined;
    for (int i = 0; i < 12; ++i) {
        refined = refiner.refine(sample.frame, sample.alpha);
    }
    require(!refined.empty() && refined.type() == CV_32FC1 && refined.size() == sample.frame.size(),
            "mask refiner did not preserve size/type");
    require(refined.at<float>(98, 132) > 0.88F,
            "mask refiner eroded an opaque person interior");
    require(refined.at<float>(8, 8) < 0.08F,
            "mask refiner leaked person alpha into empty background");
    double minimum = 1.0;
    double maximum = 0.0;
    for (int y = 0; y < refined.rows; ++y) {
        const float* row = refined.ptr<float>(y);
        for (int x = 0; x < refined.cols; ++x) {
            minimum = std::min(minimum, static_cast<double>(row[x]));
            maximum = std::max(maximum, static_cast<double>(row[x]));
        }
    }
    require(minimum >= -1.0e-5 && maximum <= 1.00001 && std::isfinite(minimum) && std::isfinite(maximum),
            "mask refiner output escaped the normalized alpha range");
}

void testBacklitGradeAndZeroIdentity() {
    const SyntheticBacklight sample = makeBacklitPerson();
    const double before = subjectMean(sample.frame, sample.alpha);
    cv::Mat unchanged = sample.frame.clone();
    aether::vision::VideoEnhancer disabled;
    disabled.process(unchanged, sample.alpha, static_cast<float>(1.0 / 30.0), 0.0F, 0.0F);
    require(totalDifference(sample.frame, unchanged) == 0.0,
            "zero video-grade strength changed source pixels");

    aether::vision::VideoEnhancer enhancer;
    cv::Mat graded;
    double largestFrameJump = 0.0;
    double previous = 0.0;
    for (int i = 0; i < 24; ++i) {
        graded = sample.frame.clone();
        enhancer.process(graded, sample.alpha, 1.0F / 30.0F, 0.9F, 0.55F);
        const double current = subjectMean(graded, sample.alpha);
        if (i > 0) {
            largestFrameJump = std::max(largestFrameJump, std::abs(current - previous));
        }
        previous = current;
    }
    const double after = subjectMean(graded, sample.alpha);
    require(after > before * 1.10, "backlit subject was not lifted enough");
    require(enhancer.currentExposureEv() > 0.10F && enhancer.currentExposureEv() < 0.90F,
            "exposure correction escaped its safe range");
    require(enhancer.lastHighlightRatio() < 0.025F,
            "skin-protected grade clipped the subject into white");
    require(largestFrameJump < 2.0, "time smoothing produced a visible exposure jump");
    require(totalDifference(sample.frame, graded) > 1000.0,
            "video grade had no visible effect on a backlit frame");
    double beforeWindow = 0.0;
    double afterWindow = 0.0;
    for (int y = 28; y < 120; ++y) {
        const cv::Vec3b* oldRow = sample.frame.ptr<cv::Vec3b>(y);
        const cv::Vec3b* newRow = graded.ptr<cv::Vec3b>(y);
        for (int x = 224; x < 288; ++x) {
            beforeWindow += oldRow[x][0] + oldRow[x][1] + oldRow[x][2];
            afterWindow += newRow[x][0] + newRow[x][1] + newRow[x][2];
        }
    }
    require(afterWindow <= beforeWindow * 1.025,
            "bright window was pushed further into clipping");
}

}  // namespace

int main() {
    try {
        testMaskRefinerKeepsSoftPersonMatte();
        testBacklitGradeAndZeroIdentity();
        std::cout << "Video enhancement tests passed: edge-refined matte, zero-strength identity, "
                     "backlight lift, highlight protection and temporal stability.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Video enhancement test failed: " << exception.what() << '\n';
        return 1;
    }
}
