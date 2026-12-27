#pragma once

#include <opencv2/core.hpp>

#include <cstdint>

namespace aether::app {

// Owns the privacy boundary of one screenshot-enabled interval. A frame is
// eligible only when captured after that interval became active.
class ScreenshotSession {
public:
    void begin(double eligibleFromSec);
    void end();

    bool enabled() const { return enabled_; }
    bool accepts(double capturedAtSec) const;
    bool consider(const cv::Mat& frame, int handCount, double capturedAtSec);

    bool hasBest() const { return !bestImage_.empty(); }
    const cv::Mat& bestImage() const { return bestImage_; }
    int bestHandCount() const { return bestHandCount_; }
    std::uint64_t generation() const { return generation_; }

private:
    bool enabled_ = false;
    double eligibleFromSec_ = 0.0;
    int bestHandCount_ = -1;
    cv::Mat bestImage_;
    std::uint64_t generation_ = 0;
};

}  // namespace aether::app
