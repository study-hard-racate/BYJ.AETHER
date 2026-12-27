#include "app/ScreenshotSession.h"

#include <cmath>

namespace aether::app {

void ScreenshotSession::begin(double eligibleFromSec) {
    enabled_ = true;
    eligibleFromSec_ = std::isfinite(eligibleFromSec) ? eligibleFromSec : 0.0;
    bestHandCount_ = -1;
    bestImage_.release();
    ++generation_;
}

void ScreenshotSession::end() {
    enabled_ = false;
    bestHandCount_ = -1;
    bestImage_.release();
}

bool ScreenshotSession::accepts(double capturedAtSec) const {
    return enabled_ && std::isfinite(capturedAtSec) &&
           capturedAtSec + 1.0e-9 >= eligibleFromSec_;
}

bool ScreenshotSession::consider(const cv::Mat& frame, int handCount,
                                 double capturedAtSec) {
    if (frame.empty() || handCount < 0 || !accepts(capturedAtSec)) {
        return false;
    }
    if (bestHandCount_ >= 0 && handCount <= bestHandCount_) {
        return false;
    }
    bestHandCount_ = handCount;
    bestImage_ = frame.clone();
    return true;
}

}  // namespace aether::app
