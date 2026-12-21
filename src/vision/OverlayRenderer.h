#pragma once

#include "gesture/GestureTypes.h"
#include "vision/Types.h"

#include <opencv2/core.hpp>

namespace aether {

void drawOverlay(cv::Mat& bgrImage, const FrameAnalysis& analysis,
                 const FrameMetrics& metrics,
                 const gesture::GestureSnapshot* gesture = nullptr,
                 bool drawStatusBanner = true);

}  // namespace aether
