#pragma once

#include "gesture/GestureTypes.h"

namespace aether::gesture {

float rawPalmWidthPx(const HandLandmarks& hand);
cv::Point2f rawPalmCenterPx(const HandLandmarks& hand);

HandFeatures extractHandFeatures(const HandLandmarks& hand,
                                 float normalizedPalmWidthPx);

HandPosture classifyHandPosture(const HandFeatures& features,
                                HandPosture previouslyConfirmed,
                                const GestureConfig& config = {});

}  // namespace aether::gesture
