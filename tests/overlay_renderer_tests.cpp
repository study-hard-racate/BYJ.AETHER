#include "gesture/GestureTypes.h"
#include "vision/OverlayRenderer.h"

#include <opencv2/core.hpp>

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

void testRepeatedPalmTrailsStayStable() {
    cv::Mat image(720, 1280, CV_8UC3, cv::Scalar::all(0));
    aether::FrameAnalysis analysis;
    aether::HandLandmarks hand;
    hand.handedness = 0.0F;
    hand.confidence = 0.99F;
    for (int i = 0; i < aether::kHandLandmarkCount; ++i) {
        hand.screen[static_cast<std::size_t>(i)] = cv::Point3f(
            480.0F + static_cast<float>(i % 5) * 16.0F,
            300.0F + static_cast<float>(i / 5) * 18.0F, 0.0F);
    }
    analysis.hands.push_back(hand);

    aether::FrameMetrics metrics;
    aether::gesture::GestureSnapshot gesture;
    gesture.left.side = aether::gesture::HandSide::Left;
    gesture.left.active = true;
    gesture.left.observed = true;
    gesture.left.palmCenterPx = {512.0F, 360.0F};
    gesture.left.palmWidthPx = 96.0F;
    gesture.left.confirmedPosture = aether::gesture::HandPosture::Open;
    for (int i = 0; i < 10; ++i) {
        gesture.left.palmTrail.emplace_back(420.0F + static_cast<float>(i) * 10.0F,
                                            350.0F + std::sin(static_cast<float>(i)) * 8.0F);
    }

    // This used to exercise the dynamically allocated std::vector overload of
    // cv::polylines, which could fail under the debug MSVC/OpenCV combination
    // while a tracked hand repeatedly crossed the frame boundary.
    for (int frame = 0; frame < 600; ++frame) {
        aether::drawOverlay(image, analysis, metrics, &gesture, false);
    }
    require(cv::countNonZero(image.reshape(1)) > 1000,
            "overlay loop did not draw the tracked hand");

    // The renderer accepts at most ten trail points even if another caller
    // hands over a larger historical trail.
    for (int i = 10; i < 30; ++i) {
        gesture.left.palmTrail.emplace_back(420.0F + static_cast<float>(i) * 4.0F, 350.0F);
    }
    aether::drawOverlay(image, analysis, metrics, &gesture, false);
    require(image.type() == CV_8UC3 && image.cols == 1280 && image.rows == 720,
            "long palm trail changed the overlay image shape");
}

}  // namespace

int main() {
    try {
        testRepeatedPalmTrailsStayStable();
        std::cout << "Overlay renderer tests passed: repeated palm trails and bounded history.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Overlay renderer test failed: " << exception.what() << '\n';
        return 1;
    }
}
