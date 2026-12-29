#include "vision/OverlayRenderer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace aether {
namespace {

constexpr std::array<std::pair<int, int>, 21> kHandConnections{{
    {0, 1}, {1, 2}, {2, 3}, {3, 4},
    {0, 5}, {5, 6}, {6, 7}, {7, 8},
    {5, 9}, {9, 10}, {10, 11}, {11, 12},
    {9, 13}, {13, 14}, {14, 15}, {15, 16},
    {13, 17}, {17, 18}, {18, 19}, {19, 20},
    {0, 17},
}};

cv::Point toPoint(const cv::Point3f& point) {
    return cv::Point(static_cast<int>(std::lround(point.x)),
                     static_cast<int>(std::lround(point.y)));
}

gesture::HandPosture displayPosture(const gesture::HandSnapshot& snapshot) {
    return snapshot.confirmedPosture != gesture::HandPosture::Unknown
               ? snapshot.confirmedPosture
               : snapshot.rawPosture;
}

const gesture::HandSnapshot* gestureForHand(
    const gesture::GestureSnapshot* gesture, const HandLandmarks& hand) {
    if (gesture == nullptr) {
        return nullptr;
    }
    return hand.handedness >= 0.5F ? &gesture->right : &gesture->left;
}

void drawPalmTracker(cv::Mat& image, const gesture::HandSnapshot& snapshot,
                     const gesture::GestureGuidanceState& guidance,
                     int lineThickness, double fontScale) {
    if (!snapshot.active || snapshot.palmTrail.empty()) {
        return;
    }
    const cv::Scalar color = snapshot.side == gesture::HandSide::Left
                                 ? cv::Scalar(255, 205, 70)
                                 : cv::Scalar(255, 140, 75);
    const std::size_t trailCount = std::min<std::size_t>(snapshot.palmTrail.size(), 10);
    if (trailCount >= 2) {
        // Fixed-size stack storage avoids constructing a std::vector from the
        // snapshot on every frame and keeps the debug MSVC/OpenCV combination
        // stable while the tracked hand repeatedly enters and leaves view.
        std::array<cv::Point, 10> trail{};
        for (std::size_t i = 0; i < trailCount; ++i) {
            const cv::Point2f& point = snapshot.palmTrail[i];
            trail[i] = cv::Point(static_cast<int>(std::lround(point.x)),
                                 static_cast<int>(std::lround(point.y)));
        }
        const int pointCounts[] = {static_cast<int>(trailCount)};
        const cv::Point* polylines[] = {trail.data()};
        cv::polylines(image, polylines, pointCounts, 1, false, color,
                      std::max(1, lineThickness - 1), cv::LINE_AA);
    }

    const cv::Point center(static_cast<int>(std::lround(snapshot.palmCenterPx.x)),
                           static_cast<int>(std::lround(snapshot.palmCenterPx.y)));
    cv::circle(image, center, lineThickness + 6, cv::Scalar(20, 30, 45),
               lineThickness + 2, cv::LINE_AA);
    cv::circle(image, center, lineThickness + 6, color, lineThickness, cv::LINE_AA);

    if (snapshot.candidatePosture != snapshot.confirmedPosture &&
        snapshot.candidatePosture != gesture::HandPosture::Unknown) {
        const double endAngle = -90.0 + 360.0 * snapshot.postureChangeProgress;
        cv::ellipse(image, center, cv::Size(lineThickness + 14, lineThickness + 14),
                    0.0, -90.0, endAngle, cv::Scalar(255, 245, 150),
                    lineThickness, cv::LINE_AA);
    }
    const bool isControlHand = snapshot.side == gesture::HandSide::Right;
    if (isControlHand &&
        (guidance.type == gesture::GestureGuidance::ConfirmGather ||
         guidance.type == gesture::GestureGuidance::Gathering)) {
        const std::string text = guidance.type == gesture::GestureGuidance::ConfirmGather
                                     ? cv::format("FIST CONFIRM %.0f%%",
                                                  std::clamp(guidance.progress, 0.0F, 1.0F) * 100.0F)
                                     : cv::format("CHARGING %.0f%%",
                                                  std::clamp(guidance.progress, 0.0F, 1.0F) * 100.0F);
        const cv::Point textPoint(std::clamp(center.x - 72, 8, std::max(8, image.cols - 210)),
                                  std::clamp(center.y + lineThickness + 28, 28,
                                             std::max(28, image.rows - 8)));
        cv::putText(image, text, textPoint, cv::FONT_HERSHEY_SIMPLEX, fontScale * 0.95,
                    cv::Scalar(20, 24, 34), lineThickness + 3, cv::LINE_AA);
        cv::putText(image, text, textPoint, cv::FONT_HERSHEY_SIMPLEX, fontScale * 0.95,
                    cv::Scalar(150, 245, 255), lineThickness, cv::LINE_AA);
    }
}

// Diagnostics-only line for the two-palm bridge. It appears solely while the user
// is plausibly attempting the pose (both palms usable, near, or already bridged),
// so the default picture is untouched.
void drawPrayerHint(cv::Mat& bgrImage, const gesture::PrayerState& prayer,
                    int lineThickness, double fontScale) {
    const bool near = prayer.bothHands && prayer.gapPalmWidths <= 1.35F;
    if (!prayer.active && !prayer.candidate && !near) {
        return;
    }
    std::string text;
    cv::Scalar color(255, 235, 120);
    if (prayer.active) {
        text = cv::format("PRAYER BRIDGE %.0f%% | gap %.2f palm",
                          prayer.compression * 100.0F, prayer.gapPalmWidths);
        color = cv::Scalar(130, 255, 190);
    } else if (prayer.candidate) {
        text = cv::format("HOLD PALMS TOGETHER %.0f%%", prayer.holdProgress * 100.0F);
    } else {
        text = cv::format("PRAYER: %s | gap %.2f palm",
                          gesture::toString(prayer.block), prayer.gapPalmWidths);
        color = cv::Scalar(150, 210, 255);
    }
    const cv::Point origin(14, std::max(46, bgrImage.rows - 44));
    const cv::Size bounds = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX,
                                            fontScale * 1.05, lineThickness + 3, nullptr);
    const cv::Rect shade(8, origin.y - bounds.height - 8,
                         std::min(bgrImage.cols - 16, bounds.width + 20), bounds.height + 15);
    if (shade.width > 0 && shade.height > 0 && shade.br().y < bgrImage.rows) {
        cv::rectangle(bgrImage, shade, cv::Scalar(10, 18, 28), cv::FILLED);
    }
    cv::putText(bgrImage, text, origin, cv::FONT_HERSHEY_SIMPLEX, fontScale * 1.05,
                color, lineThickness, cv::LINE_AA);
}

// Diagnostics-only line for the circle gesture. Shown once a plausible loop is
// in progress or when a mode gate blocks it, so an idle hand stays silent.
void drawCircleHint(cv::Mat& bgrImage, const gesture::CircleState& circle,
                    int lineThickness, double fontScale) {
    const bool actionable = circle.block == gesture::CircleBlock::Gathering ||
                            circle.block == gesture::CircleBlock::Cooldown ||
                            circle.block == gesture::CircleBlock::Prayer;
    if (!circle.candidate && !actionable) {
        return;
    }
    std::string text;
    cv::Scalar color(255, 235, 120);
    if (circle.block == gesture::CircleBlock::None) {
        text = cv::format("CIRCLE RING %.1f turns", circle.turns);
        color = cv::Scalar(130, 255, 190);
    } else if (actionable) {
        text = cv::format("CIRCLE: %s", gesture::toString(circle.block));
        color = cv::Scalar(150, 210, 255);
    } else {
        text = cv::format("CIRCLE %.0f%% | %.1f turns", circle.progress * 100.0F, circle.turns);
    }
    const cv::Point origin(14, std::max(20, bgrImage.rows - 72));
    const cv::Size bounds = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX,
                                            fontScale * 1.05, lineThickness + 3, nullptr);
    const cv::Rect shade(8, origin.y - bounds.height - 8,
                         std::min(bgrImage.cols - 16, bounds.width + 20), bounds.height + 15);
    if (shade.width > 0 && shade.height > 0 && shade.br().y < bgrImage.rows) {
        cv::rectangle(bgrImage, shade, cv::Scalar(10, 18, 28), cv::FILLED);
    }
    cv::putText(bgrImage, text, origin, cv::FONT_HERSHEY_SIMPLEX, fontScale * 1.05,
                color, lineThickness, cv::LINE_AA);
}

void drawGuidance(const cv::Mat& image, cv::Mat& bgrImage,
                  const gesture::GestureGuidanceState& guidance,
                  int lineThickness, double fontScale) {    std::string text;
    switch (guidance.type) {
        case gesture::GestureGuidance::NeedBothHands:
            text = !guidance.missingLeft && guidance.missingRight
                       ? "SHOW RIGHT HAND - BOTH HANDS RELAXED"
                       : guidance.missingLeft && !guidance.missingRight
                             ? "SHOW LEFT HAND - BOTH HANDS RELAXED"
                             : "SHOW BOTH HANDS - RELAXED AND APART";
            break;
        case gesture::GestureGuidance::RelaxBothHands: text = "RELAX BOTH HANDS"; break;
        case gesture::GestureGuidance::RelaxLeftHand: text = "RELAX LEFT HAND"; break;
        case gesture::GestureGuidance::RelaxRightHand: text = "RELAX RIGHT HAND"; break;
        case gesture::GestureGuidance::HandsTooClose: text = "MOVE HANDS APART"; break;
        case gesture::GestureGuidance::HoldNeutral:
            text = cv::format("HOLD RELAXED %.0f%%", guidance.progress * 100.0F);
            break;
        case gesture::GestureGuidance::FrozenRestore:
            text = "CONTROL HAND: FIST TO RESUME";
            break;
        default: return;
    }
    const cv::Point origin(14, std::max(28, bgrImage.rows - 18));
    const cv::Size bounds = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX,
                                            fontScale * 1.05, lineThickness + 3, nullptr);
    const cv::Rect shade(8, origin.y - bounds.height - 8,
                         std::min(image.cols - 16, bounds.width + 20), bounds.height + 15);
    if (shade.width > 0 && shade.height > 0) {
        cv::rectangle(bgrImage, shade, cv::Scalar(10, 18, 28), cv::FILLED);
    }
    cv::putText(bgrImage, text, origin, cv::FONT_HERSHEY_SIMPLEX, fontScale * 1.05,
                cv::Scalar(255, 235, 120), lineThickness, cv::LINE_AA);
}

}  // namespace

void drawOverlay(cv::Mat& bgrImage, const FrameAnalysis& analysis,
                 const FrameMetrics& metrics,
                 const gesture::GestureSnapshot* gesture,
                 bool drawStatusBanner) {
    if (bgrImage.empty()) {
        return;
    }

    const int width = bgrImage.cols;
    const int height = bgrImage.rows;
    const int lineThickness = std::max(2, width / 640);
    const double fontScale = std::max(0.45, width / 1800.0);

    for (const PalmDetection& palm : analysis.palms) {
        cv::rectangle(bgrImage, cv::Point(static_cast<int>(palm.box.x),
                                          static_cast<int>(palm.box.y)),
                      cv::Point(static_cast<int>(palm.box.x + palm.box.width),
                                static_cast<int>(palm.box.y + palm.box.height)),
                      cv::Scalar(0, 210, 255), lineThickness, cv::LINE_AA);
    }

    for (const HandLandmarks& hand : analysis.hands) {
        for (const auto& [from, to] : kHandConnections) {
            cv::line(bgrImage, toPoint(hand.screen[from]), toPoint(hand.screen[to]),
                     cv::Scalar(255, 190, 70), lineThickness, cv::LINE_AA);
        }
        for (int i = 0; i < kHandLandmarkCount; ++i) {
            const cv::Point point = toPoint(hand.screen[i]);
            cv::circle(bgrImage, point, lineThickness + 2, cv::Scalar(255, 245, 200),
                       cv::FILLED, cv::LINE_AA);
            cv::circle(bgrImage, point, lineThickness + 4, cv::Scalar(255, 140, 30),
                       1, cv::LINE_AA);
        }

        const cv::Point labelAnchor = toPoint(hand.screen[0]);
        const cv::Point labelPoint(std::clamp(labelAnchor.x - 35, 8, std::max(8, width - 150)),
                                   std::clamp(labelAnchor.y + 28, 28, std::max(28, height - 8)));
        const gesture::HandSnapshot* handGesture = gestureForHand(gesture, hand);
        const std::string posture = drawStatusBanner && handGesture != nullptr
                                        ? gesture::toString(displayPosture(*handGesture))
                                        : "";
        const std::string label = std::string(hand.handednessLabel()) + " " +
                                  (posture.empty() ? "" : posture + " ") +
                                  cv::format("%.2f", hand.confidence);
        cv::putText(bgrImage, label, labelPoint, cv::FONT_HERSHEY_SIMPLEX,
                    fontScale * 1.15, cv::Scalar(0, 0, 0), lineThickness + 3, cv::LINE_AA);
        cv::putText(bgrImage, label, labelPoint, cv::FONT_HERSHEY_SIMPLEX,
                    fontScale * 1.15, cv::Scalar(255, 235, 110), lineThickness, cv::LINE_AA);
    }

    if (gesture != nullptr) {
        drawPalmTracker(bgrImage, gesture->left, gesture->guidance,
                        lineThickness, fontScale);
        drawPalmTracker(bgrImage, gesture->right, gesture->guidance,
                        lineThickness, fontScale);
        drawGuidance(bgrImage, bgrImage, gesture->guidance, lineThickness, fontScale);
        drawCircleHint(bgrImage, gesture->circle, lineThickness, fontScale);
        drawPrayerHint(bgrImage, gesture->prayer, lineThickness, fontScale);
    }

    if (!drawStatusBanner) {
        return;
    }

    const std::string palmTiming = !metrics.inferenceEnabled
                                       ? std::string("off")
                                       : metrics.palmDetectionRan
                                             ? cv::format("%.1f ms", metrics.palmMs)
                                             : cv::format("reuse %d (%s)", metrics.palmsReused,
                                                          metrics.trackingFallback ? "fallback" : "tracked");
    const std::string topLine = "pipeline " +
        cv::format("%.1f fps | palm %s | hands %.1f ms", metrics.pipelineFps,
                   palmTiming.c_str(),
                   metrics.inferenceEnabled ? metrics.handMs : 0.0);
    const std::string modelLine = metrics.inferenceEnabled
        ? cv::format("palms %d | hands %d/21 | %s preview",
                     static_cast<int>(analysis.palms.size()),
                     static_cast<int>(analysis.hands.size()),
                     metrics.mirrored ? "mirrored" : "direct")
        : std::string(metrics.mirrored ? "inference disabled | mirrored preview"
                                       : "inference disabled | direct preview");

    std::string stateLine;
    if (gesture == nullptr) {
        stateLine = "gesture state unavailable";
    } else if (!gesture->unlocked) {
        stateLine = cv::format("unlock %.0f%% | show relaxed neutral hands 250 ms",
                               gesture->unlockProgress * 100.0F);
    } else {
        stateLine = cv::format("state %s | L %s | R %s",
                               gesture::toString(gesture->mode),
                               gesture::toString(displayPosture(gesture->left)),
                               gesture::toString(displayPosture(gesture->right)));
    }

    const int bannerHeight = std::max(84, static_cast<int>(92 * fontScale / 0.65));
    const cv::Rect banner(0, 0, width, std::min(height, bannerHeight));
    cv::Mat shade = bgrImage(banner);
    shade = shade * 0.45;

    const cv::Point textOrigin(14, static_cast<int>(22 * fontScale / 0.55));
    cv::putText(bgrImage, topLine, textOrigin, cv::FONT_HERSHEY_SIMPLEX,
                fontScale, cv::Scalar(240, 245, 245), 1, cv::LINE_AA);
    cv::putText(bgrImage, modelLine,
                cv::Point(textOrigin.x, textOrigin.y + static_cast<int>(27 * fontScale / 0.55)),
                cv::FONT_HERSHEY_SIMPLEX, fontScale,
                analysis.hands.empty() ? cv::Scalar(180, 190, 220) : cv::Scalar(255, 220, 100),
                1, cv::LINE_AA);
    cv::putText(bgrImage, stateLine,
                cv::Point(textOrigin.x, textOrigin.y + static_cast<int>(54 * fontScale / 0.55)),
                cv::FONT_HERSHEY_SIMPLEX, fontScale,
                gesture != nullptr && gesture->unlocked ? cv::Scalar(130, 255, 190)
                                                         : cv::Scalar(210, 220, 245),
                1, cv::LINE_AA);
}

}  // namespace aether
