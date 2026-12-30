#include "gesture/HandPosture.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace aether::gesture {
namespace {

float distance2d(const cv::Point3f& a, const cv::Point3f& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

float distance2d(const cv::Point3f& a, const cv::Point2f& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

std::array<std::size_t, 5> palmIndices() {
    return {0, 5, 9, 13, 17};
}

}  // namespace

const char* toString(HandPosture posture) {
    switch (posture) {
        case HandPosture::Neutral: return "neutral";
        case HandPosture::Open: return "open";
        case HandPosture::Fist: return "fist";
        case HandPosture::Pinch: return "pinch";
        case HandPosture::Unknown: default: return "unknown";
    }
}

const char* toString(InteractionMode mode) {
    switch (mode) {
        case InteractionMode::Idle: return "idle";
        case InteractionMode::RightGathering: return "right_gathering";
        case InteractionMode::Frozen: return "frozen";
        case InteractionMode::WaitingForUnlock: default: return "waiting_for_unlock";
    }
}

const char* toString(PrayerBlock block) {
    switch (block) {
        case PrayerBlock::MissingHands: return "need both palms";
        case PrayerBlock::Posture: return "open both palms";
        case PrayerBlock::Distance: return "bring palms together";
        case PrayerBlock::Frozen: return "frozen: palms together or fist to resume";
        case PrayerBlock::Gathering: return "release the fist first";
        case PrayerBlock::None: default: return "ok";
    }
}

const char* toString(CircleBlock block) {
    switch (block) {
        case CircleBlock::MissingHands: return "show one hand";
        case CircleBlock::TooShort: return "keep drawing";
        case CircleBlock::Radius: return "draw a bigger loop";
        case CircleBlock::Shape: return "draw a round loop, not a swipe";
        case CircleBlock::Sweep: return "close the loop";
        case CircleBlock::Gathering: return "release the fist first";
        case CircleBlock::Prayer: return "palms are bridging";
        case CircleBlock::Cooldown: return "just did one, wait a moment";
        case CircleBlock::None: default: return "ok";
    }
}

const char* toString(GestureEventType type) {    switch (type) {
        case GestureEventType::Unlocked: return "Unlocked";
        case GestureEventType::RightGatherStarted: return "RightGatherStarted";
        case GestureEventType::RightReleaseExplode: return "RightReleaseExplode";
        case GestureEventType::RightReleaseLaunch: return "RightReleaseLaunch";
        case GestureEventType::LeftFreeze: return "LeftFreeze";
        case GestureEventType::LeftUnfreeze: return "LeftUnfreeze";
        case GestureEventType::LeftPinchStarted: return "LeftPinchStarted";
        case GestureEventType::LeftPinchEnded: return "LeftPinchEnded";
        case GestureEventType::RightPinchStarted: return "RightPinchStarted";
        case GestureEventType::RightPinchEnded: return "RightPinchEnded";
        case GestureEventType::PrayerCompressed: return "PrayerCompressed";
        case GestureEventType::PrayerReleased: return "PrayerReleased";
        case GestureEventType::CircleSwept: return "CircleSwept";
    }
    return "UnknownEvent";
}

const char* toString(ReleaseIntent intent) {
    switch (intent) {
        case ReleaseIntent::Explode: return "explode";
        case ReleaseIntent::Launch: return "launch";
        case ReleaseIntent::None: default: return "none";
    }
}

const char* toString(GestureGuidance guidance) {
    switch (guidance) {
        case GestureGuidance::None: return "none";
        case GestureGuidance::NeedBothHands: return "need_both_hands";
        case GestureGuidance::RelaxBothHands: return "relax_both_hands";
        case GestureGuidance::RelaxLeftHand: return "relax_left_hand";
        case GestureGuidance::RelaxRightHand: return "relax_right_hand";
        case GestureGuidance::HandsTooClose: return "hands_too_close";
        case GestureGuidance::HoldNeutral: return "hold_neutral";
        case GestureGuidance::ConfirmGather: return "confirm_gather";
        case GestureGuidance::Gathering: return "gathering";
        case GestureGuidance::FrozenRestore: return "frozen_restore";
    }
    return "none";
}

float rawPalmWidthPx(const HandLandmarks& hand) {
    return std::max(1.0F, distance2d(hand.screen[5], hand.screen[17]));
}

cv::Point2f rawPalmCenterPx(const HandLandmarks& hand) {
    cv::Point2f center(0.0F, 0.0F);
    const auto indices = palmIndices();
    for (std::size_t index : indices) {
        center.x += hand.screen[index].x;
        center.y += hand.screen[index].y;
    }
    return center * (1.0F / static_cast<float>(indices.size()));
}

HandFeatures extractHandFeatures(const HandLandmarks& hand,
                                 float normalizedPalmWidthPx) {
    HandFeatures features;
    features.palmWidthPx = normalizedPalmWidthPx > 1.0F
                               ? normalizedPalmWidthPx
                               : rawPalmWidthPx(hand);
    features.palmCenterPx = rawPalmCenterPx(hand);

    const float width = features.palmWidthPx;
    static constexpr std::array<int, 4> kMcp{{5, 9, 13, 17}};
    static constexpr std::array<int, 4> kPip{{6, 10, 14, 18}};
    static constexpr std::array<int, 4> kDip{{7, 11, 15, 19}};
    static constexpr std::array<int, 4> kTip{{8, 12, 16, 20}};

    float tipSum = 0.0F;
    for (int finger = 0; finger < 4; ++finger) {
        const int mcp = kMcp[static_cast<std::size_t>(finger)];
        const int pip = kPip[static_cast<std::size_t>(finger)];
        const int dip = kDip[static_cast<std::size_t>(finger)];
        const int tip = kTip[static_cast<std::size_t>(finger)];
        const float chainLength = distance2d(hand.screen[mcp], hand.screen[pip]) +
                                  distance2d(hand.screen[pip], hand.screen[dip]) +
                                  distance2d(hand.screen[dip], hand.screen[tip]);
        const float directLength = distance2d(hand.screen[mcp], hand.screen[tip]);
        const float straightness = directLength / std::max(chainLength, 1.0e-3F);
        const float tipRatio = distance2d(hand.screen[tip], features.palmCenterPx) / width;

        features.fingerStraightness[static_cast<std::size_t>(finger)] = straightness;
        features.fingerTipToPalmRatio[static_cast<std::size_t>(finger)] = tipRatio;
        tipSum += tipRatio;

        // Straight, far fingertips indicate extension. A strongly bent bone chain
        // whose tip is close to the palm indicates curling.
        if (straightness >= 0.80F && tipRatio >= 0.95F) {
            ++features.extendedFingerCount;
            if (finger > 0) {
                ++features.otherExtendedFingerCount;
            }
        }
        if (tipRatio <= 0.78F || (straightness <= 0.72F && tipRatio <= 0.95F)) {
            ++features.curledFingerCount;
        }
    }

    features.meanTipToPalmRatio = tipSum / 4.0F;
    features.indexTipToPalmRatio = features.fingerTipToPalmRatio[0];
    features.thumbTipToPalmRatio = distance2d(hand.screen[4], features.palmCenterPx) / width;
    features.pinchDistanceRatio = distance2d(hand.screen[4], hand.screen[8]) / width;
    return features;
}

HandPosture classifyHandPosture(const HandFeatures& features,
                                HandPosture previouslyConfirmed,
                                const GestureConfig& config) {
    if (features.fingerStraightness[0] <= 0.0F &&
        features.fingerStraightness[1] <= 0.0F) {
        return HandPosture::Unknown;
    }

    const bool open = features.extendedFingerCount >= 3 &&
                      features.meanTipToPalmRatio >= config.openMeanTipToPalmRatioMin &&
                      features.thumbTipToPalmRatio >= config.openThumbTipToPalmRatioMin;

    const bool fist = features.curledFingerCount >= 4 &&
                      features.meanTipToPalmRatio <= config.fistMeanTipToPalmRatioMax &&
                      features.thumbTipToPalmRatio <= config.fistThumbTipToPalmRatioMax;

    const float pinchLimit = previouslyConfirmed == HandPosture::Pinch
                                 ? config.pinchExitRatio
                                 : config.pinchEnterRatio;
    const bool pinch = features.pinchDistanceRatio <= pinchLimit &&
                       features.indexTipToPalmRatio >= config.pinchIndexTipToPalmRatioMin &&
                       features.thumbTipToPalmRatio >= config.pinchThumbTipToPalmRatioMin &&
                       features.otherExtendedFingerCount >= 1;

    if (pinch) {
        return HandPosture::Pinch;
    }
    if (open) {
        return HandPosture::Open;
    }
    if (fist) {
        return HandPosture::Fist;
    }
    // Neutral is a relaxed, slightly curled hand. Fist, open, pinch and strong
    // two-finger gestures were already handled above. Keep the mean tip
    // distance high enough to reject pointing/thumb-only gestures, while
    // accepting all four fingers loosely curled by the same amount.
    const bool relaxedNeutral = features.extendedFingerCount <= 1 &&
                                features.meanTipToPalmRatio >= 0.70F &&
                                features.meanTipToPalmRatio <= 1.08F &&
                                features.thumbTipToPalmRatio >= 0.30F;
    return relaxedNeutral ? HandPosture::Neutral : HandPosture::Unknown;
}

}  // namespace aether::gesture
