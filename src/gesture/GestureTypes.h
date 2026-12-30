#pragma once

#include "vision/Types.h"

#include <opencv2/core.hpp>

#include <array>
#include <string>
#include <vector>

namespace aether::gesture {

enum class HandSide {
    Left,
    Right,
};

enum class HandPosture {
    Unknown,
    Neutral,
    Open,
    Fist,
    Pinch,
};

enum class ReleaseIntent {
    None,
    Explode,
    Launch,
};

enum class InteractionMode {
    WaitingForUnlock,
    Idle,
    RightGathering,
    Frozen,
};

enum class GestureGuidance {
    None,
    NeedBothHands,
    RelaxBothHands,
    RelaxLeftHand,
    RelaxRightHand,
    HandsTooClose,
    HoldNeutral,
    ConfirmGather,
    Gathering,
    FrozenRestore,
};

struct GestureGuidanceState {
    GestureGuidance type = GestureGuidance::None;
    float progress = 0.0F;
    bool missingLeft = false;
    bool missingRight = false;
};

enum class GestureEventType {
    Unlocked,
    RightGatherStarted,
    RightReleaseExplode,
    RightReleaseLaunch,
    LeftFreeze,
    LeftUnfreeze,
    LeftPinchStarted,
    LeftPinchEnded,
    RightPinchStarted,
    RightPinchEnded,
    // Index fingertip traced a closed loop; spawns a vortex / star ring.
    CircleSwept,
};

// Why the circle gesture is (not) firing right now. Diagnostic only.
enum class CircleBlock {
    None = 0,
    MissingHands,
    TooShort,
    Radius,
    Shape,
    Sweep,
    Gathering,
    Cooldown,
};

// Live circle-gesture diagnostics so the overlay can show progress and the gate
// that is blocking a real fingertip loop.
struct CircleState {
    bool candidate = false;
    float turns = 0.0F;
    float progress = 0.0F;
    int direction = 1;
    CircleBlock block = CircleBlock::None;
};

struct GestureConfig {
    int palmWidthHistory = 7;
    double neutralUnlockDurationSec = 0.25;
    double unlockMaxSampleGapSec = 0.10;
    double neutralSeparationPalmWidths = 1.0;
    double fistHoldSec = 0.18;
    double openHoldSec = 0.18;
    double pinchHoldSec = 0.12;
    double neutralHoldSec = 0.12;
    double unknownHoldSec = 0.16;
    double lossHoldSec = 0.30;
    double motionWindowSec = 0.12;
    double motionFallbackSpanSec = 0.15;
    double launchSpeedPalmWidthsPerSec = 3.0;
    double launchNetDisplacementPalmWidths = 0.30;
    double launchStraightness = 0.7;
    float flingSensitivity = 1.0F;

    // Circle gesture: a real fingertip loop takes 0.6-1.2 s, so the window has to
    // cover a full lap plus the closing arc. Shape gates reject swipes/tremor.
    double circleWindowSec = 1.35;
    double circleMinTurns = 0.75;
    double circleMaxTurns = 3.00;
    double circleMinRadiusPalmWidths = 0.20;
    double circleMaxRadiusVariation = 0.55;
    double circleCooldownSec = 1.30;
    int circleMinSamples = 10;

    // Single-hand operation. Off by default so two-hand behaviour is unchanged.
    bool oneHandMode = false;

    // Personal calibration nudges these feature boundaries while the finger
    // count / straightness structure stays fixed. Defaults match the original
    // hand-authored classifier.
    float openMeanTipToPalmRatioMin = 0.98F;
    float openThumbTipToPalmRatioMin = 0.55F;
    float fistMeanTipToPalmRatioMax = 0.68F;
    float fistThumbTipToPalmRatioMax = 0.92F;
    float pinchEnterRatio = 0.30F;
    float pinchExitRatio = 0.45F;
    float pinchIndexTipToPalmRatioMin = 0.65F;
    float pinchThumbTipToPalmRatioMin = 0.45F;
};

struct HandFeatures {
    cv::Point2f palmCenterPx{};
    float palmWidthPx = 0.0F;
    std::array<float, 4> fingerStraightness{};       // index, middle, ring, pinky
    std::array<float, 4> fingerTipToPalmRatio{};
    float indexTipToPalmRatio = 0.0F;
    float thumbTipToPalmRatio = 0.0F;
    float pinchDistanceRatio = 0.0F;
    int extendedFingerCount = 0;
    int curledFingerCount = 0;
    int otherExtendedFingerCount = 0;
    float meanTipToPalmRatio = 0.0F;
};

struct MotionWindow {
    bool valid = false;
    double durationSec = 0.0;
    float pathLengthPalmWidths = 0.0F;
    float netDisplacementPalmWidths = 0.0F;
    float averageSpeedPalmWidthsPerSec = 0.0F;
    float straightness = 0.0F;
    cv::Point2f directionPxPerSec{};
};

struct HandSnapshot {
    HandSide side = HandSide::Left;
    bool observed = false;
    bool active = false;
    bool recentlyLost = false;
    cv::Point2f palmCenterPx{};
    cv::Point2f pinchPointPx{};
    float palmWidthPx = 0.0F;
    HandPosture rawPosture = HandPosture::Unknown;
    HandPosture candidatePosture = HandPosture::Unknown;
    HandPosture confirmedPosture = HandPosture::Unknown;
    float postureChangeProgress = 0.0F;
    HandFeatures features;
    std::vector<cv::Point2f> palmTrail;
};

struct GestureEvent {
    GestureEventType type = GestureEventType::Unlocked;
    double timestampSec = 0.0;
    ReleaseIntent releaseIntent = ReleaseIntent::None;
    MotionWindow motion;
    double confirmationDurationSec = 0.0;
    // CircleSwept payload: completed turns and sweep direction (+1 CCW, -1 CW).
    float circleTurns = 0.0F;
    int circleDirection = 1;
};

struct GestureSnapshot {
    bool unlocked = false;
    float unlockProgress = 0.0F;
    InteractionMode mode = InteractionMode::WaitingForUnlock;
    HandSnapshot left;
    HandSnapshot right;
    GestureGuidanceState guidance;
    CircleState circle;
    std::vector<GestureEvent> events;
};

const char* toString(HandPosture posture);
const char* toString(InteractionMode mode);
const char* toString(GestureEventType type);
// Short diagnostics label for the circle gesture gate that is currently blocking.
const char* toString(CircleBlock block);
const char* toString(ReleaseIntent intent);
const char* toString(GestureGuidance guidance);

}  // namespace aether::gesture
