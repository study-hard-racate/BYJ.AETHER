#pragma once

#include "gesture/GestureTypes.h"
#include "vision/Types.h"

#include <deque>
#include <vector>

namespace aether::gesture {

enum class RoleSwapResult {
    Unchanged,
    Applied,
    Busy,
};

class GestureEngine {
public:
    explicit GestureEngine(GestureConfig config = {});

    GestureSnapshot update(double timestampSec,
                           const std::vector<HandLandmarks>& hands);
    void reset();
    RoleSwapResult setRolesSwapped(bool swapped);
    bool rolesSwapped() const { return rolesSwapped_; }
    void setFlingSensitivity(float sensitivity);
    float flingSensitivity() const { return config_.flingSensitivity; }
    // Switching modes always restarts the session so no half-finished two-hand
    // state leaks into single-hand operation (and vice versa).
    void setOneHandMode(bool enabled);
    bool oneHandMode() const { return config_.oneHandMode; }

    const GestureConfig& config() const { return config_; }

private:
    struct MotionSample {
        double timestampSec = 0.0;
        cv::Point2f centerPx{};
        float palmWidthPx = 0.0F;
    };

    struct Transition {
        bool changed = false;
        HandPosture from = HandPosture::Unknown;
        HandPosture to = HandPosture::Unknown;
        double firstCandidateTimeSec = 0.0;
    };

    struct SideTracker {
        HandSide side = HandSide::Left;
        bool initialized = false;
        bool active = false;
        bool observed = false;
        bool recentlyLost = false;
        double lastSeenSec = -1.0;
        cv::Point2f smoothedCenterPx{};
        cv::Point2f smoothedPinchPointPx{};
        cv::Point2f smoothedIndexTipPx{};
        float smoothedPalmWidthPx = 0.0F;
        std::deque<float> palmWidthHistory;
        std::deque<MotionSample> motionHistory;
        struct TraceSample {
            double timestampSec = 0.0;
            cv::Point2f pointPx{};
            float palmWidthPx = 0.0F;
        };
        std::deque<TraceSample> circleHistory;
        HandPosture rawPosture = HandPosture::Unknown;
        HandPosture pendingPosture = HandPosture::Unknown;
        HandPosture confirmedPosture = HandPosture::Unknown;
        // Last stable posture, kept through the occlusion grace window so a palm
        // hidden behind the other one does not read as an unknown posture.
        HandPosture gracePosture = HandPosture::Unknown;
        double pendingSinceSec = -1.0;
        double confirmedSinceSec = -1.0;
        HandFeatures features;
        HandSnapshot snapshot;
    };

    Transition updateObserved(SideTracker& tracker, double timestampSec,
                              const HandLandmarks& hand);
    void updateMissing(SideTracker& tracker, double timestampSec);
    void refreshSnapshot(SideTracker& tracker, double timestampSec);
    void clearSessionStateKeepTrackers();
    MotionWindow queryMotionWindow(const SideTracker& tracker,
                                    double endTimeSec) const;
    struct CircleTrace {
        bool detected = false;
        bool candidate = false;
        float turns = 0.0F;
        float progress = 0.0F;
        int direction = 1;
        CircleBlock block = CircleBlock::None;
    };
    CircleTrace analyzeCircleTrace(const SideTracker& tracker, double nowSec) const;
    double postureHoldSeconds(HandPosture posture) const;
    std::array<const HandLandmarks*, 2> assignHands(
        const std::vector<HandLandmarks>& hands) const;

    GestureConfig config_;
    SideTracker left_;
    SideTracker right_;
    bool unlocked_ = false;
    InteractionMode mode_ = InteractionMode::WaitingForUnlock;
    double neutralStartSec_ = -1.0;
    double lastUpdateTimestampSec_ = -1.0;
    float unlockProgress_ = 0.0F;
    bool rolesSwapped_ = false;
    bool prayerActive_ = false;
    double prayerStartSec_ = -1.0;
    float prayerCompression_ = 0.0F;
    float prayerGapRecent_ = -1.0F;
    double prayerGapSampleSec_ = -1.0;
    double prayerApproachUntilSec_ = -1.0;
    double lastCircleSec_ = -1.0;
};

}  // namespace aether::gesture
