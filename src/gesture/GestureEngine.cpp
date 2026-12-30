#include "gesture/GestureEngine.h"

#include "gesture/HandPosture.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aether::gesture {
namespace {

float distance(const cv::Point2f& a, const cv::Point2f& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

float median(std::deque<float> values) {
    if (values.empty()) {
        return 0.0F;
    }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) * 0.5F;
    }
    return values[middle];
}

}  // namespace

GestureEngine::GestureEngine(GestureConfig config) : config_(config) {
    left_.side = HandSide::Left;
    right_.side = HandSide::Right;
    left_.snapshot.side = HandSide::Left;
    right_.snapshot.side = HandSide::Right;
}

void GestureEngine::reset() {
    const GestureConfig config = config_;
    const bool swapped = rolesSwapped_;
    *this = GestureEngine(config);
    rolesSwapped_ = swapped;
}

RoleSwapResult GestureEngine::setRolesSwapped(bool swapped) {
    if (swapped == rolesSwapped_) {
        return RoleSwapResult::Unchanged;
    }
    const bool activeInteraction = mode_ == InteractionMode::RightGathering ||
                                   mode_ == InteractionMode::Frozen ||
                                   (unlocked_ &&
                                    (left_.confirmedPosture == HandPosture::Pinch ||
                                     right_.confirmedPosture == HandPosture::Pinch));
    if (activeInteraction) {
        return RoleSwapResult::Busy;
    }
    rolesSwapped_ = swapped;
    clearSessionStateKeepTrackers();
    return RoleSwapResult::Applied;
}

void GestureEngine::clearSessionStateKeepTrackers() {
    unlocked_ = false;
    mode_ = InteractionMode::WaitingForUnlock;
    neutralStartSec_ = -1.0;
    lastUpdateTimestampSec_ = -1.0;
    unlockProgress_ = 0.0F;
    prayerActive_ = false;
    prayerStartSec_ = -1.0;
    prayerCompression_ = 0.0F;
    prayerGapRecent_ = -1.0F;
    prayerGapSampleSec_ = -1.0;
    prayerApproachUntilSec_ = -1.0;
    for (SideTracker* tracker : {&left_, &right_}) {
        tracker->pendingPosture = HandPosture::Unknown;
        tracker->confirmedPosture = HandPosture::Unknown;
        tracker->pendingSinceSec = -1.0;
        tracker->confirmedSinceSec = -1.0;
        tracker->motionHistory.clear();
        tracker->circleHistory.clear();
        tracker->snapshot.confirmedPosture = HandPosture::Unknown;
        tracker->snapshot.candidatePosture = HandPosture::Unknown;
        tracker->snapshot.postureChangeProgress = 0.0F;
        tracker->snapshot.palmTrail.clear();
    }
}

void GestureEngine::setFlingSensitivity(float sensitivity) {
    config_.flingSensitivity = std::clamp(sensitivity, 0.45F, 2.20F);
}

void GestureEngine::setOneHandMode(bool enabled) {
    if (config_.oneHandMode == enabled) {
        return;
    }
    config_.oneHandMode = enabled;
    clearSessionStateKeepTrackers();
}

double GestureEngine::postureHoldSeconds(HandPosture posture) const {
    switch (posture) {
        case HandPosture::Fist: return config_.fistHoldSec;
        case HandPosture::Open: return config_.openHoldSec;
        case HandPosture::Pinch: return config_.pinchHoldSec;
        case HandPosture::Neutral: return config_.neutralHoldSec;
        case HandPosture::Unknown: default: return config_.unknownHoldSec;
    }
}

std::array<const HandLandmarks*, 2> GestureEngine::assignHands(
    const std::vector<HandLandmarks>& hands) const {
    std::array<const HandLandmarks*, 2> result{nullptr, nullptr};
    if (hands.empty()) {
        return result;
    }

    struct Candidate {
        const HandLandmarks* hand = nullptr;
        HandSide preferred = HandSide::Left;
        cv::Point2f center{};
        float width = 1.0F;
    };

    std::vector<Candidate> candidates;
    candidates.reserve(std::min<std::size_t>(hands.size(), 2));
    for (std::size_t i = 0; i < hands.size() && candidates.size() < 2; ++i) {
        Candidate candidate;
        candidate.hand = &hands[i];
        candidate.preferred = hands[i].handedness >= 0.5F ? HandSide::Right : HandSide::Left;
        candidate.center = rawPalmCenterPx(hands[i]);
        candidate.width = rawPalmWidthPx(hands[i]);
        candidates.push_back(candidate);
    }

    const auto sideCost = [&](const Candidate& candidate, HandSide side) {
        const SideTracker& tracker = side == HandSide::Left ? left_ : right_;
        double cost = candidate.preferred == side ? 0.0 : 1.1;
        if (tracker.lastSeenSec >= 0.0) {
            const double normalizedDistance =
                distance(candidate.center, tracker.smoothedCenterPx) / candidate.width;
            cost += 0.55 * std::min(normalizedDistance, 3.0);
        } else {
            cost += 0.35;
        }
        return cost;
    };

    if (candidates.size() == 1) {
        const Candidate& candidate = candidates[0];
        const double leftCost = sideCost(candidate, HandSide::Left);
        const double rightCost = sideCost(candidate, HandSide::Right);
        if (leftCost <= rightCost) {
            result[0] = candidate.hand;
        } else {
            result[1] = candidate.hand;
        }
        return result;
    }

    const Candidate& first = candidates[0];
    const Candidate& second = candidates[1];
    const double normalCost = sideCost(first, HandSide::Left) +
                              sideCost(second, HandSide::Right);
    const double swappedCost = sideCost(first, HandSide::Right) +
                               sideCost(second, HandSide::Left);
    if (normalCost <= swappedCost) {
        result[0] = first.hand;
        result[1] = second.hand;
    } else {
        result[0] = second.hand;
        result[1] = first.hand;
    }
    return result;
}

GestureEngine::Transition GestureEngine::updateObserved(
    SideTracker& tracker, double timestampSec, const HandLandmarks& hand) {
    Transition transition;
    const bool newlyActive = !tracker.active;
    if (newlyActive) {
        tracker.active = true;
        tracker.initialized = false;
        tracker.palmWidthHistory.clear();
        tracker.motionHistory.clear();
        tracker.pendingPosture = HandPosture::Unknown;
        tracker.confirmedPosture = HandPosture::Unknown;
        tracker.pendingSinceSec = -1.0;
        tracker.confirmedSinceSec = -1.0;
    }

    const double dt = tracker.lastSeenSec >= 0.0
                          ? std::clamp(timestampSec - tracker.lastSeenSec, 1.0 / 120.0, 0.25)
                          : 1.0 / 30.0;

    const float rawWidth = rawPalmWidthPx(hand);
    tracker.palmWidthHistory.push_back(rawWidth);
    while (static_cast<int>(tracker.palmWidthHistory.size()) > config_.palmWidthHistory) {
        tracker.palmWidthHistory.pop_front();
    }
    const float stableWidth = median(tracker.palmWidthHistory);

    const cv::Point2f rawCenter = rawPalmCenterPx(hand);
    const cv::Point2f rawPinchPoint(
        (hand.screen[4].x + hand.screen[8].x) * 0.5F,
        (hand.screen[4].y + hand.screen[8].y) * 0.5F);
    if (!tracker.initialized) {
        tracker.smoothedCenterPx = rawCenter;
        tracker.smoothedPinchPointPx = rawPinchPoint;
        tracker.smoothedIndexTipPx = {hand.screen[8].x, hand.screen[8].y};
        tracker.smoothedPalmWidthPx = stableWidth;
        tracker.initialized = true;
    } else {
        const double normalizedSpeed =
            distance(rawCenter, tracker.smoothedCenterPx) / std::max(stableWidth, 1.0F) /
            std::max(dt, 1.0 / 120.0);
        // Start with a more responsive baseline than the original 0.25 blend,
        // then accelerate further for fast gestures without adding tremor.
        const double alpha = std::clamp(0.42 + 0.16 * normalizedSpeed, 0.42, 0.92);
        tracker.smoothedCenterPx.x += static_cast<float>(alpha) *
                                      (rawCenter.x - tracker.smoothedCenterPx.x);
        tracker.smoothedCenterPx.y += static_cast<float>(alpha) *
                                      (rawCenter.y - tracker.smoothedCenterPx.y);
        tracker.smoothedPinchPointPx.x += static_cast<float>(std::min(0.95, alpha + 0.14)) *
                                          (rawPinchPoint.x - tracker.smoothedPinchPointPx.x);
        tracker.smoothedPinchPointPx.y += static_cast<float>(std::min(0.95, alpha + 0.14)) *
                                          (rawPinchPoint.y - tracker.smoothedPinchPointPx.y);
        const cv::Point2f rawIndexTip(hand.screen[8].x, hand.screen[8].y);
        const float tipAlpha = static_cast<float>(std::min(0.95, alpha + 0.10));
        tracker.smoothedIndexTipPx.x +=
            tipAlpha * (rawIndexTip.x - tracker.smoothedIndexTipPx.x);
        tracker.smoothedIndexTipPx.y +=
            tipAlpha * (rawIndexTip.y - tracker.smoothedIndexTipPx.y);
        tracker.smoothedPalmWidthPx += static_cast<float>(alpha * 0.75) *
                                       (stableWidth - tracker.smoothedPalmWidthPx);
    }

    tracker.features = extractHandFeatures(hand, tracker.smoothedPalmWidthPx);
    tracker.rawPosture = classifyHandPosture(
        tracker.features, tracker.confirmedPosture, config_);

    if (tracker.rawPosture != tracker.pendingPosture) {
        tracker.pendingPosture = tracker.rawPosture;
        tracker.pendingSinceSec = timestampSec;
    }

    const double requiredHold = postureHoldSeconds(tracker.pendingPosture);
    if (tracker.pendingPosture != tracker.confirmedPosture &&
        tracker.pendingSinceSec >= 0.0 &&
        timestampSec - tracker.pendingSinceSec >= requiredHold) {
        transition.changed = true;
        transition.from = tracker.confirmedPosture;
        transition.to = tracker.pendingPosture;
        transition.firstCandidateTimeSec = tracker.pendingSinceSec;
        tracker.confirmedPosture = tracker.pendingPosture;
        tracker.confirmedSinceSec = timestampSec;
    }
    // Remembered for the occlusion grace window: the last stable posture before a
    // palm disappears behind the other one still counts as "open" for the bridge.
    if (tracker.confirmedPosture != HandPosture::Unknown) {
        tracker.gracePosture = tracker.confirmedPosture;
    }

    tracker.motionHistory.push_back({timestampSec, tracker.smoothedCenterPx,
                                     tracker.smoothedPalmWidthPx});
    while (!tracker.motionHistory.empty() &&
           timestampSec - tracker.motionHistory.front().timestampSec > 1.5) {
        tracker.motionHistory.pop_front();
    }

    // Index fingertip trace for the circle gesture; kept separate from the palm
    // motion window so launch classification is untouched.
    tracker.circleHistory.push_back(
        {timestampSec, tracker.smoothedIndexTipPx, tracker.smoothedPalmWidthPx});
    while (!tracker.circleHistory.empty() &&
           timestampSec - tracker.circleHistory.front().timestampSec > 1.2) {
        tracker.circleHistory.pop_front();
    }

    tracker.observed = true;
    tracker.recentlyLost = false;
    tracker.lastSeenSec = timestampSec;
    refreshSnapshot(tracker, timestampSec);
    return transition;
}

void GestureEngine::updateMissing(SideTracker& tracker, double timestampSec) {
    tracker.observed = false;
    if (!tracker.active) {
        refreshSnapshot(tracker, timestampSec);
        return;
    }

    const double lostFor = tracker.lastSeenSec >= 0.0
                               ? timestampSec - tracker.lastSeenSec
                               : std::numeric_limits<double>::infinity();
    // A missing frame breaks trajectory continuity immediately. Posture/loss
    // hysteresis may still keep the hand active briefly, but a later release
    // must not classify a fling from motion sampled before the gap.
    tracker.motionHistory.clear();
    if (lostFor > config_.lossHoldSec) {
        tracker.active = false;
        tracker.recentlyLost = false;
        tracker.initialized = false;
        tracker.pendingPosture = HandPosture::Unknown;
        tracker.confirmedPosture = HandPosture::Unknown;
        tracker.rawPosture = HandPosture::Unknown;
        tracker.pendingSinceSec = -1.0;
        tracker.palmWidthHistory.clear();
    } else {
        tracker.recentlyLost = true;
    }
    refreshSnapshot(tracker, timestampSec);
}

void GestureEngine::refreshSnapshot(SideTracker& tracker, double timestampSec) {
    HandSnapshot& snapshot = tracker.snapshot;
    snapshot.side = tracker.side;
    snapshot.observed = tracker.observed;
    snapshot.active = tracker.active;
    snapshot.recentlyLost = tracker.recentlyLost;
    snapshot.palmCenterPx = tracker.smoothedCenterPx;
    snapshot.pinchPointPx = tracker.smoothedPinchPointPx;
    snapshot.palmWidthPx = tracker.smoothedPalmWidthPx;
    snapshot.rawPosture = tracker.rawPosture;
    snapshot.candidatePosture = tracker.pendingPosture;
    snapshot.confirmedPosture = tracker.confirmedPosture;
    snapshot.features = tracker.features;
    snapshot.palmTrail.clear();
    constexpr double kTrailWindowSec = 0.35;
    for (const MotionSample& sample : tracker.motionHistory) {
        if (sample.timestampSec >= timestampSec - kTrailWindowSec) {
            snapshot.palmTrail.push_back(sample.centerPx);
        }
    }
    if (snapshot.palmTrail.size() > 10) {
        snapshot.palmTrail.erase(snapshot.palmTrail.begin(),
                                 snapshot.palmTrail.end() - 10);
    }

    if (tracker.pendingPosture == tracker.confirmedPosture) {
        snapshot.postureChangeProgress = tracker.confirmedPosture == HandPosture::Unknown
                                             ? 0.0F
                                             : 1.0F;
    } else if (tracker.pendingSinceSec >= 0.0) {
        snapshot.postureChangeProgress = static_cast<float>(std::clamp(
            (timestampSec - tracker.pendingSinceSec) /
                std::max(1.0e-3, postureHoldSeconds(tracker.pendingPosture)),
            0.0, 1.0));
    } else {
        snapshot.postureChangeProgress = 0.0F;
    }
}

MotionWindow GestureEngine::queryMotionWindow(const SideTracker& tracker,
                                              double endTimeSec) const {
    MotionWindow window;
    const double startTime = endTimeSec - config_.motionWindowSec;
    std::vector<MotionSample> samples;
    for (const MotionSample& sample : tracker.motionHistory) {
        if (sample.timestampSec >= startTime - 1.0e-6 &&
            sample.timestampSec <= endTimeSec + 1.0e-6) {
            samples.push_back(sample);
        }
    }
    if (samples.size() < 2) {
        return window;
    }
    if (samples.size() == 2 && config_.motionFallbackSpanSec > config_.motionWindowSec) {
        // At 15-16 Hz the 120 ms window only contains the endpoint and one
        // preceding sample. Borrow the nearest older point within a tightly
        // bounded fallback span; normal frame rates keep the original path.
        const double fallbackStart = endTimeSec - config_.motionFallbackSpanSec;
        for (auto it = tracker.motionHistory.rbegin();
             it != tracker.motionHistory.rend(); ++it) {
            if (it->timestampSec < startTime - 1.0e-6) {
                if (it->timestampSec >= fallbackStart - 1.0e-6) {
                    samples.insert(samples.begin(), *it);
                }
                break;
            }
        }
    }
    if (samples.size() < 3) {
        return window;
    }

    const double duration = samples.back().timestampSec - samples.front().timestampSec;
    if (duration < 0.06) {
        return window;
    }

    float pathLength = 0.0F;
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const float segmentWidth = std::max(
            1.0F, (samples[i - 1].palmWidthPx + samples[i].palmWidthPx) * 0.5F);
        pathLength += distance(samples[i - 1].centerPx, samples[i].centerPx) / segmentWidth;
    }
    const float averageWidth = std::max(
        1.0F, (samples.front().palmWidthPx + samples.back().palmWidthPx) * 0.5F);
    const float netDisplacement =
        distance(samples.front().centerPx, samples.back().centerPx) / averageWidth;

    window.valid = true;
    window.durationSec = duration;
    window.pathLengthPalmWidths = pathLength;
    window.netDisplacementPalmWidths = netDisplacement;
    window.averageSpeedPalmWidthsPerSec = static_cast<float>(pathLength / duration);
    window.straightness = pathLength > 1.0e-5F ? netDisplacement / pathLength : 0.0F;
    window.directionPxPerSec =
        (samples.back().centerPx - samples.front().centerPx) *
        static_cast<float>(1.0 / duration);
    return window;
}

GestureEngine::CircleTrace GestureEngine::analyzeCircleTrace(const SideTracker& tracker,
                                                             double nowSec) const {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kTwoPi = 6.28318530717958647692;
    CircleTrace trace;
    const double windowStart = nowSec - config_.circleWindowSec;
    std::vector<cv::Point2f> points;
    std::vector<float> widths;
    for (const SideTracker::TraceSample& sample : tracker.circleHistory) {
        if (sample.timestampSec < windowStart - 1.0e-6) {
            continue;
        }
        points.push_back(sample.pointPx);
        widths.push_back(sample.palmWidthPx);
    }
    if (static_cast<int>(points.size()) < config_.circleMinSamples) {
        trace.block = CircleBlock::TooShort;
        return trace;
    }

    cv::Point2f centroid(0.0F, 0.0F);
    for (const cv::Point2f& point : points) {
        centroid += point;
    }
    centroid *= 1.0F / static_cast<float>(points.size());

    double radiusSum = 0.0;
    double radiusSquareSum = 0.0;
    double sweep = 0.0;
    double absoluteSweep = 0.0;
    double pathLength = 0.0;
    double previousAngle = 0.0;
    bool havePrevious = false;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const cv::Point2f delta = points[i] - centroid;
        const double radius = std::sqrt(static_cast<double>(delta.dot(delta)));
        radiusSum += radius;
        radiusSquareSum += radius * radius;
        if (i > 0) {
            const cv::Point2f step = points[i] - points[i - 1];
            pathLength += std::sqrt(static_cast<double>(step.dot(step)));
        }
        const double angle = std::atan2(static_cast<double>(delta.y),
                                        static_cast<double>(delta.x));
        if (havePrevious) {
            double step = angle - previousAngle;
            while (step > kPi) {
                step -= kTwoPi;
            }
            while (step < -kPi) {
                step += kTwoPi;
            }
            sweep += step;
            absoluteSweep += std::abs(step);
        }
        previousAngle = angle;
        havePrevious = true;
    }

    const double sampleCount = static_cast<double>(points.size());
    const double meanRadius = radiusSum / sampleCount;
    const double variance = std::max(0.0, radiusSquareSum / sampleCount - meanRadius * meanRadius);
    const double variation = meanRadius > 1.0e-3 ? std::sqrt(variance) / meanRadius : 1.0;
    const float averageWidth =
        std::max(1.0F, std::accumulate(widths.begin(), widths.end(), 0.0F) /
                           static_cast<float>(widths.size()));
    const double completedTurns = std::abs(sweep) / kTwoPi;
    trace.turns = static_cast<float>(completedTurns);
    trace.direction = sweep >= 0.0 ? 1 : -1;

    if (meanRadius / averageWidth < config_.circleMinRadiusPalmWidths) {
        trace.block = CircleBlock::Radius;
        return trace;
    }
    if (variation > config_.circleMaxRadiusVariation) {
        trace.block = CircleBlock::Shape;
        return trace;
    }
    if (absoluteSweep < 1.0e-4) {
        trace.block = CircleBlock::Shape;
        return trace;
    }
    // Net sweep has to dominate the absolute sweep: a straight swipe or a
    // back-and-forth wave accumulates near-zero turns and is rejected here.
    if (std::abs(sweep) / absoluteSweep < 0.72) {
        trace.block = CircleBlock::Shape;
        return trace;
    }
    // A closed loop visits every quadrant; swipes and in-place tremor do not.
    int quadrantCounts[4] = {0, 0, 0, 0};
    for (const cv::Point2f& point : points) {
        const cv::Point2f delta = point - centroid;
        const int quadrant = (delta.x >= 0.0F ? 0 : 1) + (delta.y >= 0.0F ? 0 : 2);
        ++quadrantCounts[quadrant];
    }
    const int minimumQuadrantSamples =
        std::max(2, static_cast<int>(std::lround(sampleCount * 0.04)));
    for (int quadrant = 0; quadrant < 4; ++quadrant) {
        if (quadrantCounts[quadrant] < minimumQuadrantSamples) {
            trace.block = CircleBlock::Shape;
            return trace;
        }
    }
    // Path length per turn must match the drawn circumference. Hand-drawn loops
    // are irregular, so this stays deliberately loose (~0.55 of a turn).
    const double circumference = kTwoPi * meanRadius;
    if (circumference > 1.0e-3) {
        const double pathRatio = pathLength / circumference;
        if (std::abs(pathRatio - completedTurns) > 0.55) {
            trace.block = CircleBlock::Shape;
            return trace;
        }
    }
    if (completedTurns < config_.circleMinTurns) {
        trace.block = CircleBlock::Sweep;
        trace.progress = static_cast<float>(
            std::clamp(completedTurns / std::max(1.0e-3, config_.circleMinTurns), 0.0, 1.0));
        trace.candidate = trace.progress >= 0.25F;
        return trace;
    }
    if (completedTurns > config_.circleMaxTurns) {
        trace.block = CircleBlock::Shape;
        return trace;
    }
    trace.detected = true;
    trace.candidate = true;
    trace.progress = 1.0F;
    return trace;
}

GestureSnapshot GestureEngine::update(double timestampSec,
                                      const std::vector<HandLandmarks>& hands) {
    const auto assigned = assignHands(hands);

    Transition leftTransition;
    Transition rightTransition;
    if (assigned[0] != nullptr) {
        leftTransition = updateObserved(left_, timestampSec, *assigned[0]);
    } else {
        updateMissing(left_, timestampSec);
    }
    if (assigned[1] != nullptr) {
        rightTransition = updateObserved(right_, timestampSec, *assigned[1]);
    } else {
        updateMissing(right_, timestampSec);
    }

    // left_/right_ are stable physical-hand tracker slots. When the operator
    // swaps duties, map those tracked hands onto logical control/action roles
    // instead of flipping model handedness (which identity tracking would
    // correctly reject as a label glitch).
    SideTracker& controlRole = rolesSwapped_ ? right_ : left_;
    SideTracker& actionRole = rolesSwapped_ ? left_ : right_;
    const Transition controlRoleTransition = rolesSwapped_ ? rightTransition : leftTransition;
    const Transition actionRoleTransition = rolesSwapped_ ? leftTransition : rightTransition;

    // One-hand mode: whichever physical slot tracks the only visible hand drives
    // both the control and the action role, so unlock / gather / explode / pinch
    // all work with a single hand. With the flag off this aliasing never happens
    // and the two-hand rules run unchanged.
    SideTracker* soloTracker = nullptr;
    if (config_.oneHandMode) {
        if (actionRole.observed || actionRole.active) {
            soloTracker = &actionRole;
        } else if (controlRole.observed || controlRole.active) {
            soloTracker = &controlRole;
        }
    }
    const bool soloMode = soloTracker != nullptr;
    SideTracker& controlSide = soloMode ? *soloTracker : controlRole;
    SideTracker& actionSide = soloMode ? *soloTracker : actionRole;
    const Transition soloTransition = soloTracker == &right_ ? rightTransition : leftTransition;
    const Transition controlSideTransition = soloMode ? soloTransition : controlRoleTransition;
    const Transition actionSideTransition = soloMode ? soloTransition : actionRoleTransition;

    GestureSnapshot snapshot;

    // Startup requires both physical hands to be visible in the current frame,
    // relaxed and separated for 250 ms. Loss-hold keeps active tracking alive,
    // but must never contribute to unlock progress.
    const double sampleGapSec = lastUpdateTimestampSec_ >= 0.0
                                    ? timestampSec - lastUpdateTimestampSec_
                                    : std::numeric_limits<double>::infinity();
    lastUpdateTimestampSec_ = timestampSec;
    if (!unlocked_) {
        const bool bothNeutral = controlSide.observed && actionSide.observed &&
                                 controlSide.rawPosture == HandPosture::Neutral &&
                                 actionSide.rawPosture == HandPosture::Neutral;        bool separated = false;
        if (bothNeutral) {
            const float avgWidth = std::max(
                1.0F, (controlSide.smoothedPalmWidthPx +
                       actionSide.smoothedPalmWidthPx) * 0.5F);
            separated = soloMode ||
                        distance(controlSide.smoothedCenterPx, actionSide.smoothedCenterPx) /
                                avgWidth >=
                            static_cast<float>(config_.neutralSeparationPalmWidths);
        }

        const bool continuousSamples =
            neutralStartSec_ < 0.0 ||
            (std::isfinite(sampleGapSec) && sampleGapSec >= 0.0 &&
             sampleGapSec <= config_.unlockMaxSampleGapSec);
        if (bothNeutral && separated) {
            if (neutralStartSec_ < 0.0 || !continuousSamples) {
                neutralStartSec_ = timestampSec;
            }
            const double held = timestampSec - neutralStartSec_;
            unlockProgress_ = static_cast<float>(std::clamp(
                held / std::max(1.0e-3, config_.neutralUnlockDurationSec), 0.0, 1.0));
            if (unlockProgress_ >= 1.0F) {
                unlocked_ = true;
                mode_ = InteractionMode::Idle;
                snapshot.unlocked = true;
                snapshot.unlockProgress = 1.0F;
                snapshot.events.push_back(
                    {GestureEventType::Unlocked, timestampSec, ReleaseIntent::None, {}});
            }
        } else {
            neutralStartSec_ = -1.0;
            unlockProgress_ = 0.0F;
        }
    }

    // Prayer bridge candidacy is evaluated before the freeze rule, so two open
    // palms facing each other cannot be read as "control hand open = freeze".
    //
    // Real poses press the palms against each other: one hand typically occludes
    // the other and the palm centres nearly touch. So a palm that was tracked and
    // went missing inside prayerHandGraceSec still counts (using its last known
    // centre), the lower gap bound only rejects duplicate detections of the same
    // hand, and "fingers squeezed together" postures are accepted as Neutral.
    const float prayerAverageWidth = std::max(
        1.0F, (controlSide.smoothedPalmWidthPx + actionSide.smoothedPalmWidthPx) * 0.5F);
    const float prayerGap = distance(controlSide.smoothedCenterPx,
                                     actionSide.smoothedCenterPx) / prayerAverageWidth;

    const bool soloAliased = soloMode;
    // Once the two palms have been inside the approach zone, an occluded palm is
    // tolerated twice as long: pressing the palms together reliably hides one
    // hand behind the other, and the user should not have to re-show it.
    const double prayerGrace =
        prayerApproachUntilSec_ >= timestampSec
            ? config_.prayerHandGraceSec * 2.0
            : config_.prayerHandGraceSec;
    bool controlHeld = false;
    bool actionHeld = false;
    const auto sideUsable = [&](const SideTracker& tracker, bool& held) {
        held = false;
        if (tracker.observed) {
            return true;
        }
        if (tracker.lastSeenSec < 0.0) {
            return false;
        }
        held = timestampSec - tracker.lastSeenSec <= prayerGrace;
        return held;
    };
    const auto sidePostureOk = [](const SideTracker& tracker) {
        const HandPosture posture =
            tracker.observed ? tracker.rawPosture : tracker.gracePosture;
        return posture == HandPosture::Open || posture == HandPosture::Neutral;
    };
    const bool controlUsable = sideUsable(controlSide, controlHeld);
    const bool actionUsable = sideUsable(actionSide, actionHeld);
    const bool prayerHands = controlUsable && actionUsable && !soloAliased;
    const bool prayerPosture = prayerHands && sidePostureOk(controlSide) &&
                               sidePostureOk(actionSide);
    // An occluded palm only knows its last centre, so allow a wider band while a
    // side is held: the user is pressing the palms together and cannot show both.
    const float prayerDistanceLimit =
        (controlHeld || actionHeld)
            ? static_cast<float>(config_.prayerMaxGapPalmWidths * 1.50)
            : static_cast<float>(config_.prayerMaxGapPalmWidths);
    const bool prayerDistance =
        prayerGap >= static_cast<float>(config_.prayerMinGapPalmWidths) &&
        prayerGap <= prayerDistanceLimit;
    // Suppresses the freeze rule whenever the two palms are simply together.
    const bool prayerNear = prayerPosture && prayerDistance;

    // Wider approach zone: palms that are already close, or that are closing
    // fast, take priority over the freeze rule. Opening the left palm while
    // bringing the right one in is exactly how a real prayer pose starts, so
    // freezing there would lock the user out of the bridge for good.
    if (prayerGapSampleSec_ < 0.0 || timestampSec - prayerGapSampleSec_ >= 0.30) {
        prayerGapRecent_ = prayerGap;
        prayerGapSampleSec_ = timestampSec;
    }
    const bool prayerClosing =
        prayerGapRecent_ > 0.0F && (prayerGapRecent_ - prayerGap) >= 0.45F;
    // The approach zone is a two-hand event: a lone palm drifting toward where the
    // other hand used to be must not count, otherwise it would suppress the freeze
    // rule with only one hand on screen.
    const bool prayerBothVisible = controlSide.observed && actionSide.observed;
    const bool prayerApproach =
        prayerBothVisible && prayerPosture &&
        (prayerGap <= static_cast<float>(config_.prayerApproachGapPalmWidths) || prayerClosing);
    if (prayerApproach) {
        prayerApproachUntilSec_ = timestampSec + 1.20;
    }

    PrayerBlock prayerBlock = PrayerBlock::None;
    if (soloAliased) {
        // One-hand mode has no second palm by design, so keep the hint silent.
        prayerBlock = PrayerBlock::None;
    } else if (!prayerHands) {
        prayerBlock = PrayerBlock::MissingHands;
    } else if (!prayerPosture) {
        prayerBlock = PrayerBlock::Posture;
    } else if (!prayerDistance) {
        prayerBlock = PrayerBlock::Distance;
    } else if (mode_ == InteractionMode::Frozen) {
        prayerBlock = PrayerBlock::Frozen;
    } else if (mode_ == InteractionMode::RightGathering) {
        prayerBlock = PrayerBlock::Gathering;
    }

    // Two open palms are a prayer intent at any distance, so they must never read
    // as the freeze gesture. Strictly two *open* palms: a Neutral second hand is
    // still "not an open palm" and keeps the original freeze semantics.
    const auto palmOpenForPrayer = [](const SideTracker& tracker) {
        return tracker.observed && tracker.rawPosture == HandPosture::Open;
    };
    const bool bothPalmsOpen =
        !soloMode && palmOpenForPrayer(controlSide) && palmOpenForPrayer(actionSide);

    if (unlocked_) {
        const auto pinchEvent = [&](HandSide side, const Transition& transition,
                                    GestureSnapshot& output) {
            if (!transition.changed) {
                return;
            }
            const bool entered = transition.to == HandPosture::Pinch &&
                                 transition.from != HandPosture::Pinch;
            const bool exited = transition.from == HandPosture::Pinch &&
                                transition.to != HandPosture::Pinch;
            if (!entered && !exited) {
                return;
            }
            const GestureEventType type =
                side == HandSide::Left
                    ? (entered ? GestureEventType::LeftPinchStarted
                               : GestureEventType::LeftPinchEnded)
                    : (entered ? GestureEventType::RightPinchStarted
                               : GestureEventType::RightPinchEnded);
            output.events.push_back({type, timestampSec, ReleaseIntent::None, {}});
        };

        if (!soloMode) {
            pinchEvent(HandSide::Left, controlSideTransition, snapshot);
        }
        pinchEvent(HandSide::Right, actionSideTransition, snapshot);

        bool releaseConsumed = false;
        if (actionSideTransition.changed) {
            if (actionSideTransition.to == HandPosture::Fist &&
                actionSideTransition.from != HandPosture::Fist &&
                mode_ != InteractionMode::Frozen) {
                mode_ = InteractionMode::RightGathering;
                snapshot.events.push_back(
                    {GestureEventType::RightGatherStarted, timestampSec,
                     ReleaseIntent::None, {},
                     timestampSec - actionSideTransition.firstCandidateTimeSec});
            }
            if (mode_ != InteractionMode::Frozen &&
                mode_ == InteractionMode::RightGathering &&
                actionSideTransition.changed &&
                actionSideTransition.to == HandPosture::Open) {
                const MotionWindow motion = queryMotionWindow(
                    actionSide, actionSideTransition.firstCandidateTimeSec);
                const float sensitivity = std::clamp(config_.flingSensitivity, 0.45F, 2.20F);
                const float speedThreshold =
                    static_cast<float>(config_.launchSpeedPalmWidthsPerSec) / sensitivity;
                const float displacementThreshold =
                    static_cast<float>(config_.launchNetDisplacementPalmWidths) /
                    std::sqrt(sensitivity);
                const float straightnessThreshold = std::clamp(
                    static_cast<float>(config_.launchStraightness) -
                        (sensitivity - 1.0F) * 0.10F,
                    0.46F, 0.86F);
                const bool launch = motion.valid &&
                                    motion.averageSpeedPalmWidthsPerSec >= speedThreshold &&
                                    motion.netDisplacementPalmWidths >=
                                        displacementThreshold &&
                                    motion.straightness >= straightnessThreshold;
                const GestureEventType type = launch
                                                  ? GestureEventType::RightReleaseLaunch
                                                  : GestureEventType::RightReleaseExplode;
                snapshot.events.push_back(
                    {type, timestampSec,
                     launch ? ReleaseIntent::Launch : ReleaseIntent::Explode, motion});
                mode_ = InteractionMode::Idle;
                releaseConsumed = true;
            }
        }

        if (controlSideTransition.changed) {
            if (controlSideTransition.to == HandPosture::Open &&
                controlSideTransition.from != HandPosture::Open &&
                mode_ != InteractionMode::Frozen && !prayerApproach && !releaseConsumed &&
                !bothPalmsOpen) {
                mode_ = InteractionMode::Frozen;
                snapshot.events.push_back(
                    {GestureEventType::LeftFreeze, timestampSec,
                     ReleaseIntent::None, {}});
            }
            if (controlSideTransition.to == HandPosture::Fist &&
                controlSideTransition.from != HandPosture::Fist &&
                mode_ == InteractionMode::Frozen) {
                mode_ = InteractionMode::Idle;
                snapshot.events.push_back(
                    {GestureEventType::LeftUnfreeze, timestampSec,
                     ReleaseIntent::None, {}});
            }
        }

        // The bridge outranks an existing freeze: if both palms come together,
        // thaw automatically instead of making the user fist first. Freezing with
        // one lone palm keeps working because this needs both palms in the band.
        if (mode_ == InteractionMode::Frozen && prayerNear) {
            mode_ = InteractionMode::Idle;
            snapshot.events.push_back(
                {GestureEventType::LeftUnfreeze, timestampSec, ReleaseIntent::None, {}});
        }

        // Same rule for a wide prayer pose: two open palms anywhere on screen mean
        // the user is starting the bridge, so a stale freeze must thaw immediately
        // and leave the scene in the prayer candidate state.
        if (mode_ == InteractionMode::Frozen && bothPalmsOpen) {
            mode_ = InteractionMode::Idle;
            snapshot.events.push_back(
                {GestureEventType::LeftUnfreeze, timestampSec, ReleaseIntent::None, {}});
        }

        if (mode_ == InteractionMode::RightGathering && !actionSide.active) {
            mode_ = InteractionMode::Idle;
        }
    }

    // Mode-dependent prayer gate, recomputed after the freeze/gather rules so an
    // automatic thaw can turn into a bridge on the very same frame.
    if (!soloAliased && prayerHands && prayerPosture && prayerDistance) {
        if (mode_ == InteractionMode::Frozen) {
            prayerBlock = PrayerBlock::Frozen;
        } else if (mode_ == InteractionMode::RightGathering) {
            prayerBlock = PrayerBlock::Gathering;
        } else {
            prayerBlock = PrayerBlock::None;
        }
    }

    // Prayer bridge: bring the two palms together (touching included) and hold
    // for prayerHoldSec. Separating them, changing posture, freezing or gathering
    // releases the stored charge. Exclusivity is enforced here so the gather and
    // freeze rules above stay untouched.
    float prayerHoldProgress = 0.0F;
    bool prayerCandidate = false;
    if (unlocked_) {
        const bool engages = prayerBlock == PrayerBlock::None;
        if (!prayerActive_) {
            prayerCompression_ = 0.0F;
            if (engages) {
                if (prayerStartSec_ < 0.0) {
                    prayerStartSec_ = timestampSec;
                }
                const double holdFor = std::max(1.0e-3, config_.prayerHoldSec);
                prayerHoldProgress =
                    static_cast<float>(std::clamp((timestampSec - prayerStartSec_) / holdFor,
                                                  0.0, 1.0));
                if (prayerHoldProgress >= 1.0F) {
                    prayerActive_ = true;
                    prayerCompression_ = 0.0F;
                    prayerHoldProgress = 1.0F;
                    snapshot.events.push_back({GestureEventType::PrayerCompressed,
                                               timestampSec, ReleaseIntent::None, {}});
                } else {
                    prayerCandidate = true;
                }
            } else {
                prayerStartSec_ = -1.0;
            }
        } else if (prayerBlock != PrayerBlock::None) {
            snapshot.events.push_back({GestureEventType::PrayerReleased, timestampSec,
                                       ReleaseIntent::Explode, {}});
            prayerActive_ = false;
            prayerStartSec_ = -1.0;
            prayerCompression_ = 0.0F;
        } else {
            prayerHoldProgress = 1.0F;
            const float frameGapSec = static_cast<float>(std::min(
                std::clamp(sampleGapSec, 0.0, 0.25),
                static_cast<double>(config_.prayerCompressionSec)));
            prayerCompression_ = std::clamp(
                prayerCompression_ +
                    frameGapSec / static_cast<float>(std::max(1.0e-3, config_.prayerCompressionSec)),
                0.0F, 1.0F);
        }
    } else {
        prayerActive_ = false;
        prayerStartSec_ = -1.0;
        prayerCompression_ = 0.0F;
    }
    snapshot.prayer.active = prayerActive_;
    snapshot.prayer.compression = prayerCompression_;
    snapshot.prayer.gapPalmWidths = prayerGap;
    snapshot.prayer.centerPx =
        (controlSide.smoothedCenterPx + actionSide.smoothedCenterPx) * 0.5F;
    snapshot.prayer.candidate = prayerCandidate;
    snapshot.prayer.holdProgress = prayerHoldProgress;
    snapshot.prayer.block = prayerBlock;
    snapshot.prayer.bothHands = prayerHands;
    snapshot.prayer.approach = prayerApproach;

    // Circle gesture: reuses the tracked index-fingertip trail of whichever hand
    // is actually drawing. Freezing does not block it (the user often freezes
    // first), only a gather or an active bridge does.
    if (unlocked_ && !prayerActive_) {
        const CircleTrace controlTrace = analyzeCircleTrace(controlSide, timestampSec);
        const CircleTrace actionTrace =
            soloMode ? CircleTrace{} : analyzeCircleTrace(actionSide, timestampSec);
        const bool useControl = controlTrace.turns >= actionTrace.turns;
        const CircleTrace& trace = useControl ? controlTrace : actionTrace;
        const bool anyHand = soloMode || controlSide.active || actionSide.active;

        const bool cooling = lastCircleSec_ >= 0.0 &&
                             timestampSec - lastCircleSec_ < config_.circleCooldownSec;
        CircleBlock block = trace.block;
        if (!anyHand && block == CircleBlock::None) {
            block = CircleBlock::MissingHands;
        }
        if (mode_ == InteractionMode::RightGathering) {
            block = CircleBlock::Gathering;
        } else if (cooling && trace.detected) {
            block = CircleBlock::Cooldown;
        }
        snapshot.circle.turns = trace.turns;
        snapshot.circle.direction = trace.direction;
        snapshot.circle.candidate = trace.candidate || trace.detected;
        snapshot.circle.progress = trace.progress;
        snapshot.circle.block = block;
        const bool modeAllows = mode_ == InteractionMode::Idle ||
                                mode_ == InteractionMode::Frozen;
        if (trace.detected && modeAllows && !cooling) {
            lastCircleSec_ = timestampSec;
            GestureEvent event;
            event.type = GestureEventType::CircleSwept;
            event.timestampSec = timestampSec;
            event.circleTurns = trace.turns;
            event.circleDirection = trace.direction;
            snapshot.events.push_back(event);
            snapshot.circle.block = CircleBlock::None;
        }
    }

    snapshot.unlocked = unlocked_;
    snapshot.unlockProgress = unlockProgress_;
    snapshot.mode = mode_;
    snapshot.left = controlSide.snapshot;
    snapshot.right = actionSide.snapshot;
    snapshot.left.side = HandSide::Left;
    snapshot.right.side = HandSide::Right;
    if (soloMode) {
        snapshot.left = {};
        snapshot.left.side = HandSide::Left;
        snapshot.right = soloTracker->snapshot;
        snapshot.right.side = HandSide::Right;
    }

    // Presentation consumes this read-only diagnosis instead of repeating the
    // gesture rules in the Qt layer. Missing flags refer to logical hand slots
    // after any role swap, matching the rest of GestureSnapshot.
    GestureGuidanceState guidance;
    if (!unlocked_) {
        guidance.missingLeft = !controlSide.observed;
        guidance.missingRight = !actionSide.observed;
        if (guidance.missingLeft || guidance.missingRight) {
            guidance.type = GestureGuidance::NeedBothHands;
        } else if (controlSide.rawPosture != HandPosture::Neutral &&
                   actionSide.rawPosture != HandPosture::Neutral) {
            guidance.type = GestureGuidance::RelaxBothHands;
        } else if (controlSide.rawPosture != HandPosture::Neutral) {
            guidance.type = GestureGuidance::RelaxLeftHand;
        } else if (actionSide.rawPosture != HandPosture::Neutral) {
            guidance.type = GestureGuidance::RelaxRightHand;
        } else {
            const float avgWidth = std::max(
                1.0F, (controlSide.smoothedPalmWidthPx +
                       actionSide.smoothedPalmWidthPx) * 0.5F);
            const bool separated =
                distance(controlSide.smoothedCenterPx,
                         actionSide.smoothedCenterPx) / avgWidth >=
                static_cast<float>(config_.neutralSeparationPalmWidths);
            guidance.type = separated ? GestureGuidance::HoldNeutral
                                      : GestureGuidance::HandsTooClose;
            guidance.progress = unlockProgress_;
        }
    } else if (mode_ == InteractionMode::Frozen) {
        guidance.type = GestureGuidance::FrozenRestore;
    } else if (mode_ == InteractionMode::RightGathering) {
        guidance.type = GestureGuidance::Gathering;
        guidance.progress = std::clamp(actionSide.snapshot.postureChangeProgress,
                                        0.0F, 1.0F);
    } else if (actionSide.rawPosture == HandPosture::Fist &&
               actionSide.confirmedPosture != HandPosture::Fist) {
        guidance.type = GestureGuidance::ConfirmGather;
        guidance.progress = std::clamp(actionSide.snapshot.postureChangeProgress,
                                        0.0F, 1.0F);
    }
    snapshot.guidance = guidance;
    return snapshot;
}

}  // namespace aether::gesture
