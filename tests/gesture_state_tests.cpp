#include "gesture/GestureEngine.h"
#include "gesture/HandPosture.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using aether::HandLandmarks;
using namespace aether::gesture;

struct Point {
    float x;
    float y;
};

using Shape = std::array<Point, 21>;

const Shape kOpen{{
    {0, 70}, {-60, 55}, {-75, 35}, {-88, 18}, {-90, 5},
    {-45, 20}, {-47, -10}, {-50, -40}, {-53, -70},
    {-15, 0}, {-16, -30}, {-17, -60}, {-18, -90},
    {15, 2}, {17, -28}, {20, -58}, {23, -88},
    {45, 20}, {50, -5}, {56, -30}, {62, -55},
}};

const Shape kFist{{
    {0, 70}, {-55, 55}, {-60, 40}, {-35, 30}, {-20, 32},
    {-45, 20}, {-45, 5}, {-35, 8}, {-25, 10},
    {-15, 0}, {-15, -12}, {-5, -8}, {2, 5},
    {15, 2}, {15, -10}, {22, -3}, {25, 10},
    {45, 20}, {42, 5}, {34, 8}, {25, 15},
}};

const Shape kNeutral{{
    {0, 70}, {-55, 55}, {-68, 40}, {-65, 28}, {-55, 18},
    {-45, 20}, {-46, -5}, {-43, -28}, {-36, -48},
    {-15, 0}, {-15, -25}, {-13, -45}, {-10, -62},
    {15, 2}, {15, -23}, {16, -43}, {20, -58},
    {45, 20}, {45, -4}, {47, -22}, {52, -38},
}};

const Shape kPinch{{
    {0, 70}, {-55, 55}, {-68, 40}, {-52, 15}, {-32, -42},
    {-45, 20}, {-45, -5}, {-42, -28}, {-36, -48},
    {-15, 0}, {-16, -30}, {-17, -60}, {-18, -90},
    {15, 2}, {17, -28}, {20, -58}, {23, -88},
    {45, 20}, {45, -4}, {47, -22}, {52, -38},
}};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

HandLandmarks makeHand(HandSide side, const Shape& shape, float centerX, float centerY,
                       float scale = 1.0F) {
    HandLandmarks hand;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        hand.screen[i] = cv::Point3f(centerX + shape[i].x * scale,
                                     centerY + shape[i].y * scale, 0.0F);
        hand.world[i] = hand.screen[i] * 0.001F;
    }
    hand.handedness = side == HandSide::Right ? 0.95F : 0.05F;
    hand.confidence = 0.99F;
    return hand;
}

std::vector<HandLandmarks> neutralPair(float t, float leftOffset = 0.0F,
                                       float rightOffset = 0.0F) {
    (void)t;
    return {
        makeHand(HandSide::Left, kNeutral, 260.0F + leftOffset, 360.0F),
        makeHand(HandSide::Right, kNeutral, 740.0F + rightOffset, 360.0F),
    };
}

bool hasEvent(const GestureSnapshot& snapshot, GestureEventType type) {
    for (const GestureEvent& event : snapshot.events) {
        if (event.type == type) {
            return true;
        }
    }
    return false;
}

int countEvent(const GestureSnapshot& snapshot, GestureEventType type) {
    int count = 0;
    for (const GestureEvent& event : snapshot.events) {
        if (event.type == type) {
            ++count;
        }
    }
    return count;
}

void advanceNeutral(GestureEngine& engine, double& time, int frames,
                    const std::vector<HandLandmarks>& hands = {}) {
    const auto defaultHands = neutralPair(0.0F);
    const auto& chosen = hands.empty() ? defaultHands : hands;
    for (int i = 0; i < frames; ++i) {
        engine.update(time, chosen);
        time += 1.0 / 30.0;
    }
}

void testPostureClassification() {
    const auto classify = [](const Shape& shape, float scale) {
        const HandLandmarks hand = makeHand(HandSide::Right, shape, 500.0F, 300.0F, scale);
        const HandFeatures features = extractHandFeatures(hand, 0.0F);
        return classifyHandPosture(features, HandPosture::Unknown);
    };
    require(classify(kOpen, 1.0F) == HandPosture::Open, "canonical open palm not classified as Open");
    require(classify(kFist, 1.0F) == HandPosture::Fist, "canonical fist not classified as Fist");
    require(classify(kNeutral, 1.0F) == HandPosture::Neutral,
            "canonical relaxed hand not classified as Neutral");
    require(classify(kPinch, 1.0F) == HandPosture::Pinch,
            "canonical pinch not classified as Pinch");

    require(classify(kOpen, 0.55F) == HandPosture::Open, "scale changed Open classification");
    require(classify(kFist, 1.65F) == HandPosture::Fist, "scale changed Fist classification");
    require(classify(kPinch, 0.65F) == HandPosture::Pinch, "scale changed Pinch classification");
    require(classify(kNeutral, 1.55F) == HandPosture::Neutral,
            "scale changed Neutral classification");

    const HandLandmarks half = makeHand(HandSide::Right, kOpen, 500.0F, 300.0F, 0.5F);
    const HandLandmarks full = makeHand(HandSide::Right, kOpen, 500.0F, 300.0F, 1.0F);
    const HandFeatures halfFeatures = extractHandFeatures(half, 0.0F);
    const HandFeatures fullFeatures = extractHandFeatures(full, 0.0F);
    require(std::abs(halfFeatures.meanTipToPalmRatio - fullFeatures.meanTipToPalmRatio) < 0.02F,
            "palm-width normalization is not scale invariant");
    require(std::abs(halfFeatures.pinchDistanceRatio - fullFeatures.pinchDistanceRatio) < 0.02F,
            "pinch ratio is not scale invariant");
}

void testNeutralUnlock() {
    GestureEngine engine;
    double time = 0.0;
    GestureSnapshot snapshot;
    for (int i = 0; i < 8; ++i) {
        snapshot = engine.update(time, neutralPair(static_cast<float>(time)));
        time += 1.0 / 30.0;
    }
    require(!snapshot.unlocked && snapshot.unlockProgress > 0.0F,
            "unlock should require sustained neutral posture");
    require(!hasEvent(snapshot, GestureEventType::Unlocked), "unlocked event fired too early");

    snapshot = engine.update(0.30, neutralPair(0.30F));
    require(snapshot.unlocked, "neutral posture did not unlock after 250 ms");
    require(hasEvent(snapshot, GestureEventType::Unlocked), "Unlocked event missing");

    engine.reset();
    std::vector<HandLandmarks> openHands{
        makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
        makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
    };
    engine.update(0.0, openHands);
    engine.update(0.5, openHands);
    snapshot = engine.update(1.2, openHands);
    require(!snapshot.unlocked, "open hands at startup must not unlock the state machine");

    engine.reset();
    std::vector<HandLandmarks> oneHand{
        makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
    };
    engine.update(0.0, oneHand);
    snapshot = engine.update(1.0, oneHand);
    require(!snapshot.unlocked, "single hand must not unlock the two-hand state machine");
    require(snapshot.guidance.type == GestureGuidance::NeedBothHands &&
                snapshot.guidance.missingLeft,
            "single-hand failure did not identify the missing left control input");
}

void unlockEngine(GestureEngine& engine, double& time) {
    advanceNeutral(engine, time, 12);
    const GestureSnapshot snapshot = engine.update(time, neutralPair(static_cast<float>(time)));
    time += 1.0 / 30.0;
    require(snapshot.unlocked, "helper failed to unlock engine");
}

void testReleaseClassification() {
    GestureEngine launchEngine;
    double time = 0.0;
    unlockEngine(launchEngine, time);

    bool gatherSeen = false;
    bool confirmationMeasured = false;
    for (int i = 0; i < 7; ++i) {
        std::vector<HandLandmarks> hands{
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 740.0F + static_cast<float>(i) * 14.0F, 360.0F),
        };
        const GestureSnapshot snapshot = launchEngine.update(time, hands);
        gatherSeen = gatherSeen || hasEvent(snapshot, GestureEventType::RightGatherStarted);
        for (const GestureEvent& event : snapshot.events) {
            if (event.type == GestureEventType::RightGatherStarted) {
                confirmationMeasured = event.confirmationDurationSec >= 0.17 &&
                                       event.confirmationDurationSec <= 0.24;
            }
        }
        time += 1.0 / 30.0;
    }
    require(gatherSeen, "right fist did not start gathering");
    require(confirmationMeasured,
            "gather event did not expose the raw-fist confirmation duration");

    bool launchSeen = false;
    bool launchIntent = false;
    for (int i = 0; i < 7; ++i) {
        std::vector<HandLandmarks> hands{
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 824.0F + static_cast<float>(i) * 2.0F, 360.0F),
        };
        const GestureSnapshot releaseSnapshot = launchEngine.update(time, hands);
        for (const GestureEvent& event : releaseSnapshot.events) {
            if (event.type == GestureEventType::RightReleaseLaunch) {
                launchSeen = true;
                launchIntent = launchIntent ||
                               (event.releaseIntent == ReleaseIntent::Launch &&
                                event.motion.valid &&
                                event.motion.averageSpeedPalmWidthsPerSec >= 3.0F);
            }
        }
        time += 1.0 / 30.0;
    }
    require(launchSeen,
            "fast pre-open palm motion did not produce launch release");
    require(launchIntent, "launch event is missing valid palm trajectory metrics");
    GestureSnapshot heldSnapshot;
    for (int i = 0; i < 5; ++i) {
        std::vector<HandLandmarks> hands{
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 836.0F, 360.0F),
        };
        heldSnapshot = launchEngine.update(time, hands);
        time += 1.0 / 30.0;
    }
    require(!hasEvent(heldSnapshot, GestureEventType::RightReleaseLaunch) &&
                !hasEvent(heldSnapshot, GestureEventType::RightReleaseExplode),
            "a held open hand released more than once");

    GestureEngine explodeEngine;
    time = 0.0;
    unlockEngine(explodeEngine, time);
    for (int i = 0; i < 7; ++i) {
        std::vector<HandLandmarks> hands{
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 740.0F, 360.0F),
        };
        explodeEngine.update(time, hands);
        time += 1.0 / 30.0;
    }
    GestureSnapshot explodeSnapshot;
    for (int i = 0; i < 7; ++i) {
        std::vector<HandLandmarks> hands{
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        };
        explodeSnapshot = explodeEngine.update(time, hands);
        time += 1.0 / 30.0;
    }
    require(hasEvent(explodeSnapshot, GestureEventType::RightReleaseExplode),
            "stationary fist release did not produce explosion event");
}

void testFreezeAndPinchEvents() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    GestureSnapshot snapshot;
    for (int i = 0; i < 7; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    require(snapshot.mode == InteractionMode::Frozen &&
                hasEvent(snapshot, GestureEventType::LeftFreeze),
            "left open did not freeze the scene");

    for (int i = 0; i < 15; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        time += 1.0 / 30.0;
        require(!hasEvent(snapshot, GestureEventType::LeftFreeze),
                "continuous open palm retriggered freeze");
    }

    bool sawPinchStarted = false;
    for (int i = 0; i < 6; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kPinch, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        sawPinchStarted = sawPinchStarted ||
                          hasEvent(snapshot, GestureEventType::LeftPinchStarted);
        time += 1.0 / 30.0;
    }
    require(sawPinchStarted && snapshot.mode == InteractionMode::Frozen,
            "left pinch was not reported while frozen");

    bool sawUnfreeze = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kFist, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        sawUnfreeze = sawUnfreeze || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        time += 1.0 / 30.0;
    }
    require(sawUnfreeze && snapshot.mode == InteractionMode::Idle,
            "left fist did not resume the scene");
}

void testLossHoldAndIdentity() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    for (int i = 0; i < 5; ++i) {
        engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    GestureSnapshot snapshot = engine.update(time, {
        makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
    });
    require(snapshot.right.active && snapshot.right.recentlyLost,
            "short hand loss was not held for 300 ms");

    time += 0.36;
    snapshot = engine.update(time, {
        makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
    });
    require(!snapshot.right.active && !snapshot.right.recentlyLost &&
                snapshot.right.confirmedPosture == HandPosture::Unknown,
            "long hand loss did not suspend the input");

    std::vector<HandLandmarks> swappedLabels{
        makeHand(HandSide::Right, kNeutral, 260.0F, 360.0F),
        makeHand(HandSide::Left, kNeutral, 740.0F, 360.0F),
    };
    time += 0.1;
    snapshot = engine.update(time, swappedLabels);
    require(std::abs(snapshot.left.palmCenterPx.x - 260.0F) < 15.0F &&
                std::abs(snapshot.right.palmCenterPx.x - 740.0F) < 15.0F,
            "previous palm positions did not prevent an identity swap");
}

void testReleaseSurvivesUnknownGap() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    bool gatherSeen = false;
    for (int i = 0; i < 7; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 740.0F, 360.0F),
        });
        gatherSeen = gatherSeen || hasEvent(snapshot, GestureEventType::RightGatherStarted);
        time += 1.0 / 30.0;
    }
    require(gatherSeen, "unknown-gap test could not start gathering");

    HandLandmarks unknown = makeHand(HandSide::Right, kOpen, 740.0F, 360.0F);
    for (cv::Point3f& point : unknown.screen) point = {0.0F, 0.0F, 0.0F};
    for (int i = 0; i < 7; ++i) {
        engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F), unknown,
        });
        time += 1.0 / 30.0;
    }

    bool released = false;
    for (int i = 0; i < 8; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        released = released || hasEvent(snapshot, GestureEventType::RightReleaseExplode) ||
                   hasEvent(snapshot, GestureEventType::RightReleaseLaunch);
        time += 1.0 / 30.0;
    }
    require(released, "confirmed fist -> unknown -> open did not release gathering state");
    const GestureSnapshot snapshot = engine.update(time, {
        makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
        makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
    });
    require(snapshot.mode == InteractionMode::Idle,
            "state remained stuck in right_gathering after open confirmation");
}

void testFrozenReleaseIsConsumed() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    bool gatherSeen = false;
    for (int i = 0; i < 7; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 740.0F, 360.0F),
        });
        gatherSeen = gatherSeen || hasEvent(snapshot, GestureEventType::RightGatherStarted);
        time += 1.0 / 30.0;
    }
    require(gatherSeen, "frozen-release test could not start gathering");

    bool froze = false;
    for (int i = 0; i < 7; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 740.0F, 360.0F),
        });
        froze = froze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(froze, "frozen-release test could not freeze scene");

    // The action hand opens while the scene is frozen: no release may be emitted
    // and the freeze must survive. Opening the action hand is not a way out of a
    // freeze; only the control hand closing to a fist is.
    bool stayedFrozen = true;
    for (int i = 0; i < 7; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 820.0F, 360.0F),
        });
        stayedFrozen = stayedFrozen && snapshot.mode == InteractionMode::Frozen;
        require(!hasEvent(snapshot, GestureEventType::LeftUnfreeze),
                "the action hand opening thawed the frozen scene");
        require(!hasEvent(snapshot, GestureEventType::RightReleaseLaunch) &&
                    !hasEvent(snapshot, GestureEventType::RightReleaseExplode),
                "right-hand release was emitted while scene was frozen");
        time += 1.0 / 30.0;
    }
    require(stayedFrozen, "the scene left the freeze while the control palm stayed open");

    // A left fist now resumes time: the scene returns to idle and the release that
    // was swallowed by the freeze is never replayed.
    bool sawUnfreeze = false;
    bool stayedIdle = true;
    for (int i = 0; i < 8; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kFist, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 820.0F, 360.0F),
        });
        sawUnfreeze = sawUnfreeze || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        if (sawUnfreeze) {
            stayedIdle = stayedIdle && snapshot.mode == InteractionMode::Idle;
        }
        require(!hasEvent(snapshot, GestureEventType::RightReleaseLaunch) &&
                    !hasEvent(snapshot, GestureEventType::RightReleaseExplode),
                "consumed frozen release was emitted after unfreeze");
        time += 1.0 / 30.0;
    }
    require(sawUnfreeze, "the control fist did not resume a frozen scene");
    require(stayedIdle, "the scene left the idle state after the thaw");
}

// Pause semantics restored: the control palm freezes even when both palms are
// open, and opening the second palm never thaws or re-triggers anything.
void testBothOpenPalmsStillFreeze() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    bool froze = false;
    for (int i = 0; i < 7; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        froze = froze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(froze, "two open palms no longer freeze the scene");

    bool stayedFrozen = true;
    bool reFroze = false;
    for (int i = 0; i < 20; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        stayedFrozen = stayedFrozen && snapshot.mode == InteractionMode::Frozen;
        reFroze = reFroze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        require(!hasEvent(snapshot, GestureEventType::LeftUnfreeze),
                "two open palms auto-thawed the scene");
        time += 1.0 / 30.0;
    }
    require(stayedFrozen, "continuous open palms dropped the freeze");
    require(!reFroze, "continuous open palms retriggered the freeze event");

    // Only the control fist resumes.
    bool unfroze = false;
    for (int i = 0; i < 8; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kFist, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        unfroze = unfroze || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        time += 1.0 / 30.0;
    }
    require(unfroze, "the control fist did not resume after a two-open-palm freeze");
}

// Frozen dual pinch: the control hand pinches to orbit the camera while the action
// hand pinches to grab particles. Both must be reported with the scene frozen.
void testFrozenDualPinch() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    for (int i = 0; i < 7; ++i) {
        engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }

    bool controlPinch = false;
    bool actionPinch = false;
    bool stayedFrozen = true;
    for (int i = 0; i < 8; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kPinch, 260.0F, 360.0F),
            makeHand(HandSide::Right, kPinch, 740.0F, 360.0F),
        });
        controlPinch = controlPinch || hasEvent(snapshot, GestureEventType::LeftPinchStarted);
        actionPinch = actionPinch || hasEvent(snapshot, GestureEventType::RightPinchStarted);
        stayedFrozen = stayedFrozen && snapshot.mode == InteractionMode::Frozen;
        time += 1.0 / 30.0;
    }
    require(stayedFrozen, "dual pinch left the frozen state");
    require(controlPinch, "the control-hand pinch (orbit) was not reported while frozen");
    require(actionPinch, "the action-hand pinch (local grab) was not reported while frozen");

    // Releasing the pinches keeps the freeze; only the control fist resumes.
    bool unfroze = false;
    for (int i = 0; i < 8; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kFist, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        unfroze = unfroze || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        time += 1.0 / 30.0;
    }
    require(unfroze, "the control fist did not resume after the frozen dual pinch");
}

// Swapping roles must keep the same pause/pinch semantics with mirrored hands.
void testSwappedFreezeAndPinch() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);
    require(engine.setRolesSwapped(true) == RoleSwapResult::Applied,
            "idle engine rejected an explicit role swap");
    time += 1.0 / 30.0;
    advanceNeutral(engine, time, 12);
    GestureSnapshot snapshot = engine.update(time, neutralPair(static_cast<float>(time)));
    time += 1.0 / 30.0;
    require(snapshot.unlocked, "role-swapped engine did not unlock before the freeze test");

    // Physical right hand is now the logical control hand.
    bool froze = false;
    for (int i = 0; i < 7; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        froze = froze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(froze && snapshot.mode == InteractionMode::Frozen,
            "the swapped control hand could not freeze the scene");

    bool pinched = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kPinch, 260.0F, 360.0F),
            makeHand(HandSide::Right, kPinch, 740.0F, 360.0F),
        });
        pinched = pinched || hasEvent(snapshot, GestureEventType::RightPinchStarted);
        time += 1.0 / 30.0;
    }
    require(pinched && snapshot.mode == InteractionMode::Frozen,
            "the swapped action-hand pinch was not reported while frozen");
}

// Single-hand mode: one open palm freezes, the same hand pinches to look around and
// grabs locally, then the fist resumes.
void testOneHandFreezeAndPinch() {
    GestureEngine solo;
    solo.setOneHandMode(true);
    double time = 0.0;
    GestureSnapshot snapshot;
    for (int i = 0; i < 12; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F)});
        time += 1.0 / 30.0;
    }
    require(snapshot.unlocked, "one-hand mode did not unlock before the freeze test");

    bool froze = false;
    for (int i = 0; i < 7; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kOpen, 740.0F, 360.0F)});
        froze = froze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(froze && snapshot.mode == InteractionMode::Frozen,
            "the single hand could not freeze the scene");

    bool pinched = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kPinch, 740.0F, 360.0F)});
        pinched = pinched || hasEvent(snapshot, GestureEventType::RightPinchStarted);
        time += 1.0 / 30.0;
    }
    require(pinched, "the single-hand pinch was not reported while frozen");
    require(snapshot.mode == InteractionMode::Frozen,
            "the single-hand pinch left the frozen state");

    bool unfroze = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kFist, 740.0F, 360.0F)});
        unfroze = unfroze || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        time += 1.0 / 30.0;
    }
    require(unfroze && snapshot.mode == InteractionMode::Idle,
            "the single-hand fist did not resume the scene");
}

void testUnlockRequiresContinuousVisibleHands() {
    GestureEngine lostHands;
    GestureSnapshot snapshot = lostHands.update(0.0, neutralPair(0.0F));
    require(!snapshot.unlocked, "one neutral frame unlocked immediately");
    for (int i = 1; i <= 9; ++i) {
        snapshot = lostHands.update(static_cast<double>(i) / 30.0, {});
        require(!snapshot.unlocked, "vanished hands reused loss-hold time to unlock");
        require(snapshot.unlockProgress == 0.0F,
                "missing hands retained unlock progress");
    }

    GestureEngine interrupted;
    double time = 0.0;
    for (int i = 0; i < 5; ++i) {
        interrupted.update(time, neutralPair(static_cast<float>(time)));
        time += 1.0 / 30.0;
    }
    interrupted.update(time, {});
    time += 1.0 / 30.0;
    const double resumedAt = time;
    double unlockedAt = -1.0;
    bool unlocked = false;
    for (int i = 0; i < 12; ++i) {
        snapshot = interrupted.update(time, neutralPair(static_cast<float>(time)));
        if (snapshot.unlocked && unlockedAt < 0.0) {
            unlockedAt = time;
        }
        unlocked = unlocked || snapshot.unlocked;
        time += 1.0 / 30.0;
    }
    require(unlocked && unlockedAt - resumedAt + 1.0e-6 >= 0.25,
            "resume after a missing frame did not start a fresh 250 ms window");

    GestureEngine staleClock;
    staleClock.update(0.0, neutralPair(0.0F));
    snapshot = staleClock.update(0.20, neutralPair(0.20F));
    require(!snapshot.unlocked && snapshot.unlockProgress == 0.0F,
            "a long sampling gap reused old unlock progress");
    for (int i = 1; i <= 8; ++i) {
        snapshot = staleClock.update(0.20 + static_cast<double>(i) / 30.0,
                                     neutralPair(0.20F));
    }
    require(snapshot.unlocked, "continuous neutral samples did not unlock after 250 ms");

    GestureEngine lowRate;
    for (int i = 0; i < 5; ++i) {
        snapshot = lowRate.update(static_cast<double>(i) / 15.0,
                                  neutralPair(0.0F));
    }
    require(snapshot.unlocked, "15 Hz continuous neutral samples should still unlock");
}

void testExplicitRoleSwapMapsTrackedHands() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);
    require(engine.setRolesSwapped(true) == RoleSwapResult::Applied,
            "idle engine rejected an explicit role swap");
    require(engine.rolesSwapped() && !engine.update(time, neutralPair(0.0F)).unlocked,
            "role swap did not invalidate the previous unlock session");
    time += 1.0 / 30.0;
    advanceNeutral(engine, time, 12);
    GestureSnapshot snapshot = engine.update(time, neutralPair(static_cast<float>(time)));
    time += 1.0 / 30.0;
    require(snapshot.unlocked, "role-swapped engine did not unlock after fresh neutral hold");
    require(std::abs(snapshot.left.palmCenterPx.x - 740.0F) < 12.0F &&
                std::abs(snapshot.right.palmCenterPx.x - 260.0F) < 12.0F,
            "logical control/action roles do not match the swapped physical hands");

    bool gathered = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kFist, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        gathered = gathered || hasEvent(snapshot, GestureEventType::RightGatherStarted);
        time += 1.0 / 30.0;
    }
    require(gathered && snapshot.mode == InteractionMode::RightGathering,
            "the physical left hand did not become the swapped gathering hand");
    require(engine.setRolesSwapped(false) == RoleSwapResult::Busy && engine.rolesSwapped(),
            "active gathering incorrectly accepted a mid-action role swap");
}

void testCircleGesture() {
    const auto circleHands = [](float timeSec) {
        constexpr float kPi = 3.14159265358979323846F;
        const float angle = timeSec / 0.8F * 2.0F * kPi;
        return std::vector<HandLandmarks>{
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 700.0F + 130.0F * std::cos(angle),
                     360.0F + 130.0F * std::sin(angle)),
        };
    };

    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);
    int circleEvents = 0;
    GestureSnapshot snapshot;
    float turns = 0.0F;
    int direction = 0;
    for (int i = 0; i < 36; ++i) {
        snapshot = engine.update(time, circleHands(static_cast<float>(time)));
        for (const GestureEvent& event : snapshot.events) {
            if (event.type == GestureEventType::CircleSwept) {
                ++circleEvents;
                turns = event.circleTurns;
                direction = event.circleDirection;
            }
        }
        time += 1.0 / 30.0;
    }
    require(circleEvents >= 1,
            "one closed fingertip loop must spawn a star ring");
    require(circleEvents <= 2, "a single loop spawned too many star rings");
    require(turns >= 0.8F && turns <= 1.6F, "circle sweep length is out of range");
    require(direction == 1 || direction == -1, "circle direction was not reported");

    // Straight swipe: no ring.
    GestureEngine swipeEngine;
    time = 0.0;
    unlockEngine(swipeEngine, time);
    bool swiped = false;
    for (int i = 0; i < 30; ++i) {
        const float progress = static_cast<float>(i) / 29.0F;
        snapshot = swipeEngine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 560.0F + 360.0F * progress, 360.0F),
        });
        swiped = swiped || hasEvent(snapshot, GestureEventType::CircleSwept);
        time += 1.0 / 30.0;
    }
    require(!swiped, "a straight swipe was misread as a circle");

    // Tremor: radius far below the palm-width gate.
    GestureEngine tremorEngine;
    time = 0.0;
    unlockEngine(tremorEngine, time);
    bool trembled = false;
    for (int i = 0; i < 36; ++i) {
        constexpr float kPi = 3.14159265358979323846F;
        const float angle = static_cast<float>(time) / 0.5F * 2.0F * kPi;
        snapshot = tremorEngine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 700.0F + 12.0F * std::cos(angle),
                     360.0F + 12.0F * std::sin(angle)),
        });
        trembled = trembled || hasEvent(snapshot, GestureEventType::CircleSwept);
        time += 1.0 / 30.0;
    }
    require(!trembled, "a hand tremor was misread as a circle");

    // Back-and-forth wave: the sweep cancels itself out.
    GestureEngine waveEngine;
    time = 0.0;
    unlockEngine(waveEngine, time);
    bool waved = false;
    for (int i = 0; i < 40; ++i) {
        const float phase = static_cast<float>(i) / 30.0F * 2.0F * 1.5707963F / 0.8F;
        snapshot = waveEngine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 700.0F + 150.0F * std::sin(phase), 360.0F),
        });
        waved = waved || hasEvent(snapshot, GestureEventType::CircleSwept);
        time += 1.0 / 30.0;
    }
    require(!waved, "a back-and-forth wave was misread as a circle");
}

void testOneHandMode() {
    // Default stays two-hand: one hand alone must not unlock.
    GestureEngine twoHand;
    double time = 0.0;
    GestureSnapshot snapshot;
    for (int i = 0; i < 15; ++i) {
        snapshot = twoHand.update(time, {makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F)});
        require(!snapshot.unlocked, "single hand unlocked the default two-hand mode");
        time += 1.0 / 30.0;
    }

    GestureEngine solo;
    solo.setOneHandMode(true);
    require(solo.oneHandMode(), "one-hand mode flag did not stick");
    time = 0.0;
    for (int i = 0; i < 12; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F)});
        time += 1.0 / 30.0;
    }
    require(snapshot.unlocked, "one-hand mode did not unlock from a single relaxed hand");
    require(snapshot.left.active == false,
            "one-hand mode must present the single hand once, not twice");

    bool gathered = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kFist, 740.0F, 360.0F)});
        gathered = gathered || hasEvent(snapshot, GestureEventType::RightGatherStarted);
        time += 1.0 / 30.0;
    }
    require(gathered && snapshot.mode == InteractionMode::RightGathering,
            "one-hand mode did not gather with a single fist");

    bool exploded = false;
    bool wrongFreeze = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kOpen, 740.0F, 360.0F)});
        exploded = exploded || hasEvent(snapshot, GestureEventType::RightReleaseExplode);
        wrongFreeze = wrongFreeze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(exploded, "one-hand mode did not explode when the fist opened");
    require(!wrongFreeze, "opening the gather hand also froze the one-hand scene");
    require(snapshot.mode == InteractionMode::Idle,
            "one-hand mode stayed stuck after the release");

    // The same single hand can pinch for orbit / local grab.
    bool pinched = false;
    bool duplicated = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F)});
        time += 1.0 / 30.0;
    }
    for (int i = 0; i < 8; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kPinch, 740.0F, 360.0F)});
        pinched = pinched || hasEvent(snapshot, GestureEventType::RightPinchStarted);
        duplicated = duplicated || hasEvent(snapshot, GestureEventType::LeftPinchStarted);
        time += 1.0 / 30.0;
    }
    require(pinched, "one-hand mode did not report the pinch gesture");
    require(!duplicated, "one-hand mode emitted the pinch for both roles");

    // Switching back restores two-hand behaviour.
    solo.setOneHandMode(false);
    for (int i = 0; i < 15; ++i) {
        snapshot = solo.update(time, {makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F)});
        require(!snapshot.unlocked, "two-hand mode re-unlocked from a single hand");
        time += 1.0 / 30.0;
    }
}

void testCircleGestureRealistic() {
    constexpr float kPi = 3.14159265358979323846F;
    const auto runCircle = [&](GestureEngine& engine, double& time, int frames,
                               const std::function<cv::Point2f(float)>& path,
                               float& lastTurns) {
        bool fired = false;
        GestureSnapshot snapshot;
        for (int i = 0; i < frames; ++i) {
            const cv::Point2f point = path(static_cast<float>(time));
            snapshot = engine.update(time, {
                makeHand(HandSide::Left, kNeutral, 240.0F, 360.0F),
                makeHand(HandSide::Right, kOpen, point.x, point.y),
            });
            fired = fired || hasEvent(snapshot, GestureEventType::CircleSwept);
            lastTurns = snapshot.circle.turns;
            time += 1.0 / 30.0;
        }
        return fired;
    };

    // Irregular loop: radius and speed wobble like a hand-drawn circle.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        float turns = 0.0F;
        const bool fired = runCircle(engine, time, 45, [](float t) {
            const float angle = t / 0.9F * 2.0F * kPi;
            const float radius = 118.0F + 34.0F * std::sin(3.0F * angle);
            return cv::Point2f(700.0F + radius * std::cos(angle),
                               360.0F + radius * std::sin(angle));
        }, turns);
        require(fired, "an irregular hand-drawn circle did not fire");
    }

    // Slow loop: one lap takes 1.2 s, the worst case the real user reported.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        float turns = 0.0F;
        const bool fired = runCircle(engine, time, 54, [](float t) {
            const float angle = t / 1.2F * 2.0F * kPi;
            return cv::Point2f(700.0F + 125.0F * std::cos(angle),
                               360.0F + 125.0F * std::sin(angle));
        }, turns);
        require(fired, "a slow 1.2 s circle did not fire");
    }

    // Noisy loop: small tracker jitter must not break the detection.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        float turns = 0.0F;
        const bool fired = runCircle(engine, time, 45, [](float t) {
            const float angle = t / 0.8F * 2.0F * kPi;
            const float jitterX = 7.0F * std::sin(11.0F * t);
            const float jitterY = 6.0F * std::cos(13.0F * t);
            return cv::Point2f(700.0F + 128.0F * std::cos(angle) + jitterX,
                               360.0F + 128.0F * std::sin(angle) + jitterY);
        }, turns);
        require(fired, "a slightly noisy circle did not fire");
    }

    // Diagnostics: a wave reports a shape rejection instead of silence.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        GestureSnapshot snapshot;
        for (int i = 0; i < 40; ++i) {
            const float phase = static_cast<float>(time) / 0.8F * 2.0F * kPi;
            snapshot = engine.update(time, {
                makeHand(HandSide::Left, kNeutral, 240.0F, 360.0F),
                makeHand(HandSide::Right, kOpen, 700.0F + 150.0F * std::sin(phase),
                         360.0F),
            });
            time += 1.0 / 30.0;
        }
        require(!snapshot.circle.candidate,
                std::string("a back-and-forth wave was reported as a circle candidate (block=") +
                    toString(snapshot.circle.block) + ", turns=" +
                    std::to_string(snapshot.circle.turns) + ")");
        require(snapshot.circle.block != CircleBlock::None,
                "a back-and-forth wave did not report a circle gate reason");
    }
}

}  // namespace

int main() {
    try {
        testPostureClassification();
        testNeutralUnlock();
        testReleaseClassification();
        testFreezeAndPinchEvents();
        testLossHoldAndIdentity();
        testReleaseSurvivesUnknownGap();
        testFrozenReleaseIsConsumed();
        testBothOpenPalmsStillFreeze();
        testFrozenDualPinch();
        testSwappedFreezeAndPinch();
        testOneHandFreezeAndPinch();
        testUnlockRequiresContinuousVisibleHands();
        testExplicitRoleSwapMapsTrackedHands();
        testCircleGesture();
        testCircleGestureRealistic();
        testOneHandMode();
        std::cout << "Gesture state tests passed: posture, normalization, neutral unlock, "
                     "continuous unlock, explicit role mapping, trajectory release, "
                     "freeze/unfreeze, pinch, loss hold, identity, frozen-release consumption, "
                     "two-open-palm freeze without auto-thaw, frozen dual pinch "
                     "(orbit + local grab), role-swapped freeze/pinch, single-hand "
                     "freeze/pinch, "
                     "the circle gesture false-trigger cases, realistic irregular/slow/noisy "
                     "loops and one-hand mode.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Gesture state test failed: " << exception.what() << '\n';
        return 1;
    }
}
