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

    // The right hand opens while frozen: no release may be emitted, and the two
    // open palms now thaw the scene instead of leaving it stuck in the freeze.
    bool thawedByOpenPalms = false;
    for (int i = 0; i < 7; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 820.0F, 360.0F),
        });
        thawedByOpenPalms =
            thawedByOpenPalms || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        require(!hasEvent(snapshot, GestureEventType::RightReleaseLaunch) &&
                    !hasEvent(snapshot, GestureEventType::RightReleaseExplode),
                "right-hand release was emitted while scene was frozen");
        time += 1.0 / 30.0;
    }
    require(thawedByOpenPalms, "two open palms did not thaw the frozen scene");

    // A left fist now confirms the thaw: the scene stays idle and the release is
    // still never replayed.
    bool stayedIdle = true;
    for (int i = 0; i < 8; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kFist, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 820.0F, 360.0F),
        });
        stayedIdle = stayedIdle && snapshot.mode == InteractionMode::Idle;
        require(!hasEvent(snapshot, GestureEventType::RightReleaseLaunch) &&
                    !hasEvent(snapshot, GestureEventType::RightReleaseExplode),
                "consumed frozen release was emitted after unfreeze");
        time += 1.0 / 30.0;
    }
    require(stayedIdle, "the scene left the idle state after the thaw");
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

void testPrayerBridge() {
    // Two open palms facing each other must never be read as the freeze pose,
    // and the bridge may only engage after the hold threshold.
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    bool sawFreeze = false;
    bool sawCompressed = false;
    int compressedFrame = -1;
    GestureSnapshot snapshot;
    for (int i = 0; i < 15; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 400.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 470.0F, 360.0F),
        });
        sawFreeze = sawFreeze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        if (hasEvent(snapshot, GestureEventType::PrayerCompressed)) {
            sawCompressed = true;
            if (compressedFrame < 0) {
                compressedFrame = i;
            }
        }
        time += 1.0 / 30.0;
    }
    require(!sawFreeze, "two open palms facing each other were misread as a freeze");
    require(sawCompressed, "prayer bridge never engaged");
    require(compressedFrame >= 7, "prayer bridge engaged before the hold threshold");
    require(snapshot.prayer.active && snapshot.prayer.compression > 0.05F,
            "prayer bridge did not charge while held");
    require(snapshot.mode == InteractionMode::Idle,
            "prayer bridge must not borrow the gather or freeze mode");

    bool sawReleased = false;
    for (int i = 0; i < 8; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 220.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 780.0F, 360.0F),
        });
        sawReleased = sawReleased || hasEvent(snapshot, GestureEventType::PrayerReleased);
        time += 1.0 / 30.0;
    }
    require(sawReleased && !snapshot.prayer.active,
            "separating the palms did not release the bridge");

    // Distance gate: open palms far apart must not engage the bridge.
    GestureEngine gapEngine;
    time = 0.0;
    unlockEngine(gapEngine, time);
    for (int i = 0; i < 15; ++i) {
        snapshot = gapEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        require(!hasEvent(snapshot, GestureEventType::PrayerCompressed),
                "prayer bridge engaged for palms that are far apart");
        time += 1.0 / 30.0;
    }

    // Duration gate: a brief close pass must not engage the bridge.
    GestureEngine brushEngine;
    time = 0.0;
    unlockEngine(brushEngine, time);
    for (int i = 0; i < 5; ++i) {
        brushEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 400.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 470.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    bool brushed = false;
    for (int i = 0; i < 10; ++i) {
        snapshot = brushEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        brushed = brushed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(!brushed, "a brief close pass triggered the prayer bridge");

    // Exclusivity: a frozen scene keeps priority over the bridge.
    GestureEngine frozenEngine;
    time = 0.0;
    unlockEngine(frozenEngine, time);
    for (int i = 0; i < 8; ++i) {
        snapshot = frozenEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    require(snapshot.mode == InteractionMode::Frozen,
            "prayer exclusivity test could not freeze the scene");
    // New priority rule: palms meeting while frozen thaw the scene and bridge
    // directly, so no fist is needed first.
    bool compressedAfterThaw = false;
    bool thawedForBridge = false;
    for (int i = 0; i < 15; ++i) {
        snapshot = frozenEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 400.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 470.0F, 360.0F),
        });
        thawedForBridge = thawedForBridge || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        compressedAfterThaw =
            compressedAfterThaw || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(thawedForBridge, "palms meeting while frozen did not thaw the scene");
    require(compressedAfterThaw, "a frozen scene could not turn into the bridge");
    require(snapshot.mode == InteractionMode::Idle,
            "the scene stayed frozen after the bridge formed");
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

// Real feedback case: pressing the palms together used to fall below the old
// 0.30 palm-width floor and never engaged. Touching palms must now work.
void testPrayerBridgeTouchingPalms() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    bool compressed = false;
    GestureSnapshot snapshot;
    for (int i = 0; i < 14; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 458.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 470.0F, 360.0F),
        });
        compressed = compressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
        if (i == 3) {
            require(snapshot.prayer.candidate && snapshot.prayer.block == PrayerBlock::None,
                    "touching palms were not even a bridge candidate");
            require(snapshot.prayer.holdProgress > 0.01F && snapshot.prayer.holdProgress < 0.99F,
                    "bridge hold progress did not advance while the palms were pressed");
            require(snapshot.prayer.gapPalmWidths < 0.30F,
                    "the touching-palm test pose is not actually below the old floor");
        }
    }
    require(compressed, "palms pressed together never engaged the bridge");
    require(snapshot.prayer.active, "the bridge did not stay active while the palms stayed together");
    require(!hasEvent(snapshot, GestureEventType::LeftFreeze),
            "touching open palms were misread as a freeze");

    // Fingers squeezed neutral is acceptable too: pressing palms flattens the
    // finger spread enough that the classifier can drop to Neutral.
    GestureEngine neutralEngine;
    time = 0.0;
    unlockEngine(neutralEngine, time);
    bool neutralCompressed = false;
    for (int i = 0; i < 14; ++i) {
        snapshot = neutralEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 462.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 474.0F, 360.0F),
        });
        neutralCompressed =
            neutralCompressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(neutralCompressed, "palm against neutral palm never engaged the bridge");
}

void testPrayerBridgeDiagnostics() {
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    // Palms far apart: distance gate is reported, not silently ignored.
    GestureSnapshot snapshot;
    for (int i = 0; i < 6; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 260.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 740.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    require(snapshot.prayer.block == PrayerBlock::Distance,
            "far-apart palms did not report the distance gate");
    require(!snapshot.prayer.candidate, "far-apart palms were treated as a candidate");

    // Open palm against a fist: posture gate.
    GestureEngine fistEngine;
    time = 0.0;
    unlockEngine(fistEngine, time);
    for (int i = 0; i < 6; ++i) {
        snapshot = fistEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 458.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 470.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    require(snapshot.prayer.block == PrayerBlock::Posture ||
                snapshot.prayer.block == PrayerBlock::Gathering,
            "fist next to an open palm did not report a posture/gather gate");
    require(!snapshot.prayer.active, "a fist engaged the bridge");

    // Only one hand in frame: after the short-loss grace the hands gate reports.
    GestureEngine singleEngine;
    time = 0.0;
    unlockEngine(singleEngine, time);
    for (int i = 0; i < 24; ++i) {
        snapshot = singleEngine.update(time, {makeHand(HandSide::Left, kOpen, 458.0F, 360.0F)});
        time += 1.0 / 30.0;
    }
    require(snapshot.prayer.block == PrayerBlock::MissingHands,
            std::string("a single palm did not report the missing-hands gate (block=") +
                toString(snapshot.prayer.block) +
                ", gap=" + std::to_string(snapshot.prayer.gapPalmWidths) + ")");
    require(!snapshot.prayer.active, "a single palm engaged the bridge");
    require(std::string(toString(PrayerBlock::Distance)) == "bring palms together",
            "diagnostics label for the distance gate changed unexpectedly");
}

void testPrayerBridgeShortHandLoss() {
    // Bridging while one palm is occluded by the other: a short loss must not
    // cancel the pose, a long loss must release it.
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);

    GestureSnapshot snapshot;
    bool compressed = false;
    for (int i = 0; i < 5; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 458.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 470.0F, 360.0F),
        });
        compressed = compressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(snapshot.prayer.candidate, "bridge candidate was not formed before the loss");

    // One palm hidden by the other for ~0.13 s: the hold must survive it.
    for (int i = 0; i < 4; ++i) {
        snapshot = engine.update(time, {makeHand(HandSide::Left, kOpen, 458.0F, 360.0F)});
        compressed = compressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
        require(snapshot.prayer.block == PrayerBlock::None,
                "a short occlusion broke the bridge candidacy");
    }

    for (int i = 0; i < 8; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 458.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 470.0F, 360.0F),
        });
        compressed = compressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(compressed, "the bridge did not engage across a short occlusion");
    require(snapshot.prayer.active, "the bridge dropped right after engaging");

    // Still active through another short loss while holding.
    for (int i = 0; i < 5; ++i) {
        snapshot = engine.update(time, {makeHand(HandSide::Left, kOpen, 458.0F, 360.0F)});
        time += 1.0 / 30.0;
        require(snapshot.prayer.active, "a short occlusion released the active bridge");
    }

    // Long loss: the palm is really gone, so the charge releases. The window is
    // the 0.65 s grace doubled to 1.3 s because the palms were in the approach zone.
    bool released = false;
    for (int i = 0; i < 45; ++i) {
        snapshot = engine.update(time, {makeHand(HandSide::Left, kOpen, 458.0F, 360.0F)});
        released = released || hasEvent(snapshot, GestureEventType::PrayerReleased);
        time += 1.0 / 30.0;
    }
    require(released && !snapshot.prayer.active,
            "a long single-hand loss did not release the bridge");
}

void testPrayerFreezePriority() {
    // (a) Opening the palm while the other hand is already close must not freeze:
    // the bridge has priority inside the approach zone.
    GestureEngine nearEngine;
    double time = 0.0;
    unlockEngine(nearEngine, time);
    bool frozeWhileApproaching = false;
    bool bridged = false;
    GestureSnapshot snapshot;
    for (int i = 0; i < 12; ++i) {
        snapshot = nearEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 430.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 620.0F, 360.0F),
        });
        frozeWhileApproaching =
            frozeWhileApproaching || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    for (int i = 0; i < 12; ++i) {
        snapshot = nearEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 448.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 472.0F, 360.0F),
        });
        bridged = bridged || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        frozeWhileApproaching =
            frozeWhileApproaching || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(!frozeWhileApproaching,
            "opening a palm while the other hand is close still froze the scene");
    require(bridged && snapshot.prayer.active,
            "palms brought together after an open palm did not form the bridge");

    // (b) Already frozen, then the palms meet: thaw automatically and bridge, with
    // no fist required from the user.
    GestureEngine thawEngine;
    time = 0.0;
    unlockEngine(thawEngine, time);
    for (int i = 0; i < 10; ++i) {
        snapshot = thawEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 240.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 760.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    require(snapshot.mode == InteractionMode::Frozen,
            "the lone open palm did not freeze the scene");
    bool thawed = false;
    bool thawedBridge = false;
    for (int i = 0; i < 16; ++i) {
        snapshot = thawEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 450.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 474.0F, 360.0F),
        });
        thawed = thawed || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        thawedBridge = thawedBridge || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(thawed, "palms meeting while frozen did not thaw the scene");
    require(thawedBridge && snapshot.prayer.active,
            "a frozen scene could not turn into the bridge directly");
    require(snapshot.mode == InteractionMode::Idle,
            "the scene stayed frozen after the bridge formed");

    // (c) The original freeze semantics survive: one lone open palm still freezes.
    GestureEngine loneEngine;
    time = 0.0;
    unlockEngine(loneEngine, time);
    bool loneFroze = false;
    for (int i = 0; i < 10; ++i) {
        snapshot = loneEngine.update(time, {makeHand(HandSide::Left, kOpen, 240.0F, 360.0F)});
        loneFroze = loneFroze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        time += 1.0 / 30.0;
    }
    require(loneFroze && snapshot.mode == InteractionMode::Frozen,
            "a lone open palm no longer freezes the scene");

    // And an open palm far from a fist stays a freeze, not a bridge.
    GestureEngine farFistEngine;
    time = 0.0;
    unlockEngine(farFistEngine, time);
    bool farFroze = false;
    bool farBridged = false;
    for (int i = 0; i < 12; ++i) {
        snapshot = farFistEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 240.0F, 360.0F),
            makeHand(HandSide::Right, kFist, 780.0F, 360.0F),
        });
        farFroze = farFroze || hasEvent(snapshot, GestureEventType::LeftFreeze);
        farBridged = farBridged || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(farFroze && !farBridged,
            "an open palm with a distant fist changed freeze semantics");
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

void testPrayerOcclusionTolerance() {
    // (a) An active bridge must survive the other palm being completely hidden
    // for ~0.6 s, which is what pressing the palms together actually looks like.
    GestureEngine engine;
    double time = 0.0;
    unlockEngine(engine, time);
    GestureSnapshot snapshot;
    bool compressed = false;
    for (int i = 0; i < 12; ++i) {
        snapshot = engine.update(time, {
            makeHand(HandSide::Left, kOpen, 450.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 474.0F, 360.0F),
        });
        compressed = compressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(compressed && snapshot.prayer.active, "the bridge did not engage before the occlusion");

    for (int i = 0; i < 18; ++i) {
        snapshot = engine.update(time, {makeHand(HandSide::Left, kOpen, 450.0F, 360.0F)});
        time += 1.0 / 30.0;
        require(snapshot.prayer.active,
                "a 0.6 s occlusion of the second palm dropped the bridge");
    }
    for (int i = 0; i < 40; ++i) {
        snapshot = engine.update(time, {makeHand(HandSide::Left, kOpen, 450.0F, 360.0F)});
        time += 1.0 / 30.0;
    }
    require(!snapshot.prayer.active,
            "a permanently lost palm never released the bridge");

    // (b) Frozen, approached once, then the second palm is occluded while the
    // remaining one holds the touching pose: thaw and bridge anyway.
    GestureEngine thawEngine;
    time = 0.0;
    unlockEngine(thawEngine, time);
    for (int i = 0; i < 10; ++i) {
        snapshot = thawEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 240.0F, 360.0F),
            makeHand(HandSide::Right, kNeutral, 760.0F, 360.0F),
        });
        time += 1.0 / 30.0;
    }
    require(snapshot.mode == InteractionMode::Frozen, "the scene did not freeze first");

    // Approach zone entry (gap ~1.2 palms): two open palms thaw the freeze right
    // away now, and the pose stays a prayer candidate until the palms close.
    bool thawed = false;
    for (int i = 0; i < 6; ++i) {
        snapshot = thawEngine.update(time, {
            makeHand(HandSide::Left, kOpen, 450.0F, 360.0F),
            makeHand(HandSide::Right, kOpen, 560.0F, 360.0F),
        });
        thawed = thawed || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        time += 1.0 / 30.0;
    }
    require(thawed, "two open palms in the approach zone did not thaw the scene");
    require(snapshot.prayer.block == PrayerBlock::Distance ||
                snapshot.prayer.block == PrayerBlock::None,
            "the approach zone was not recognised before the occlusion");

    // Second palm disappears while the first keeps the touching pose.
    bool bridgedWhileHidden = false;
    for (int i = 0; i < 30; ++i) {
        snapshot = thawEngine.update(time, {makeHand(HandSide::Left, kOpen, 450.0F, 360.0F)});
        thawed = thawed || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
        bridgedWhileHidden =
            bridgedWhileHidden || hasEvent(snapshot, GestureEventType::PrayerCompressed);
        time += 1.0 / 30.0;
    }
    require(bridgedWhileHidden, "an occluded prayer pose did not form the bridge");
}

void testPrayerBeatsFreezeAtAnyDistance() {
    // Two open palms are a prayer intent regardless of the gap: the freeze must
    // never fire while both palms are open, even at 2.5+ palm widths (the field
    // report froze the scene before the user could reach the approach zone).
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        bool froze = false;
        GestureSnapshot snapshot;
        for (int i = 0; i < 18; ++i) {
            snapshot = engine.update(time, {
                makeHand(HandSide::Left, kOpen, 250.0F, 360.0F),
                makeHand(HandSide::Right, kOpen, 1040.0F, 360.0F),
            });
            froze = froze || hasEvent(snapshot, GestureEventType::LeftFreeze);
            time += 1.0 / 30.0;
        }
        require(!froze && snapshot.mode == InteractionMode::Idle,
                "two open palms far apart still froze the scene");
        require(snapshot.prayer.block == PrayerBlock::Distance,
                "a wide open-palm pose is not reported as a prayer candidate");
        require(!snapshot.prayer.active, "a wide open-palm pose formed the bridge");
    }

    // The same pose, hands together, still builds the bridge.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        bool compressed = false;
        GestureSnapshot snapshot;
        for (int i = 0; i < 12; ++i) {
            snapshot = engine.update(time, {
                makeHand(HandSide::Left, kOpen, 452.0F, 360.0F),
                makeHand(HandSide::Right, kOpen, 476.0F, 360.0F),
            });
            compressed = compressed || hasEvent(snapshot, GestureEventType::PrayerCompressed);
            time += 1.0 / 30.0;
        }
        require(compressed && snapshot.prayer.active,
                "two open palms close together did not build the bridge");
    }

    // One open palm with a fist on the other side keeps the freeze semantics.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        bool froze = false;
        GestureSnapshot snapshot;
        for (int i = 0; i < 12; ++i) {
            snapshot = engine.update(time, {
                makeHand(HandSide::Left, kOpen, 250.0F, 360.0F),
                makeHand(HandSide::Right, kFist, 900.0F, 360.0F),
            });
            froze = froze || hasEvent(snapshot, GestureEventType::LeftFreeze);
            time += 1.0 / 30.0;
        }
        require(froze && snapshot.mode == InteractionMode::Frozen,
                "an open palm with a distant fist no longer freezes");
    }

    // A frozen scene thaws as soon as the second open palm appears, even far away.
    {
        GestureEngine engine;
        double time = 0.0;
        unlockEngine(engine, time);
        GestureSnapshot snapshot;
        for (int i = 0; i < 12; ++i) {
            snapshot = engine.update(time, {makeHand(HandSide::Left, kOpen, 250.0F, 360.0F)});
            time += 1.0 / 30.0;
        }
        require(snapshot.mode == InteractionMode::Frozen, "the scene did not freeze first");
        bool thawed = false;
        for (int i = 0; i < 10; ++i) {
            snapshot = engine.update(time, {
                makeHand(HandSide::Left, kOpen, 250.0F, 360.0F),
                makeHand(HandSide::Right, kOpen, 1040.0F, 360.0F),
            });
            thawed = thawed || hasEvent(snapshot, GestureEventType::LeftUnfreeze);
            time += 1.0 / 30.0;
        }
        require(thawed && snapshot.mode == InteractionMode::Idle,
                "a second open palm did not thaw the frozen scene");
        require(snapshot.prayer.block != PrayerBlock::Frozen,
                "a thawed wide prayer pose still reports the frozen gate");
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
        testUnlockRequiresContinuousVisibleHands();
        testExplicitRoleSwapMapsTrackedHands();
        testPrayerBridge();
        testPrayerBridgeTouchingPalms();
        testPrayerBridgeDiagnostics();
        testPrayerBridgeShortHandLoss();
        testCircleGesture();
        testPrayerFreezePriority();
        testPrayerOcclusionTolerance();
        testPrayerBeatsFreezeAtAnyDistance();
        testCircleGestureRealistic();
        testOneHandMode();
        std::cout << "Gesture state tests passed: posture, normalization, neutral unlock, "
                     "continuous unlock, explicit role mapping, trajectory release, "
                     "freeze/unfreeze, pinch, loss hold, identity, frozen-release consumption, "
                     "the prayer bridge gates, touching-palm engagement, bridge diagnostics, "
                     "short single-hand loss tolerance, freeze/bridge priority, occlusion "
                     "tolerance during the prayer pose, two-open-palm priority over the "
                     "freeze at any distance, "
                     "the circle gesture false-trigger cases, realistic irregular/slow/noisy "
                     "loops and one-hand mode.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Gesture state test failed: " << exception.what() << '\n';
        return 1;
    }
}
