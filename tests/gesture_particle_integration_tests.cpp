#include "gesture/GestureEngine.h"
#include "particles/ParticleWorld.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using aether::HandLandmarks;
using aether::particles::BallPhase;
using aether::particles::ParticleWorld;
using namespace aether::gesture;

struct Point {
    float x;
    float y;
};
using Shape = std::array<Point, 21>;

const Shape kNeutral{{
    {0, 70}, {-55, 55}, {-68, 40}, {-65, 28}, {-55, 18},
    {-45, 20}, {-46, -5}, {-43, -28}, {-36, -48},
    {-15, 0}, {-15, -25}, {-13, -45}, {-10, -62},
    {15, 2}, {15, -23}, {16, -43}, {20, -58},
    {45, 20}, {45, -4}, {47, -22}, {52, -38},
}};
const Shape kFist{{
    {0, 70}, {-55, 55}, {-60, 40}, {-35, 30}, {-20, 32},
    {-45, 20}, {-45, 5}, {-35, 8}, {-25, 10},
    {-15, 0}, {-15, -12}, {-5, -8}, {2, 5},
    {15, 2}, {15, -10}, {22, -3}, {25, 10},
    {45, 20}, {42, 5}, {34, 8}, {25, 15},
}};

HandLandmarks makeHand(HandSide side, const Shape& shape, float centerX) {
    HandLandmarks hand;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        hand.screen[i] = cv::Point3f(centerX + shape[i].x, 360.0F + shape[i].y, 0.0F);
        hand.world[i] = hand.screen[i] * 0.001F;
    }
    hand.handedness = side == HandSide::Right ? 0.95F : 0.05F;
    hand.confidence = 0.99F;
    return hand;
}

std::vector<HandLandmarks> handsFor(const Shape& right) {
    return {makeHand(HandSide::Left, kNeutral, 260.0F),
            makeHand(HandSide::Right, right, 740.0F)};
}

bool hasEvent(const GestureSnapshot& snapshot, GestureEventType type) {
    for (const GestureEvent& event : snapshot.events) {
        if (event.type == type) {
            return true;
        }
    }
    return false;
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Regression for the Qt Creator/JOM mixed-header ABI crash: GestureEngine emits
// the first non-empty event vector, which is consumed immediately by a
// ParticleWorld compiled against the same GestureSnapshot layout.
void testUnlockAndGatherCrossModuleEvents() {
    GestureEngine engine;
    ParticleWorld world(8000, 0xA37E2026U);
    double time = 0.0;
    bool sawUnlockEvent = false;
    for (int frame = 0; frame < 30 && !sawUnlockEvent; ++frame) {
        const GestureSnapshot snapshot = engine.update(time, handsFor(kNeutral));
        world.handleGestureEvents(snapshot.events, snapshot);
        sawUnlockEvent = hasEvent(snapshot, GestureEventType::Unlocked);
        time += 1.0 / 30.0;
    }
    require(sawUnlockEvent, "synthetic neutral sequence did not emit Unlocked");

    world.setPalmTargetWorld({0.0F, 0.0F, 0.0F}, true);
    bool sawGatherEvent = false;
    for (int frame = 0; frame < 15 && !sawGatherEvent; ++frame) {
        const GestureSnapshot snapshot = engine.update(time, handsFor(kFist));
        world.handleGestureEvents(snapshot.events, snapshot);
        sawGatherEvent = hasEvent(snapshot, GestureEventType::RightGatherStarted);
        time += 1.0 / 30.0;
    }
    require(sawGatherEvent, "confirmed fist did not emit RightGatherStarted");
    require(world.ball().phase == BallPhase::Gathering && !world.ball().members.empty(),
            "ParticleWorld did not consume the event emitted by GestureEngine");
    for (int step = 0; step < 30; ++step) {
        world.stepFixed();
    }
    require(world.stats().gatheredCount > 0,
            "cross-module gather event produced no gathered particles");
}

}  // namespace

int main() {
    try {
        testUnlockAndGatherCrossModuleEvents();
        std::cout << "Gesture-to-particle integration tests passed: Unlocked event delivery, "
                     "RightGatherStarted consumption and live gather state.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Gesture-to-particle integration test failed: " << exception.what() << '\n';
        return 1;
    }
}
