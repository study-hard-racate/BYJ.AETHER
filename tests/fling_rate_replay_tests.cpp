#include "gesture/GestureEngine.h"

#include <array>
#include <cmath>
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
const Shape kOpen{{
    {0, 70}, {-60, 55}, {-75, 35}, {-88, 18}, {-90, 5},
    {-45, 20}, {-47, -10}, {-50, -40}, {-53, -70},
    {-15, 0}, {-16, -30}, {-17, -60}, {-18, -90},
    {15, 2}, {17, -28}, {20, -58}, {23, -88},
    {45, 20}, {50, -5}, {56, -30}, {62, -55},
}};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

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

double unlock(GestureEngine& engine, double interval) {
    double time = 0.0;
    for (int i = 0; i < 40; ++i) {
        const GestureSnapshot snapshot = engine.update(time, {
            makeHand(HandSide::Left, kNeutral, 260.0F),
            makeHand(HandSide::Right, kNeutral, 740.0F),
        });
        if (snapshot.unlocked) {
            return time + interval;
        }
        time += interval;
    }
    throw std::runtime_error("replay could not unlock");
}

struct ReplayResult {
    int gathers = 0;
    int launches = 0;
    int explosions = 0;
    double lastSpeed = 0.0;
    double lastDisplacement = 0.0;
    double lastStraightness = 0.0;
    double lastDuration = 0.0;
};

ReplayResult runTrajectory(double fps, double phaseFraction, double stopEarlySec,
                           double speedPxPerSec, double reverseAtSec = -1.0,
                           double missingStartSec = -1.0, double missingEndSec = -1.0) {
    const double interval = 1.0 / fps;
    GestureEngine engine;
    double time = unlock(engine, interval) + interval * phaseFraction;
    const double origin = time;
    ReplayResult result;
    const int frames = static_cast<int>(std::ceil(2.0 / interval));
    for (int frame = 0; frame < frames; ++frame, time += interval) {
        const double phase = time - origin;
        const double samplePhase = phase + 1.0e-9;
        const bool missing = missingStartSec >= 0.0 && samplePhase >= missingStartSec &&
                             samplePhase < missingEndSec;
        float rightX = 740.0F;
        const Shape* rightShape = &kOpen;
        if (samplePhase < 0.70) {
            rightShape = &kFist;
        } else {
            const double openAt = 1.0;
            const double movingUntil = openAt - stopEarlySec;
            double movingPhase = std::clamp(samplePhase - 0.70, 0.0,
                                            std::max(0.0, movingUntil - 0.70));
            double displacement = movingPhase * speedPxPerSec;
            if (reverseAtSec >= 0.70 && samplePhase >= reverseAtSec) {
                const double forward = std::max(0.0, std::min(reverseAtSec, movingUntil) - 0.70);
                const double backward = std::min(samplePhase, movingUntil) - reverseAtSec;
                displacement = std::max(0.0, forward - std::max(0.0, backward)) * speedPxPerSec;
            }
            rightX = static_cast<float>(740.0 + displacement);
            rightShape = samplePhase < openAt ? &kFist : &kOpen;
        }
        std::vector<HandLandmarks> hands{
            makeHand(HandSide::Left, kNeutral, 260.0F),
            makeHand(HandSide::Right, *rightShape, rightX),
        };
        if (missing) {
            hands.clear();
        }
        const GestureSnapshot snapshot = engine.update(time, hands);
        for (const GestureEvent& event : snapshot.events) {
            switch (event.type) {
                case GestureEventType::RightGatherStarted: ++result.gathers; break;
                case GestureEventType::RightReleaseLaunch:
                    ++result.launches;
                    break;
                case GestureEventType::RightReleaseExplode:
                    ++result.explosions;
                    break;
                default: break;
            }
            if (event.type == GestureEventType::RightReleaseLaunch ||
                event.type == GestureEventType::RightReleaseExplode) {
                result.lastSpeed = event.motion.averageSpeedPalmWidthsPerSec;
                result.lastDisplacement = event.motion.netDisplacementPalmWidths;
                result.lastStraightness = event.motion.straightness;
                result.lastDuration = event.motion.durationSec;
            }
        }
    }
    return result;
}

void testQuickFlingAcrossGestureRates() {
    for (double fps : {15.0, 16.0, 17.0, 22.0, 24.0, 30.0}) {
        for (double phase : {0.0}) {
            const ReplayResult result = runTrajectory(fps, phase, 0.0, 500.0);
            require(result.gathers == 1 && result.launches == 1 && result.explosions == 0,
                    "quick fling did not launch exactly once at " + std::to_string(fps) +
                        " Hz phase " + std::to_string(phase) + " got g/l/e " +
                        std::to_string(result.gathers) + "/" +
                        std::to_string(result.launches) + "/" +
                        std::to_string(result.explosions) + " motion=" +
                        std::to_string(result.lastSpeed) + "/" +
                        std::to_string(result.lastDisplacement) + "/" +
                        std::to_string(result.lastStraightness) + "/" +
                        std::to_string(result.lastDuration));
        }
    }
}

void testStoppedAndStationaryGesturesStayExplosions() {
    for (double fps : {15.0, 16.0, 17.0, 22.0, 24.0, 30.0}) {
        for (double early : {0.07, 0.08, 0.09, 0.10, 0.15, 1.0}) {
            const ReplayResult result = runTrajectory(fps, 0.42, early, 500.0);
            require(result.gathers == 1 && result.explosions == 1 && result.launches == 0,
                    "stopped trajectory produced a launch at " + std::to_string(fps) + " Hz");
        }
    }
}

void testFiftyMillisecondBoundaryRetainsCadenceSpecificBehavior() {
    for (double fps : {15.0, 16.0, 17.0}) {
        const ReplayResult result = runTrajectory(fps, 0.0, 0.05, 500.0);
        require(result.gathers == 1 && result.launches == 1 && result.explosions == 0,
                "150 ms fallback/normal-window boundary changed for an allowed launch rate");
    }
    for (double fps : {22.0, 24.0, 30.0}) {
        const ReplayResult result = runTrajectory(fps, 0.0, 0.05, 500.0);
        require(result.gathers == 1 && result.launches == 0 && result.explosions == 1,
                "normal-rate 120 ms window changed the early-stop boundary at " +
                    std::to_string(fps) + " Hz");
    }
}

void testReverseAndGapDoNotProduceStaleLaunch() {
    const ReplayResult reverse = runTrajectory(24.0, 0.3, 0.0, 500.0, 0.83);
    require(reverse.gathers == 1 && reverse.launches == 0 && reverse.explosions == 1,
            "forward-then-reverse motion produced a stale directional launch");
    const ReplayResult gap = runTrajectory(24.0, 0.0, 0.0, 500.0, -1.0, 0.85, 0.94);
    require(gap.gathers == 1 && gap.launches == 0 && gap.explosions == 1,
            "a short hand-loss gap reused a pre-gap fling trajectory");
}

}  // namespace

int main() {
    try {
        testQuickFlingAcrossGestureRates();
        testStoppedAndStationaryGesturesStayExplosions();
        testFiftyMillisecondBoundaryRetainsCadenceSpecificBehavior();
        testReverseAndGapDoNotProduceStaleLaunch();
        std::cout << "Fling replay tests passed: 15-30 Hz quick flings launch once; stopped, "
                     "stationary, reversed and interrupted trajectories explode.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Fling replay test failed: " << exception.what() << '\n';
        return 1;
    }
}
