#include "gesture/GestureEngine.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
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

std::vector<HandLandmarks> pair(const Shape& right) {
    return {makeHand(HandSide::Left, kNeutral, 260.0F),
            makeHand(HandSide::Right, right, 740.0F)};
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double rank = std::ceil(q * static_cast<double>(values.size()));
    const std::size_t index = static_cast<std::size_t>(
        std::clamp(rank - 1.0, 0.0, static_cast<double>(values.size() - 1)));
    return values[index];
}

double unlock(GestureEngine& engine, double interval) {
    double time = 0.0;
    for (int i = 0; i < 30; ++i) {
        const GestureSnapshot snapshot = engine.update(time, pair(kNeutral));
        if (snapshot.unlocked) {
            return time;
        }
        time += interval;
    }
    throw std::runtime_error("synthetic neutral sequence did not unlock");
}

int gatherEventCount(const GestureSnapshot& snapshot) {
    return static_cast<int>(std::count_if(
        snapshot.events.begin(), snapshot.events.end(), [](const GestureEvent& event) {
            return event.type == GestureEventType::RightGatherStarted;
        }));
}

struct TrialResult {
    int events = 0;
    double confirmationSec = 0.0;
};

TrialResult sustainedFistTrial(double fps, double holdSec, int trial) {
    GestureConfig config;
    config.fistHoldSec = holdSec;
    GestureEngine engine(config);
    const double interval = 1.0 / fps;
    const double phase = interval * (0.35 + 0.10 * static_cast<double>(trial % 5));
    double time = unlock(engine, interval) + phase;
    const double firstFist = time;
    int events = 0;
    double confirmation = 0.0;
    const int frames = static_cast<int>(std::ceil(1.2 / interval));
    for (int frame = 0; frame < frames; ++frame) {
        const GestureSnapshot snapshot = engine.update(time, pair(kFist));
        const int added = gatherEventCount(snapshot);
        events += added;
        if (added > 0 && confirmation == 0.0) {
            confirmation = time - firstFist;
        }
        time += interval;
    }
    return {events, confirmation};
}

void requireNoiseAndShortHoldRejected(double fps, double holdSec) {
    const double interval = 1.0 / fps;
    GestureConfig config;
    config.fistHoldSec = holdSec;
    GestureEngine noise(config);
    double time = unlock(noise, interval) + interval;
    GestureSnapshot snapshot = noise.update(time, pair(kFist));
    require(gatherEventCount(snapshot) == 0, "single-frame fist noise fired an event");
    for (int i = 0; i < 20; ++i) {
        time += interval;
        snapshot = noise.update(time, pair(kNeutral));
        require(gatherEventCount(snapshot) == 0,
                "single-frame fist noise fired after returning neutral");
    }

    GestureEngine shortHold(config);
    time = unlock(shortHold, interval) + interval;
    const int frames = std::max(1, static_cast<int>(std::floor(holdSec / interval)) - 1);
    for (int i = 0; i < frames; ++i) {
        snapshot = shortHold.update(time, pair(kFist));
        require(gatherEventCount(snapshot) == 0, "fist fired before configured hold");
        time += interval;
    }
    for (int i = 0; i < 12; ++i) {
        snapshot = shortHold.update(time, pair(kNeutral));
        require(gatherEventCount(snapshot) == 0, "short fist fired during reset");
        time += interval;
    }
}

void requireDroppedFramesResetConfirmation(double fps, double holdSec) {
    const double interval = 1.0 / fps;
    GestureConfig config;
    config.fistHoldSec = holdSec;
    GestureEngine engine(config);
    double time = unlock(engine, interval) + interval;
    const int beforeGap = std::max(1, static_cast<int>(std::floor(holdSec / interval * 0.5)));
    for (int i = 0; i < beforeGap; ++i) {
        const GestureSnapshot snapshot = engine.update(time, pair(kFist));
        require(gatherEventCount(snapshot) == 0, "fist fired before dropped-frame gap");
        time += interval;
    }
    // Longer than lossHoldSec: the transient state and confirmation timer must
    // be cleared. Returning the hand starts a fresh confirmation window.
    time += 0.48;
    GestureSnapshot gap = engine.update(time, {});
    require(gatherEventCount(gap) == 0, "dropped frame produced an event");
    time += interval;
    const double returned = time;
    int events = 0;
    double firedAt = 0.0;
    for (int i = 0; i < 30; ++i) {
        const GestureSnapshot snapshot = engine.update(time, pair(kFist));
        const int added = gatherEventCount(snapshot);
        events += added;
        if (added > 0 && firedAt == 0.0) {
            firedAt = time;
        }
        time += interval;
    }
    require(events == 1, "return after dropped frames did not fire exactly once");
    require(firedAt - returned + 1.0e-6 >= holdSec,
            "dropped-frame recovery reused stale confirmation progress");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path outputPath;
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--output") {
                outputPath = argv[i + 1];
            }
        }
        std::ofstream csv;
        if (!outputPath.empty()) {
            if (!outputPath.parent_path().empty()) {
                std::filesystem::create_directories(outputPath.parent_path());
            }
            csv.open(outputPath);
            csv << "fist_hold_ms,fps,trials,success,missed,duplicate,confirmation_p50_ms,confirmation_p95_ms,early_or_duplicate\n";
        }
        std::cout << "hold_ms,fps,trials,success,missed,duplicate,p50_ms,p95_ms\n";
        const std::vector<double> holdsMs{180.0, 150.0, 120.0};
        const std::vector<double> rates{15.0, 24.0, 30.0};
        for (const double holdMs : holdsMs) {
            for (const double fps : rates) {
                const double holdSec = holdMs / 1000.0;
                requireNoiseAndShortHoldRejected(fps, holdSec);
                requireDroppedFramesResetConfirmation(fps, holdSec);
                std::vector<double> confirmations;
                int success = 0;
                int missed = 0;
                int duplicate = 0;
                int invalidTiming = 0;
                constexpr int kTrials = 60;
                for (int trial = 0; trial < kTrials; ++trial) {
                    const TrialResult result = sustainedFistTrial(fps, holdSec, trial);
                    if (result.events == 0) {
                        ++missed;
                    } else if (result.events > 1) {
                        ++duplicate;
                    } else {
                        ++success;
                        confirmations.push_back(result.confirmationSec * 1000.0);
                        if (result.confirmationSec + 1.0e-6 < holdSec) {
                            ++invalidTiming;
                        }
                    }
                }
                require(missed == 0 && duplicate == 0 && invalidTiming == 0 &&
                            success == kTrials,
                        "sustained synthetic fist failed timing invariants");
                const double p50 = percentile(confirmations, 0.50);
                const double p95 = percentile(confirmations, 0.95);
                std::cout << std::fixed << std::setprecision(0) << holdMs << ',' << fps << ','
                          << kTrials << ',' << success << ',' << missed << ',' << duplicate << ','
                          << std::setprecision(2) << p50 << ',' << p95 << '\n';
                if (csv.is_open()) {
                    csv << std::fixed << std::setprecision(0) << holdMs << ',' << fps << ','
                        << kTrials << ',' << success << ',' << missed << ',' << duplicate << ','
                        << std::setprecision(2) << p50 << ',' << p95 << ",0\n";
                }
            }
        }
        std::cout << "Synthetic gesture timing experiment passed. These are controlled replay results, "
                     "not a substitute for the planned human-subject trial.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Gesture timing experiment failed: " << exception.what() << '\n';
        return 1;
    }
}
