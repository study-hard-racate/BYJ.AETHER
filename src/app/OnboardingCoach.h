#pragma once

namespace aether::app {

// Widget-free first-run walkthrough. The coach only consumes a bitmask of
// interaction signals sampled from the gesture engine, so the overlay UI and
// the unit tests share exactly one progression rule. Every step advances only
// on the action it asks for, which keeps the guide honest: nothing moves
// forward unless the user actually performed the gesture.
class OnboardingCoach {
public:
    enum class Step {
        RelaxHands = 0,
        Gather = 1,
        Explode = 2,
        FreezePinch = 3,
        Completed = 4,
    };

    enum Signal : int {
        SignalUnlocked = 1 << 0,
        SignalGathering = 1 << 1,
        SignalExploded = 1 << 2,
        SignalFrozen = 1 << 3,
        SignalPinched = 1 << 4,
    };

    static constexpr int kStepCount = 4;

    // Restarts from the first step. Used by the side-panel entry point.
    void begin();
    // Starts the walkthrough on first run only.
    void beginIfPending(bool alreadyCompleted);
    void skip();
    void update(int signalMask);

    Step step() const { return step_; }
    int stepIndex() const;
    bool active() const { return active_; }
    bool completed() const { return step_ == Step::Completed; }
    float progress() const;

    static bool stepSatisfied(Step step, int signalMask);

private:
    void advance();

    Step step_ = Step::RelaxHands;
    bool active_ = false;
};

}  // namespace aether::app
