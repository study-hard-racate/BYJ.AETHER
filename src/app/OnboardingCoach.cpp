#include "app/OnboardingCoach.h"

#include <algorithm>

namespace aether::app {

void OnboardingCoach::begin() {
    step_ = Step::RelaxHands;
    active_ = true;
}

void OnboardingCoach::beginIfPending(bool alreadyCompleted) {
    if (alreadyCompleted || active_) {
        return;
    }
    begin();
}

void OnboardingCoach::skip() {
    step_ = Step::Completed;
    active_ = false;
}

void OnboardingCoach::update(int signalMask) {
    if (!active_ || step_ == Step::Completed) {
        return;
    }
    if (!stepSatisfied(step_, signalMask)) {
        return;
    }
    advance();
}

void OnboardingCoach::advance() {
    step_ = static_cast<Step>(static_cast<int>(step_) + 1);
    if (step_ == Step::Completed) {
        active_ = false;
    }
}

int OnboardingCoach::stepIndex() const {
    return std::clamp(static_cast<int>(step_), 0, kStepCount);
}

float OnboardingCoach::progress() const {
    return static_cast<float>(stepIndex()) / static_cast<float>(kStepCount);
}

bool OnboardingCoach::stepSatisfied(Step step, int signalMask) {
    switch (step) {
        case Step::RelaxHands: return (signalMask & SignalUnlocked) != 0;
        case Step::Gather: return (signalMask & SignalGathering) != 0;
        case Step::Explode: return (signalMask & SignalExploded) != 0;
        case Step::FreezePinch:
            return (signalMask & (SignalFrozen | SignalPinched)) != 0;
        case Step::Completed: return false;
    }
    return false;
}

}  // namespace aether::app
