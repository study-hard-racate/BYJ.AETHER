#include "app/OnboardingCoach.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using aether::app::OnboardingCoach;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

constexpr int kUnlocked = OnboardingCoach::SignalUnlocked;
constexpr int kGathering = OnboardingCoach::SignalGathering;
constexpr int kExploded = OnboardingCoach::SignalExploded;
constexpr int kFrozen = OnboardingCoach::SignalFrozen;
constexpr int kPinched = OnboardingCoach::SignalPinched;

// A gathered-but-not-released frame carries both the level bit and nothing
// else, exactly like the worker bitmask.
void testFreshState() {
    OnboardingCoach coach;
    require(!coach.active(), "coach must stay hidden before the first run check");
    require(coach.step() == OnboardingCoach::Step::RelaxHands,
            "coach must start on the relax step");
    require(!coach.completed(), "a fresh coach is not completed");

    coach.update(kUnlocked | kGathering | kExploded | kFrozen);
    require(coach.step() == OnboardingCoach::Step::RelaxHands,
            "an inactive coach must ignore incoming signals");
}

void testFirstRunGate() {
    OnboardingCoach coach;
    coach.beginIfPending(true);
    require(!coach.active(), "completed onboarding must not pop again on launch");

    OnboardingCoach fresh;
    fresh.beginIfPending(false);
    require(fresh.active(), "first run must open the walkthrough");
    require(fresh.step() == OnboardingCoach::Step::RelaxHands,
            "first run opens on the relax step");
}

void testSequentialProgression() {
    OnboardingCoach coach;
    coach.begin();
    require(coach.stepIndex() == 0, "step index starts at zero");

    coach.update(0);
    require(coach.step() == OnboardingCoach::Step::RelaxHands,
            "no signal must not advance the walkthrough");

    // Out-of-order signals must never fast-forward the guide.
    coach.update(kExploded | kFrozen | kPinched | kGathering);
    require(coach.step() == OnboardingCoach::Step::RelaxHands,
            "gather/explode/freeze must not satisfy the unlock step");

    coach.update(kUnlocked);
    require(coach.step() == OnboardingCoach::Step::Gather,
            "unlock advances to the gather step");
    require(coach.active(), "walkthrough stays visible after the first step");

    coach.update(kUnlocked);
    require(coach.step() == OnboardingCoach::Step::Gather,
            "repeated unlock frames must not skip the gather step");

    coach.update(kUnlocked | kGathering);
    require(coach.step() == OnboardingCoach::Step::Explode,
            "gathering advances to the explode step");

    coach.update(kUnlocked);
    require(coach.step() == OnboardingCoach::Step::Explode,
            "releasing the fist without an explode event must not advance");

    coach.update(kUnlocked | kExploded);
    require(coach.step() == OnboardingCoach::Step::FreezePinch,
            "explode advances to the freeze/pinch step");
    require(coach.active(), "the last step is still visible");

    coach.update(kUnlocked | kFrozen);
    require(coach.completed(), "freeze completes the walkthrough");
    require(!coach.active(), "a completed walkthrough hides itself");
}

void testPinchAlternativeForLastStep() {
    OnboardingCoach coach;
    coach.begin();
    coach.update(kUnlocked);
    coach.update(kGathering);
    coach.update(kExploded);
    require(coach.step() == OnboardingCoach::Step::FreezePinch,
            "pinch path requires reaching the last step first");

    coach.update(kPinched);
    require(coach.completed(), "a left pinch also satisfies the last step");
}

void testSkipAndReopen() {
    OnboardingCoach coach;
    coach.begin();
    coach.update(kUnlocked);
    coach.skip();
    require(coach.completed(), "skip marks the walkthrough as completed");
    require(!coach.active(), "skip hides the walkthrough");

    coach.update(kUnlocked | kGathering);
    require(coach.completed(), "signals after skip must not restart the walkthrough");

    // Opening it again from the side panel restarts from the first step.
    coach.begin();
    require(coach.active(), "reopening shows the walkthrough again");
    require(coach.step() == OnboardingCoach::Step::RelaxHands,
            "reopening restarts at the relax step");
    require(!coach.completed(), "a reopened walkthrough is pending again");
}

void testProgress() {
    OnboardingCoach coach;
    coach.begin();
    require(coach.progress() == 0.0F, "progress starts at zero");
    coach.update(kUnlocked);
    require(coach.progress() > 0.24F && coach.progress() < 0.26F,
            "one finished step is a quarter of the walkthrough");
    coach.update(kGathering);
    coach.update(kExploded);
    coach.update(kFrozen);
    require(coach.progress() == 1.0F, "progress is full once completed");
    require(coach.stepIndex() == OnboardingCoach::kStepCount,
            "step index saturates at the step count");
}

}  // namespace

int main() {
    try {
        testFreshState();
        testFirstRunGate();
        testSequentialProgression();
        testPinchAlternativeForLastStep();
        testSkipAndReopen();
        testProgress();
        std::cout << "Onboarding coach tests passed: gated first run, in-order step "
                     "advancement, skip, reopen and completion.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Onboarding coach test failed: " << exception.what() << '\n';
        return 1;
    }
}
