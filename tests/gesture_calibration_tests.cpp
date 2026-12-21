#include "gesture/GestureCalibration.h"
#include "gesture/HandPosture.h"
#include "particles/ParticleWorld.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aether::gesture;
using aether::particles::ParticleWorld;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

HandFeatures makeFeatures(float meanTip, float thumbTip, float indexTip,
                          float pinchDistance, int extended, int curled,
                          int otherExtended) {
    HandFeatures features;
    features.palmWidthPx = 100.0F;
    features.meanTipToPalmRatio = meanTip;
    features.thumbTipToPalmRatio = thumbTip;
    features.indexTipToPalmRatio = indexTip;
    features.pinchDistanceRatio = pinchDistance;
    features.extendedFingerCount = extended;
    features.curledFingerCount = curled;
    features.otherExtendedFingerCount = otherExtended;
    features.fingerStraightness = {0.92F, 0.94F, 0.93F, 0.90F};
    return features;
}

CalibrationDataset personalDataset() {
    CalibrationDataset dataset;
    for (int i = 0; i < 14; ++i) {
        const float wave = static_cast<float>(i % 4) * 0.008F;
        CalibrationSample fist;
        fist.meanTipToPalmRatio = 0.70F + wave;
        fist.thumbTipToPalmRatio = 0.84F + wave * 0.5F;
        fist.indexTipToPalmRatio = 0.68F;
        fist.pinchDistanceRatio = 0.44F;
        fist.fingerStraightness = {0.66F, 0.64F, 0.62F, 0.60F};
        fist.extendedFingerCount = 0;
        fist.curledFingerCount = 4;
        fist.otherExtendedFingerCount = 0;
        dataset.fistSamples.push_back(fist);

        CalibrationSample open;
        open.meanTipToPalmRatio = 0.92F + wave * 0.5F;
        open.thumbTipToPalmRatio = 0.68F + wave * 0.5F;
        open.indexTipToPalmRatio = 0.96F;
        open.pinchDistanceRatio = 0.73F + wave;
        open.fingerStraightness = {0.93F, 0.95F, 0.94F, 0.91F};
        open.extendedFingerCount = 4;
        open.curledFingerCount = 0;
        open.otherExtendedFingerCount = 3;
        dataset.openSamples.push_back(open);

        CalibrationSample pinch;
        pinch.meanTipToPalmRatio = 0.91F;
        pinch.thumbTipToPalmRatio = 0.56F + wave * 0.4F;
        pinch.indexTipToPalmRatio = 0.82F;
        pinch.pinchDistanceRatio = 0.32F + wave * 0.6F;
        pinch.fingerStraightness = {0.76F, 0.91F, 0.92F, 0.90F};
        pinch.extendedFingerCount = 2;
        pinch.curledFingerCount = 1;
        pinch.otherExtendedFingerCount = 2;
        dataset.pinchSamples.push_back(pinch);
    }
    return dataset;
}

void testCalibrationNudgesThresholdsAndFixesPersonalPoses() {
    const GestureConfig defaults;
    const CalibrationDataset dataset = personalDataset();
    const CalibrationResult result = calibrateGestureThresholds(dataset, defaults);
    require(result.valid, "complete dataset was rejected");
    require(result.config.fistMeanTipToPalmRatioMax > defaults.fistMeanTipToPalmRatioMax,
            "fist threshold did not move toward the personal samples");
    require(result.config.openMeanTipToPalmRatioMin < defaults.openMeanTipToPalmRatioMin,
            "open threshold did not move toward the personal samples");
    require(result.config.pinchEnterRatio > defaults.pinchEnterRatio,
            "pinch threshold did not move toward the personal samples");
    require(result.config.pinchExitRatio > result.config.pinchEnterRatio &&
                result.config.pinchExitRatio - result.config.pinchEnterRatio >= 0.08F,
            "pinch hysteresis collapsed after calibration");
    require(result.config.openMeanTipToPalmRatioMin -
                    result.config.fistMeanTipToPalmRatioMax >=
                0.159F,
            "fist/open thresholds overlap after calibration");
    require(result.summary.find("pinch") != std::string::npos,
            "calibration summary is missing pinch thresholds");

    const HandFeatures personalFist = makeFeatures(0.72F, 0.84F, 0.68F, 0.44F,
                                                    0, 4, 0);
    require(classifyHandPosture(personalFist, HandPosture::Unknown, defaults) ==
                HandPosture::Neutral,
            "test setup expected the default fist boundary to misclassify the personal fist");
    require(classifyHandPosture(personalFist, HandPosture::Unknown, result.config) ==
                HandPosture::Fist,
            "calibrated fist threshold did not accept the personal fist");

    const HandFeatures personalOpen = makeFeatures(0.915F, 0.68F, 0.96F, 0.78F,
                                                    4, 0, 3);
    require(classifyHandPosture(personalOpen, HandPosture::Unknown, defaults) !=
                HandPosture::Open,
            "test setup expected the default open boundary to reject the personal open hand");
    require(classifyHandPosture(personalOpen, HandPosture::Unknown, result.config) ==
                HandPosture::Open,
            "calibrated open threshold did not accept the personal open hand");

    HandFeatures personalPinch = makeFeatures(0.91F, 0.56F, 0.82F, 0.365F,
                                              2, 1, 2);
    personalPinch.fingerStraightness = {0.76F, 0.91F, 0.92F, 0.90F};
    require(classifyHandPosture(personalPinch, HandPosture::Unknown, defaults) !=
                HandPosture::Pinch,
            "test setup expected the default pinch boundary to reject the personal pinch");
    require(classifyHandPosture(personalPinch, HandPosture::Unknown, result.config) ==
                HandPosture::Pinch,
            "calibrated pinch threshold did not accept the personal pinch");
}

void testIncompleteDatasetStaysInvalid() {
    CalibrationDataset dataset = personalDataset();
    dataset.pinchSamples.resize(7);
    const CalibrationResult result = calibrateGestureThresholds(dataset);
    require(!result.valid && !result.warning.empty(),
            "incomplete calibration dataset should not alter thresholds");
    require(result.config.fistMeanTipToPalmRatioMax ==
                GestureConfig{}.fistMeanTipToPalmRatioMax,
            "invalid calibration modified the default thresholds");
}

void testCaptureSessionReplacesOnlyTargetGesture() {
    GestureCalibrationSession session;
    GestureSnapshot snapshot;
    snapshot.right.observed = true;
    snapshot.right.active = true;
    snapshot.right.features = makeFeatures(0.92F, 0.68F, 0.96F, 0.74F, 4, 0, 3);
    const CaptureStatus started = session.startCapture(HandPosture::Open, 10.0);
    require(started.capturing && started.target == HandPosture::Open,
            "capture session did not start");
    CaptureStatus status = started;
    for (int frame = 0; frame <= 50; ++frame) {
        status = session.update(10.0 + static_cast<double>(frame) / 30.0, snapshot);
        if (status.finished) {
            break;
        }
    }
    require(status.finished && status.acceptedSamples >=
                                GestureCalibrationSession::kMinSamplesPerGesture,
            "capture session did not collect enough stable open-hand samples");
    require(session.dataset().count(HandPosture::Open) == status.acceptedSamples &&
                session.dataset().count(HandPosture::Fist) == 0,
            "capture session wrote samples to the wrong gesture");
    require(!session.ready(), "session should still require fist and pinch samples");
}

GestureSnapshot openSnapshot(const HandFeatures& rightFeatures,
                             const HandFeatures* leftFeatures = nullptr) {
    GestureSnapshot snapshot;
    snapshot.right.observed = true;
    snapshot.right.active = true;
    snapshot.right.features = rightFeatures;
    if (leftFeatures != nullptr) {
        snapshot.left.observed = true;
        snapshot.left.active = true;
        snapshot.left.features = *leftFeatures;
    }
    return snapshot;
}

void testStableCaptureRejectsWrongFrameAndIdenticalValuesRemainValid() {
    GestureCalibrationSession session;
    const HandFeatures open = makeFeatures(0.92F, 0.68F, 0.96F, 0.74F, 4, 0, 3);
    session.startCapture(HandPosture::Open, 0.0);
    CaptureStatus status;
    int frame = 0;
    while (session.dataset().count(HandPosture::Open) < 12 && frame < 80) {
        status = session.update(static_cast<double>(frame) / 30.0, openSnapshot(open));
        ++frame;
    }
    require(session.dataset().count(HandPosture::Open) >= 12,
            "identical normalized features were rejected after stable history");
    require(status.rejectedSamples >= 2,
            "three-frame stability window did not reject its warm-up frames");
    const int before = session.dataset().count(HandPosture::Open);
    const int rejectedBefore = status.rejectedSamples;

    // One obviously different but still structurally plausible open hand must
    // not enter the dataset.
    const HandFeatures wrong = makeFeatures(0.80F, 1.05F, 1.10F, 0.58F, 4, 0, 3);
    status = session.update(static_cast<double>(frame++) / 30.0, openSnapshot(wrong));
    require(status.rejectedThisFrame && status.rejectedSamples == rejectedBefore + 1,
            "single wrong pose frame was not rejected");
    require(session.dataset().count(HandPosture::Open) == before,
            "single wrong pose frame changed the captured samples");
}

void testMadGateUsesMinimumToleranceAndRejectsSustainedOutlier() {
    GestureCalibrationSession session;
    session.startCapture(HandPosture::Open, 0.0);
    const HandFeatures open = makeFeatures(0.92F, 0.68F, 0.96F, 0.74F, 4, 0, 3);
    int frame = 0;
    while (session.dataset().count(HandPosture::Open) < 10) {
        session.update(static_cast<double>(frame++) / 30.0, openSnapshot(open));
    }
    const int before = session.dataset().count(HandPosture::Open);
    const HandFeatures outlier = makeFeatures(0.80F, 0.70F, 0.97F, 0.73F, 4, 0, 3);
    CaptureStatus status;
    for (int i = 0; i < 3; ++i) {
        status = session.update(static_cast<double>(frame++) / 30.0,
                                openSnapshot(outlier));
        require(status.rejectedThisFrame, "outlier was accepted during stability warm-up");
    }
    require(status.rejectReason == CaptureStatus::RejectReason::Outlier,
            "stable history did not apply the MAD outlier gate");
    require(session.dataset().count(HandPosture::Open) == before,
            "MAD outlier changed the accepted sample set");

    // All-identical history has zero MAD; the minimum tolerance must still let
    // a normal sub-threshold variation through rather than rejecting everything.
    const HandFeatures smallChange =
        makeFeatures(0.94F, 0.69F, 0.965F, 0.745F, 4, 0, 3);
    for (int i = 0; i < 3; ++i) {
        status = session.update(static_cast<double>(frame++) / 30.0,
                                openSnapshot(smallChange));
    }
    require(status.acceptedThisFrame,
            "zero-MAD history rejected a small in-tolerance feature change");
}

void testLockedHandIgnoresOtherHandInterference() {
    GestureCalibrationSession session;
    session.startCapture(HandPosture::Open, 0.0);
    const HandFeatures right = makeFeatures(0.92F, 0.68F, 0.96F, 0.74F, 4, 0, 3);
    const HandFeatures left = makeFeatures(1.05F, 0.72F, 1.08F, 0.82F, 4, 0, 3);
    int frame = 0;
    while (session.dataset().count(HandPosture::Open) < 8) {
        session.update(static_cast<double>(frame++) / 30.0, openSnapshot(right));
    }
    const int before = session.dataset().count(HandPosture::Open);
    GestureSnapshot leftOnly;
    leftOnly.left.observed = true;
    leftOnly.left.active = true;
    leftOnly.left.features = left;
    const CaptureStatus missingRight =
        session.update(static_cast<double>(frame++) / 30.0, leftOnly);
    require(missingRight.rejectedThisFrame &&
                missingRight.rejectReason ==
                    CaptureStatus::RejectReason::LockedHandUnavailable,
            "locked hand did not pause when only the interfering hand remained");
    require(session.dataset().count(HandPosture::Open) == before,
            "another hand was sampled after the capture hand had been locked");

    HandFeatures second = right;
    second.meanTipToPalmRatio = 0.925F;
    CaptureStatus resumed;
    for (int i = 0; i < 3; ++i) {
        resumed = session.update(static_cast<double>(frame++) / 30.0,
                                 openSnapshot(second, &left));
    }
    require(resumed.acceptedThisFrame,
            "locked hand did not restart its stability window and resume after returning");
    const CalibrationSample& saved = session.dataset().openSamples.back();
    require(std::abs(saved.meanTipToPalmRatio - second.meanTipToPalmRatio) < 0.02F &&
                saved.meanTipToPalmRatio < left.meanTipToPalmRatio - 0.05F,
            "capture switched from the locked hand to the other hand");
}

void testInsufficientRecapturePreservesPreviousGestureSamples() {
    GestureCalibrationSession session;
    const CalibrationDataset previous = personalDataset();
    session.setDataset(previous);
    const CalibrationResult before = session.result();
    require(before.valid, "test setup requires a valid previous profile");
    session.startCapture(HandPosture::Open, 0.0);
    const HandFeatures open = makeFeatures(0.92F, 0.68F, 0.96F, 0.74F, 4, 0, 3);
    CaptureStatus status;
    for (int frame = 0; frame <= 50; ++frame) {
        if (frame < 5) {
            status = session.update(static_cast<double>(frame) / 30.0,
                                    openSnapshot(open));
        } else {
            GestureSnapshot missing;
            status = session.update(static_cast<double>(frame) / 30.0, missing);
        }
        if (status.finished) {
            break;
        }
    }
    require(status.finished && status.acceptedSamples <
                                  GestureCalibrationSession::kMinSamplesPerGesture,
            "test setup failed to finish with too few valid samples");
    require(status.preservedPreviousSamples,
            "failed recapture did not report preservation of previous samples");
    require(session.dataset().count(HandPosture::Open) ==
                previous.count(HandPosture::Open),
            "failed recapture replaced the previous valid gesture samples");
    const CalibrationResult after = session.result();
    require(after.valid && after.config.fistMeanTipToPalmRatioMax ==
                               before.config.fistMeanTipToPalmRatioMax &&
                after.config.openMeanTipToPalmRatioMin ==
                    before.config.openMeanTipToPalmRatioMin,
            "failed recapture changed the previous calibrated configuration");
}

void testAmbiguousAndUnreliableHandsPauseCapture() {
    GestureCalibrationSession session;
    session.startCapture(HandPosture::Open, 0.0);
    const HandFeatures open = makeFeatures(0.92F, 0.68F, 0.96F, 0.74F, 4, 0, 3);
    CaptureStatus ambiguous = session.update(0.0, openSnapshot(open, &open));
    require(ambiguous.rejectedThisFrame &&
                ambiguous.rejectReason == CaptureStatus::RejectReason::AmbiguousHand,
            "equally plausible hands were not treated as identity ambiguity");

    HandFeatures unreliable = open;
    unreliable.palmWidthPx = 0.0F;
    CaptureStatus invalid = session.update(0.1, openSnapshot(unreliable));
    require(invalid.rejectedThisFrame &&
                invalid.rejectReason == CaptureStatus::RejectReason::UnreliableLandmarks,
            "invalid landmarks were not rejected with a reliability reason");
}

void testDensityOrbAndFlingTuningAffectSimulation() {
    ParticleWorld world(8000, 123U);
    world.setDensityScale(0.50F);
    require(world.activeParticleCount() == 2500 && world.stats().ambientCount == 2500,
            "density tuning did not resize the active particle pool");
    world.setDensityScale(1.40F);
    world.stepFixed();
    require(world.activeParticleCount() == 7000 && world.stats().ambientCount == 7000,
            "density increase did not activate additional ambient particles");

    GestureSnapshot snapshot;
    GestureEvent gather;
    gather.type = GestureEventType::RightGatherStarted;
    ParticleWorld small(2000, 77U);
    ParticleWorld large(2000, 77U);
    small.setOrbSizeScale(0.75F);
    large.setOrbSizeScale(1.35F);
    for (ParticleWorld* candidate : {&small, &large}) {
        candidate->setPalmTargetWorld({0.0F, 0.0F, 0.0F}, true);
        candidate->handleGestureEvents({gather}, snapshot);
        for (int i = 0; i < 70; ++i) {
            candidate->stepFixed();
        }
    }
    const auto radius = [](const ParticleWorld& candidate) {
        double sum = 0.0;
        for (const int index : candidate.ball().members) {
            sum += cv::norm(candidate.particles()[static_cast<std::size_t>(index)].position);
        }
        return sum / static_cast<double>(candidate.ball().members.size());
    };
    require(radius(large) > radius(small) * 1.45,
            "orb size tuning did not change the gathered sphere radius");

    ParticleWorld slow(2000, 9U);
    ParticleWorld fast(2000, 9U);
    slow.setFlingSensitivity(0.70F);
    fast.setFlingSensitivity(1.60F);
    for (ParticleWorld* candidate : {&slow, &fast}) {
        candidate->setPalmTargetWorld({0.0F, 0.0F, 0.0F}, true);
        candidate->handleGestureEvents({gather}, snapshot);
        for (int i = 0; i < 40; ++i) {
            candidate->stepFixed();
        }
        GestureEvent launch;
        launch.type = GestureEventType::RightReleaseLaunch;
        launch.motion.valid = true;
        launch.motion.directionPxPerSec = {520.0F, -100.0F};
        launch.motion.averageSpeedPalmWidthsPerSec = 3.8F;
        candidate->handleGestureEvents({launch}, snapshot);
        for (int i = 0; i < 10; ++i) {
            candidate->stepFixed();
        }
    }
    require(fast.ball().center[0] > slow.ball().center[0] + 0.08F,
            "fling sensitivity did not change launch velocity");
}

}  // namespace

int main() {
    try {
        testCalibrationNudgesThresholdsAndFixesPersonalPoses();
        testIncompleteDatasetStaysInvalid();
        testCaptureSessionReplacesOnlyTargetGesture();
        testStableCaptureRejectsWrongFrameAndIdenticalValuesRemainValid();
        testMadGateUsesMinimumToleranceAndRejectsSustainedOutlier();
        testLockedHandIgnoresOtherHandInterference();
        testInsufficientRecapturePreservesPreviousGestureSamples();
        testAmbiguousAndUnreliableHandsPauseCapture();
        testDensityOrbAndFlingTuningAffectSimulation();
        std::cout << "Gesture calibration tests passed: conservative thresholds, personal poses, "
                     "sample capture and live simulation tuning.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Gesture calibration test failed: " << exception.what() << '\n';
        return 1;
    }
}
