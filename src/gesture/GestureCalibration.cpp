#include "gesture/GestureCalibration.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace aether::gesture {
namespace {

float quantile(std::vector<float> values, float q) {
    if (values.empty()) {
        return 0.0F;
    }
    std::sort(values.begin(), values.end());
    const float position = std::clamp(q, 0.0F, 1.0F) *
                           static_cast<float>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    const float fraction = position - static_cast<float>(lower);
    return values[lower] + (values[upper] - values[lower]) * fraction;
}

std::vector<float> collect(const std::vector<CalibrationSample>& samples,
                           float CalibrationSample::*member) {
    std::vector<float> values;
    values.reserve(samples.size());
    for (const CalibrationSample& sample : samples) {
        values.push_back(sample.*member);
    }
    return values;
}

float blendedThreshold(float defaultThreshold, float measuredThreshold,
                       float boundsLow, float boundsHigh, float measuredWeight = 0.74F) {
    const float blended = defaultThreshold +
                          (measuredThreshold - defaultThreshold) * measuredWeight;
    return std::clamp(blended, boundsLow, boundsHigh);
}

float clampAround(float defaultValue, float value, float below, float above,
                  float absoluteLow, float absoluteHigh) {
    return std::clamp(value, std::max(absoluteLow, defaultValue - below),
                      std::min(absoluteHigh, defaultValue + above));
}

bool validFeatures(const HandFeatures& features) {
    return features.palmWidthPx > 1.0F && features.meanTipToPalmRatio > 0.0F &&
           features.fingerStraightness[0] > 0.05F &&
           std::isfinite(features.meanTipToPalmRatio) &&
           std::isfinite(features.thumbTipToPalmRatio) &&
           std::isfinite(features.pinchDistanceRatio);
}

CalibrationSample sampleFromFeatures(const HandFeatures& features) {
    CalibrationSample sample;
    sample.meanTipToPalmRatio = features.meanTipToPalmRatio;
    sample.thumbTipToPalmRatio = features.thumbTipToPalmRatio;
    sample.indexTipToPalmRatio = features.indexTipToPalmRatio;
    sample.pinchDistanceRatio = features.pinchDistanceRatio;
    sample.fingerStraightness = features.fingerStraightness;
    sample.extendedFingerCount = features.extendedFingerCount;
    sample.curledFingerCount = features.curledFingerCount;
    sample.otherExtendedFingerCount = features.otherExtendedFingerCount;
    return sample;
}

std::array<float, 4> stabilityVector(const HandFeatures& features) {
    return {features.meanTipToPalmRatio, features.thumbTipToPalmRatio,
            features.indexTipToPalmRatio, features.pinchDistanceRatio};
}

std::array<float, 4> stabilityVector(const CalibrationSample& sample) {
    return {sample.meanTipToPalmRatio, sample.thumbTipToPalmRatio,
            sample.indexTipToPalmRatio, sample.pinchDistanceRatio};
}

float maximumChange(const HandFeatures& previous, const HandFeatures& current) {
    const std::array<float, 4> before = stabilityVector(previous);
    const std::array<float, 4> after = stabilityVector(current);
    float change = 0.0F;
    for (std::size_t i = 0; i < before.size(); ++i) {
        change = std::max(change, std::abs(after[i] - before[i]));
    }
    return change;
}

// A robust MAD gate begins only after a small history exists. Minimum tolerances
// keep zero-MAD histories from rejecting ordinary sub-centimetre variations.
bool isOutlier(const HandFeatures& features,
               const std::vector<CalibrationSample>& samples) {
    constexpr std::size_t kMinimumHistory = 5;
    if (samples.size() < kMinimumHistory) {
        return false;
    }
    const std::array<float, 4> current = stabilityVector(features);
    const std::array<float, 4> minimumTolerance{{0.035F, 0.045F, 0.045F, 0.040F}};
    float normalizedDeviation = 0.0F;
    for (std::size_t dimension = 0; dimension < current.size(); ++dimension) {
        std::vector<float> values;
        values.reserve(samples.size());
        for (const CalibrationSample& sample : samples) {
            values.push_back(stabilityVector(sample)[dimension]);
        }
        const float center = quantile(values, 0.50F);
        std::vector<float> absoluteDeviations;
        absoluteDeviations.reserve(values.size());
        for (const float value : values) {
            absoluteDeviations.push_back(std::abs(value - center));
        }
        const float mad = quantile(absoluteDeviations, 0.50F);
        const float robustSigma = std::max(minimumTolerance[dimension], 1.4826F * mad);
        normalizedDeviation = std::max(
            normalizedDeviation, std::abs(current[dimension] - center) / robustSigma);
    }
    return normalizedDeviation > 3.0F;
}

bool plausibleFor(HandPosture target, const HandFeatures& features,
                  const GestureConfig& baseline) {
    switch (target) {
        case HandPosture::Fist:
            return features.meanTipToPalmRatio <= baseline.fistMeanTipToPalmRatioMax + 0.22F &&
                   features.extendedFingerCount <= 1 && features.curledFingerCount >= 2;
        case HandPosture::Open:
            return features.meanTipToPalmRatio >= baseline.openMeanTipToPalmRatioMin - 0.22F &&
                   features.extendedFingerCount >= 2;
        case HandPosture::Pinch:
            return features.pinchDistanceRatio <= baseline.pinchExitRatio + 0.22F &&
                   features.otherExtendedFingerCount >= 1 &&
                   features.indexTipToPalmRatio >= 0.42F &&
                   features.thumbTipToPalmRatio >= 0.28F;
        default:
            return false;
    }
}

float targetScore(HandPosture target, const HandFeatures& features) {
    switch (target) {
        case HandPosture::Fist:
            return -1.20F * features.meanTipToPalmRatio -
                   0.35F * features.thumbTipToPalmRatio +
                   0.10F * static_cast<float>(features.curledFingerCount) -
                   0.12F * static_cast<float>(features.extendedFingerCount);
        case HandPosture::Open:
            return 0.85F * features.meanTipToPalmRatio +
                   0.35F * features.thumbTipToPalmRatio +
                   0.09F * static_cast<float>(features.extendedFingerCount);
        case HandPosture::Pinch:
            return -2.10F * features.pinchDistanceRatio +
                   0.10F * static_cast<float>(features.otherExtendedFingerCount) +
                   0.18F * features.indexTipToPalmRatio +
                   0.12F * features.thumbTipToPalmRatio;
        default:
            return -std::numeric_limits<float>::infinity();
    }
}

}  // namespace

int CalibrationDataset::count(HandPosture posture) const {
    switch (posture) {
        case HandPosture::Fist: return static_cast<int>(fistSamples.size());
        case HandPosture::Open: return static_cast<int>(openSamples.size());
        case HandPosture::Pinch: return static_cast<int>(pinchSamples.size());
        default: return 0;
    }
}

void CalibrationDataset::clear() {
    fistSamples.clear();
    openSamples.clear();
    pinchSamples.clear();
}

CalibrationThresholds thresholdsFromConfig(const GestureConfig& config) {
    CalibrationThresholds thresholds;
    thresholds.fistMeanTipToPalmRatioMax = config.fistMeanTipToPalmRatioMax;
    thresholds.fistThumbTipToPalmRatioMax = config.fistThumbTipToPalmRatioMax;
    thresholds.openMeanTipToPalmRatioMin = config.openMeanTipToPalmRatioMin;
    thresholds.openThumbTipToPalmRatioMin = config.openThumbTipToPalmRatioMin;
    thresholds.pinchEnterRatio = config.pinchEnterRatio;
    thresholds.pinchExitRatio = config.pinchExitRatio;
    thresholds.pinchIndexTipToPalmRatioMin = config.pinchIndexTipToPalmRatioMin;
    thresholds.pinchThumbTipToPalmRatioMin = config.pinchThumbTipToPalmRatioMin;
    return thresholds;
}

std::string calibrationSummary(const CalibrationThresholds& thresholds) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(2)
           << "fist<=" << thresholds.fistMeanTipToPalmRatioMax
           << " open>=" << thresholds.openMeanTipToPalmRatioMin
           << " pinch<=" << thresholds.pinchEnterRatio
           << "/" << thresholds.pinchExitRatio;
    return stream.str();
}

CalibrationResult calibrateGestureThresholds(const CalibrationDataset& dataset,
                                             const GestureConfig& baseline) {
    CalibrationResult result;
    result.dataset = dataset;
    result.config = baseline;
    result.thresholds = thresholdsFromConfig(baseline);
    const int minimum = GestureCalibrationSession::kMinSamplesPerGesture;
    if (dataset.count(HandPosture::Fist) < minimum ||
        dataset.count(HandPosture::Open) < minimum ||
        dataset.count(HandPosture::Pinch) < minimum) {
        result.warning = "not enough samples for all three gestures";
        return result;
    }

    const std::vector<float> fistMean = collect(dataset.fistSamples,
                                                &CalibrationSample::meanTipToPalmRatio);
    const std::vector<float> fistThumb = collect(dataset.fistSamples,
                                                 &CalibrationSample::thumbTipToPalmRatio);
    const std::vector<float> openMean = collect(dataset.openSamples,
                                                &CalibrationSample::meanTipToPalmRatio);
    const std::vector<float> openThumb = collect(dataset.openSamples,
                                                 &CalibrationSample::thumbTipToPalmRatio);
    const std::vector<float> openPinchDistance = collect(dataset.openSamples,
                                                         &CalibrationSample::pinchDistanceRatio);
    const std::vector<float> pinchDistance = collect(dataset.pinchSamples,
                                                     &CalibrationSample::pinchDistanceRatio);
    const std::vector<float> pinchIndex = collect(dataset.pinchSamples,
                                                  &CalibrationSample::indexTipToPalmRatio);
    const std::vector<float> pinchThumb = collect(dataset.pinchSamples,
                                                  &CalibrationSample::thumbTipToPalmRatio);

    const float fistMeanMeasured = std::max(quantile(fistMean, 0.50F) + 0.060F,
                                            quantile(fistMean, 0.75F) + 0.030F);
    const float fistThumbMeasured = std::max(quantile(fistThumb, 0.50F) + 0.070F,
                                             quantile(fistThumb, 0.75F) + 0.025F);
    const float openMeanMeasured = quantile(openMean, 0.50F) -
                                   std::max(0.050F, (quantile(openMean, 0.75F) -
                                                     quantile(openMean, 0.25F)) * 0.55F);
    const float openThumbMeasured = quantile(openThumb, 0.25F) - 0.075F;

    float fistMeanMax = blendedThreshold(baseline.fistMeanTipToPalmRatioMax,
                                         fistMeanMeasured,
                                         baseline.fistMeanTipToPalmRatioMax - 0.14F,
                                         baseline.fistMeanTipToPalmRatioMax + 0.16F);
    fistMeanMax = std::clamp(fistMeanMax, 0.54F, 0.88F);
    const float fistThumbMax = clampAround(
        baseline.fistThumbTipToPalmRatioMax,
        blendedThreshold(baseline.fistThumbTipToPalmRatioMax, fistThumbMeasured, -10.0F, 10.0F),
        0.22F, 0.18F, 0.62F, 1.12F);
    float openMeanMin = std::clamp(
        blendedThreshold(baseline.openMeanTipToPalmRatioMin, openMeanMeasured,
                         baseline.openMeanTipToPalmRatioMin - 0.16F,
                         baseline.openMeanTipToPalmRatioMin + 0.18F),
        0.82F, 1.18F);
    // Keep a clear corridor between the two poses even when a person's open
    // hand is unusually compact.
    if (openMeanMin - fistMeanMax < 0.16F) {
        const float midpoint = (openMeanMin + fistMeanMax) * 0.5F;
        fistMeanMax = std::max(0.52F, midpoint - 0.08F);
        openMeanMin = std::min(1.20F, midpoint + 0.08F);
    }
    const float openThumbMin = clampAround(
        baseline.openThumbTipToPalmRatioMin,
        blendedThreshold(baseline.openThumbTipToPalmRatioMin, openThumbMeasured, -10.0F, 10.0F),
        0.20F, 0.20F, 0.34F, 0.82F);

    const float pinchMedian = quantile(pinchDistance, 0.50F);
    const float pinchSpread = std::max(0.065F, quantile(pinchDistance, 0.70F) -
                                                  quantile(pinchDistance, 0.30F));
    float pinchEnterMeasured = pinchMedian + pinchSpread * 1.05F;
    const float openPinchLow = quantile(openPinchDistance, 0.15F);
    if (openPinchLow > pinchMedian + 0.08F) {
        pinchEnterMeasured = std::min(pinchEnterMeasured, openPinchLow - 0.055F);
    }
    const float pinchEnter = std::clamp(
        blendedThreshold(baseline.pinchEnterRatio, pinchEnterMeasured,
                         baseline.pinchEnterRatio - 0.11F,
                         baseline.pinchEnterRatio + 0.15F),
        0.22F, 0.56F);
    const float baselineGap = std::max(0.08F, baseline.pinchExitRatio - baseline.pinchEnterRatio);
    const float measuredGap = std::max(baselineGap, 0.075F + pinchEnter * 0.26F);
    const float pinchExit = std::min(0.78F, pinchEnter + std::clamp(measuredGap, 0.08F, 0.19F));

    const float pinchIndexMin = clampAround(
        baseline.pinchIndexTipToPalmRatioMin,
        blendedThreshold(baseline.pinchIndexTipToPalmRatioMin,
                         quantile(pinchIndex, 0.20F) - 0.105F,
                         -10.0F, 10.0F),
        0.22F, 0.16F, 0.42F, 0.88F);
    const float pinchThumbMin = clampAround(
        baseline.pinchThumbTipToPalmRatioMin,
        blendedThreshold(baseline.pinchThumbTipToPalmRatioMin,
                         quantile(pinchThumb, 0.20F) - 0.100F,
                         -10.0F, 10.0F),
        0.22F, 0.16F, 0.24F, 0.68F);

    result.config.fistMeanTipToPalmRatioMax = fistMeanMax;
    result.config.fistThumbTipToPalmRatioMax = fistThumbMax;
    result.config.openMeanTipToPalmRatioMin = openMeanMin;
    result.config.openThumbTipToPalmRatioMin = openThumbMin;
    result.config.pinchEnterRatio = pinchEnter;
    result.config.pinchExitRatio = pinchExit;
    result.config.pinchIndexTipToPalmRatioMin = pinchIndexMin;
    result.config.pinchThumbTipToPalmRatioMin = pinchThumbMin;
    result.thresholds = thresholdsFromConfig(result.config);
    result.summary = calibrationSummary(result.thresholds);
    result.valid = true;
    return result;
}

GestureCalibrationSession::GestureCalibrationSession(GestureConfig baseline)
    : baseline_(baseline) {}

void GestureCalibrationSession::setDataset(const CalibrationDataset& dataset) {
    dataset_ = dataset;
}

void GestureCalibrationSession::clear() {
    dataset_.clear();
    capturing_ = false;
    target_ = HandPosture::Unknown;
    previousTargetSamples_.clear();
    rejectedCounts_ = {0, 0, 0};
    resetStability();
}

int GestureCalibrationSession::targetIndex() const {
    switch (target_) {
        case HandPosture::Fist: return 0;
        case HandPosture::Open: return 1;
        case HandPosture::Pinch: return 2;
        default: return -1;
    }
}

void GestureCalibrationSession::resetStability() {
    lockedSlot_ = -1;
    stableFrames_ = 0;
    previousFeatures_ = {};
    hasPreviousFeatures_ = false;
}

void GestureCalibrationSession::reject(CaptureStatus& status,
                                       CaptureStatus::RejectReason reason) const {
    status.rejectedThisFrame = true;
    status.rejectReason = reason;
}

bool GestureCalibrationSession::ready() const {
    return dataset_.count(HandPosture::Fist) >= kMinSamplesPerGesture &&
           dataset_.count(HandPosture::Open) >= kMinSamplesPerGesture &&
           dataset_.count(HandPosture::Pinch) >= kMinSamplesPerGesture;
}

int GestureCalibrationSession::rejectedCount(HandPosture posture) const {
    const int index = posture == HandPosture::Fist
                          ? 0
                          : posture == HandPosture::Open ? 1
                                                         : posture == HandPosture::Pinch ? 2 : -1;
    return index >= 0 ? rejectedCounts_[static_cast<std::size_t>(index)] : 0;
}

std::vector<CalibrationSample>* GestureCalibrationSession::targetSamples() {
    switch (target_) {
        case HandPosture::Fist: return &dataset_.fistSamples;
        case HandPosture::Open: return &dataset_.openSamples;
        case HandPosture::Pinch: return &dataset_.pinchSamples;
        default: return nullptr;
    }
}

const std::vector<CalibrationSample>* GestureCalibrationSession::targetSamples() const {
    switch (target_) {
        case HandPosture::Fist: return &dataset_.fistSamples;
        case HandPosture::Open: return &dataset_.openSamples;
        case HandPosture::Pinch: return &dataset_.pinchSamples;
        default: return nullptr;
    }
}

CaptureStatus GestureCalibrationSession::startCapture(HandPosture target, double timestampSec) {
    CaptureStatus status;
    target_ = target;
    if (target != HandPosture::Fist && target != HandPosture::Open &&
        target != HandPosture::Pinch) {
        target_ = HandPosture::Unknown;
        return status;
    }
    std::vector<CalibrationSample>* samples = targetSamples();
    previousTargetSamples_ = *samples;
    samples->clear();
    const int index = targetIndex();
    if (index >= 0 && index < static_cast<int>(rejectedCounts_.size())) {
        rejectedCounts_[static_cast<std::size_t>(index)] = 0;
    }
    resetStability();
    capturing_ = true;
    captureStartSec_ = timestampSec;
    status.capturing = true;
    status.target = target;
    status.progress = 0.0;
    status.acceptedSamples = 0;
    return status;
}

CaptureStatus GestureCalibrationSession::update(double timestampSec,
                                                const GestureSnapshot& snapshot) {
    CaptureStatus status;
    status.target = target_;
    if (!capturing_) {
        return status;
    }
    status.capturing = true;
    status.progress = std::clamp((timestampSec - captureStartSec_) / kCaptureDurationSec,
                                 0.0, 1.0);

    const std::array<const HandSnapshot*, 2> hands{&snapshot.left, &snapshot.right};
    const std::array<int, 2> slots{0, 1};
    int visibleHands = 0;
    int reliableHands = 0;
    const HandSnapshot* selected = nullptr;
    int selectedSlot = -1;

    if (lockedSlot_ >= 0) {
        const HandSnapshot* locked = hands[static_cast<std::size_t>(lockedSlot_)];
        if (locked->observed && locked->active && !locked->recentlyLost) {
            ++visibleHands;
        }
        if (locked->observed && locked->active && !locked->recentlyLost &&
            validFeatures(locked->features)) {
            ++reliableHands;
            selected = locked;
            selectedSlot = lockedSlot_;
        }
    } else {
        struct Candidate {
            const HandSnapshot* hand = nullptr;
            int slot = -1;
            bool plausible = false;
            float score = -std::numeric_limits<float>::infinity();
        };
        std::vector<Candidate> candidates;
        for (std::size_t i = 0; i < hands.size(); ++i) {
            const HandSnapshot* hand = hands[i];
            if (!hand->observed || !hand->active || hand->recentlyLost) {
                continue;
            }
            ++visibleHands;
            if (!validFeatures(hand->features)) {
                continue;
            }
            ++reliableHands;
            Candidate candidate;
            candidate.hand = hand;
            candidate.slot = slots[i];
            candidate.plausible = plausibleFor(target_, hand->features, baseline_);
            candidate.score = targetScore(target_, hand->features);
            if (candidate.plausible) {
                candidates.push_back(candidate);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& lhs, const Candidate& rhs) { return lhs.score > rhs.score; });
        if (candidates.size() >= 2 &&
            candidates[0].score - candidates[1].score < 0.12F) {
            reject(status, CaptureStatus::RejectReason::AmbiguousHand);
        } else if (!candidates.empty()) {
            lockedSlot_ = candidates[0].slot;
            selected = candidates[0].hand;
            selectedSlot = lockedSlot_;
        }
    }
    status.observedHands = visibleHands;

    if (!status.rejectedThisFrame && selected == nullptr) {
        if (lockedSlot_ >= 0) {
            reject(status, visibleHands == 0
                               ? CaptureStatus::RejectReason::LockedHandUnavailable
                               : reliableHands == 0
                                     ? CaptureStatus::RejectReason::UnreliableLandmarks
                                     : CaptureStatus::RejectReason::LockedHandUnavailable);
        } else if (visibleHands == 0) {
            reject(status, CaptureStatus::RejectReason::NoHand);
        } else if (reliableHands == 0) {
            reject(status, CaptureStatus::RejectReason::UnreliableLandmarks);
        } else {
            reject(status, CaptureStatus::RejectReason::PostureMismatch);
        }
        stableFrames_ = 0;
        hasPreviousFeatures_ = false;
    }

    if (!status.rejectedThisFrame && selected != nullptr) {
        // Recheck plausibility for the locked path. The default classifier is
        // intentionally not required, so a user whom it rejects can still be
        // calibrated from conservative normalized feature bounds.
        if (!plausibleFor(target_, selected->features, baseline_)) {
            reject(status, CaptureStatus::RejectReason::PostureMismatch);
            stableFrames_ = 0;
            hasPreviousFeatures_ = false;
        } else {
            if (hasPreviousFeatures_ &&
                maximumChange(previousFeatures_, selected->features) <= 0.055F) {
                ++stableFrames_;
            } else {
                stableFrames_ = 1;
            }
            previousFeatures_ = selected->features;
            hasPreviousFeatures_ = true;
            if (stableFrames_ < 3) {
                reject(status, CaptureStatus::RejectReason::Stabilizing);
            } else {
                std::vector<CalibrationSample>* samples = targetSamples();
                if (samples != nullptr && isOutlier(selected->features, *samples)) {
                    reject(status, CaptureStatus::RejectReason::Outlier);
                } else if (samples != nullptr) {
                    if (static_cast<int>(samples->size()) < 180) {
                        samples->push_back(sampleFromFeatures(selected->features));
                    }
                    status.acceptedThisFrame = true;
                }
            }
        }
    }
    const int targetIndexValue = targetIndex();
    if (status.rejectedThisFrame && targetIndexValue >= 0) {
        ++rejectedCounts_[static_cast<std::size_t>(targetIndexValue)];
    }
    const std::vector<CalibrationSample>* samples = targetSamples();
    status.acceptedSamples = samples != nullptr ? static_cast<int>(samples->size()) : 0;
    status.rejectedSamples = targetIndexValue >= 0
                                 ? rejectedCounts_[static_cast<std::size_t>(targetIndexValue)]
                                 : 0;
    if (status.progress >= 1.0) {
        capturing_ = false;
        status.capturing = false;
        status.finished = true;
        if (samples != nullptr &&
            static_cast<int>(samples->size()) < kMinSamplesPerGesture) {
            *targetSamples() = previousTargetSamples_;
            status.preservedPreviousSamples = true;
        }
        previousTargetSamples_.clear();
        resetStability();
    }
    return status;
}

CaptureStatus GestureCalibrationSession::cancelCapture() {
    CaptureStatus status;
    if (capturing_) {
        if (std::vector<CalibrationSample>* samples = targetSamples(); samples != nullptr) {
            *samples = previousTargetSamples_;
        }
    }
    capturing_ = false;
    target_ = HandPosture::Unknown;
    previousTargetSamples_.clear();
    resetStability();
    return status;
}

CalibrationResult GestureCalibrationSession::result(const GestureConfig& configBaseline) const {
    return calibrateGestureThresholds(dataset_, configBaseline);
}

}  // namespace aether::gesture
