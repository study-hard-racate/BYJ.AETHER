#pragma once

#include "gesture/GestureTypes.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace aether::gesture {

struct CalibrationSample {
    float meanTipToPalmRatio = 0.0F;
    float thumbTipToPalmRatio = 0.0F;
    float indexTipToPalmRatio = 0.0F;
    float pinchDistanceRatio = 0.0F;
    std::array<float, 4> fingerStraightness{};
    int extendedFingerCount = 0;
    int curledFingerCount = 0;
    int otherExtendedFingerCount = 0;
};

struct CalibrationDataset {
    std::vector<CalibrationSample> fistSamples;
    std::vector<CalibrationSample> openSamples;
    std::vector<CalibrationSample> pinchSamples;

    int count(HandPosture posture) const;
    void clear();
};

struct CalibrationThresholds {
    float fistMeanTipToPalmRatioMax = 0.68F;
    float fistThumbTipToPalmRatioMax = 0.92F;
    float openMeanTipToPalmRatioMin = 0.98F;
    float openThumbTipToPalmRatioMin = 0.55F;
    float pinchEnterRatio = 0.30F;
    float pinchExitRatio = 0.45F;
    float pinchIndexTipToPalmRatioMin = 0.65F;
    float pinchThumbTipToPalmRatioMin = 0.45F;
};

struct CalibrationResult {
    bool valid = false;
    GestureConfig config;
    CalibrationDataset dataset;
    CalibrationThresholds thresholds;
    std::string summary;
    std::string warning;
};

CalibrationThresholds thresholdsFromConfig(const GestureConfig& config);
std::string calibrationSummary(const CalibrationThresholds& thresholds);

// Computes conservative personal margins from captured samples. Values stay
// inside hand-specific safe ranges and retain the classifier's structural
// finger-count rules.
CalibrationResult calibrateGestureThresholds(const CalibrationDataset& dataset,
                                             const GestureConfig& baseline = {});

struct CaptureStatus {
    bool capturing = false;
    HandPosture target = HandPosture::Unknown;
    double progress = 0.0;
    int acceptedSamples = 0;
    int rejectedSamples = 0;
    int observedHands = 0;
    bool acceptedThisFrame = false;
    bool rejectedThisFrame = false;
    bool preservedPreviousSamples = false;
    bool finished = false;
    enum class RejectReason {
        None,
        NoHand,
        AmbiguousHand,
        LockedHandUnavailable,
        UnreliableLandmarks,
        Stabilizing,
        PostureMismatch,
        Outlier,
    };
    RejectReason rejectReason = RejectReason::None;
};

// Stateful collection helper used by the worker. It samples the most likely
// hand for the requested gesture and replaces that gesture's old samples.
class GestureCalibrationSession {
public:
    static constexpr int kMinSamplesPerGesture = 8;
    static constexpr double kCaptureDurationSec = 1.55;

    explicit GestureCalibrationSession(GestureConfig baseline = {});

    void setBaseline(const GestureConfig& baseline) { baseline_ = baseline; }
    void setDataset(const CalibrationDataset& dataset);
    const CalibrationDataset& dataset() const { return dataset_; }
    void clear();

    CaptureStatus startCapture(HandPosture target, double timestampSec);
    CaptureStatus update(double timestampSec, const GestureSnapshot& snapshot);
    CaptureStatus cancelCapture();
    bool capturing() const { return capturing_; }
    bool ready() const;
    int rejectedCount(HandPosture posture) const;
    CalibrationResult result(const GestureConfig& configBaseline = {}) const;

private:
    std::vector<CalibrationSample>* targetSamples();
    const std::vector<CalibrationSample>* targetSamples() const;
    int targetIndex() const;
    void resetStability();
    void reject(CaptureStatus& status, CaptureStatus::RejectReason reason) const;

    GestureConfig baseline_;
    CalibrationDataset dataset_;
    bool capturing_ = false;
    HandPosture target_ = HandPosture::Unknown;
    double captureStartSec_ = 0.0;
    std::vector<CalibrationSample> previousTargetSamples_;
    std::array<int, 3> rejectedCounts_{0, 0, 0};
    int lockedSlot_ = -1;
    int stableFrames_ = 0;
    HandFeatures previousFeatures_;
    bool hasPreviousFeatures_ = false;
};

}  // namespace aether::gesture
