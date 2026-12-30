#pragma once

#include "particles/VisualSettings.h"

#include <QWidget>

#include <array>

class QCheckBox;
class QComboBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QSlider;
class QToolButton;
class QVBoxLayout;

namespace aether::app {

class ControlPanel final : public QWidget {
    Q_OBJECT

public:
    explicit ControlPanel(QWidget* parent = nullptr);

    void setVisualTuning(const particles::VisualTuning& tuning);
    particles::VisualTuning visualTuning() const { return tuning_; }
    // Selects the saved preset without emitting an apply request.
    void setVisualPreset(int presetCode);
    void setOneHandMode(bool enabled);

    void setCalibrationStatus(const QString& phase, double progress,
                              int fistCount, int fistRejected,
                              int openCount, int openRejected,
                              int pinchCount, int pinchRejected,
                              bool canApply, const QString& hint);
    void setCalibrationProfile(const QString& summary, bool personal);
    void setCameraState(const QString& state, const QString& message,
                        bool retryAvailable);
    void setScreenshotState(bool enabled, const QString& message);

signals:
    void visualTuningChanged(const particles::VisualTuning& tuning);
    void visualPresetRequested(int presetCode);
    void oneHandModeChanged(bool enabled);
    void captureRequested(int postureCode);
    void applyCalibrationRequested();
    void resetCalibrationRequested();
    void screenshotSavingChanged(bool enabled);
    void retryCameraRequested();
    void operationGuideRequested();
    void onboardingRequested();

private:
    QWidget* createSliderRow(QVBoxLayout* layout, const QString& title,
                             int minimum, int maximum, const QString& tooltip,
                             QSlider*& slider, QLabel*& valueLabel);
    QWidget* createCaptureRow(QVBoxLayout* layout, const QString& title,
                              const QString& subtitle, int postureCode);
    void updateTuningLabels();
    void updateCalibrationControls();
    void repolish(QWidget* widget);

    particles::VisualTuning tuning_;
    bool updating_ = false;
    bool personalProfile_ = false;
    bool canApply_ = false;
    int activeCaptureCode_ = 0;
    double activeProgress_ = 0.0;
    std::array<int, 3> counts_{0, 0, 0};
    std::array<int, 3> rejected_{0, 0, 0};

    QCheckBox* occlusionCheck_ = nullptr;
    QCheckBox* pureBlackCheck_ = nullptr;
    QCheckBox* videoEnhancementCheck_ = nullptr;
    QCheckBox* immersiveCheck_ = nullptr;
    QComboBox* rendererBackendCombo_ = nullptr;
    QComboBox* presetCombo_ = nullptr;
    QCheckBox* screenshotCheck_ = nullptr;
    QCheckBox* oneHandCheck_ = nullptr;
    QLabel* screenshotStatus_ = nullptr;
    QLabel* cameraStatus_ = nullptr;
    QPushButton* retryCameraButton_ = nullptr;
    QPushButton* operationGuideButton_ = nullptr;
    QPushButton* onboardingButton_ = nullptr;
    QSlider* densitySlider_ = nullptr;
    QSlider* orbSlider_ = nullptr;
    QSlider* particleSlider_ = nullptr;
    QSlider* flingSlider_ = nullptr;
    QSlider* bloomSlider_ = nullptr;
    QSlider* trailSlider_ = nullptr;
    QSlider* cinematicSlider_ = nullptr;
    QSlider* coreGlowSlider_ = nullptr;
    QSlider* impactSlider_ = nullptr;
    QSlider* nearBokehSlider_ = nullptr;
    QToolButton* advancedToggle_ = nullptr;
    QWidget* advancedContent_ = nullptr;
    QPushButton* restoreVisualButton_ = nullptr;
    QLabel* densityValue_ = nullptr;
    QLabel* orbValue_ = nullptr;
    QLabel* particleValue_ = nullptr;
    QLabel* flingValue_ = nullptr;
    QLabel* bloomValue_ = nullptr;
    QLabel* trailValue_ = nullptr;
    QLabel* cinematicValue_ = nullptr;
    QLabel* coreGlowValue_ = nullptr;
    QLabel* impactValue_ = nullptr;
    QLabel* nearBokehValue_ = nullptr;

    QLabel* calibrationBadge_ = nullptr;
    QLabel* calibrationHint_ = nullptr;
    QLabel* calibrationSummary_ = nullptr;
    QProgressBar* calibrationProgress_ = nullptr;
    std::array<QPushButton*, 3> captureButtons_{nullptr, nullptr, nullptr};
    std::array<QLabel*, 3> captureCounts_{nullptr, nullptr, nullptr};
    std::array<QLabel*, 3> captureRejectedCounts_{nullptr, nullptr, nullptr};
    QPushButton* applyButton_ = nullptr;
    QPushButton* resetButton_ = nullptr;
};

}  // namespace aether::app
