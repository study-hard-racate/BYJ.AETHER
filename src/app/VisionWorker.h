#pragma once

#include "app/PerformanceTelemetry.h"
#include "gesture/GestureTypes.h"
#include "particles/VisualSettings.h"

#include <QImage>
#include <QString>
#include <QThread>

#include <atomic>

namespace aether::app {

class VisionWorker final : public QThread {
    Q_OBJECT

public:
    struct Config {
        int cameraIndex = 0;
        int width = 1280;
        int height = 720;
        double fps = 30.0;
        double durationSeconds = 0.0;
        float palmThreshold = 0.5F;
        float handThreshold = 0.8F;
        std::string backend = "auto";
        std::string modelsDir;
        std::string outputDir = "outputs/probe";
        bool mirror = true;
        bool swapRoles = false;
    };

    explicit VisionWorker(Config config, QObject* parent = nullptr);
    void requestStop();
    void requestCameraRetry();
    void setScreenshotEnabled(bool enabled);
    bool screenshotEnabled() const;
    QString activeStage() const;
    void recordDisplayQueued(int queueMs);
    void recordDisplayPainted(int appLatencyMs);
    bool toggleRoleSwap();
    bool roleSwapEnabled() const;
    void nudgeCamera(float deltaYawRad, float deltaPitchRad);
    void setVisualTuning(const particles::VisualTuning& tuning);
    particles::VisualTuning visualTuning() const;
    void setDiagnosticsVisible(bool visible);
    bool diagnosticsVisible() const;
    void setOneHandMode(bool enabled);
    bool oneHandMode() const;
    void requestCalibrationCapture(gesture::HandPosture posture);
    void requestApplyCalibration();
    void requestResetCalibration();
    void acknowledgeDisplayFrame();

signals:
    void frameReady(const QImage& image, const QString& statusText,
                    quint64 frameId, double capturedAtSec, double emittedAtSec);
    void errorOccurred(const QString& message);
    void runFinished(const QString& summary);
    void cameraStateChanged(const QString& state, const QString& message,
                            bool retryAvailable);
    void screenshotStateChanged(bool enabled, const QString& message);
    void roleSwapStateChanged(bool accepted, bool swapped, const QString& message);
    void calibrationStatusChanged(const QString& phase, double progress,
                                  int fistCount, int fistRejected,
                                  int openCount, int openRejected,
                                  int pinchCount, int pinchRejected,
                                  bool canApply, const QString& hint);
    void calibrationProfileChanged(const QString& summary, bool personal);
    void statusMessage(const QString& message);
    // Bitmask of OnboardingCoach signals; emitted only when it changes so the
    // UI thread never pays for per-frame gesture telemetry.
    void onboardingSignalsChanged(int signalMask);

protected:
    void run() override;

private:
    Config config_;
    std::atomic_bool stopRequested_{false};
    std::atomic_bool retryCameraRequested_{false};
    std::atomic_bool screenshotSavingRequested_{false};
    std::atomic<unsigned int> screenshotRevision_{0U};
    std::atomic<double> screenshotChangeAtSec_{0.0};
    std::atomic<int> activeStageCode_{0};
    std::atomic_bool swapRoles_{false};
    std::atomic_bool appliedSwapRoles_{false};
    std::atomic<int> roleSwapCommand_{0};
    std::atomic<float> pendingOrbitYaw_{0.0F};
    std::atomic<float> pendingOrbitPitch_{0.0F};
    std::atomic<float> tuningDensity_{0.82F};
    std::atomic<float> tuningOrbSize_{0.94F};
    std::atomic<float> tuningParticleSize_{0.82F};
    std::atomic<float> tuningFling_{1.00F};
    std::atomic<float> tuningBloom_{0.62F};
    std::atomic<float> tuningTrail_{0.90F};
    std::atomic<float> tuningCoreGlow_{1.00F};
    std::atomic<float> tuningImpact_{1.00F};
    std::atomic<float> tuningNearBokehRadius_{14.00F};
    std::atomic_bool tuningOcclusion_{true};
    std::atomic_bool tuningVideoEnhancement_{true};
    std::atomic<float> tuningVideoEnhancementStrength_{0.85F};
    std::atomic<float> tuningCinematic_{0.55F};
    std::atomic_bool tuningImmersive_{true};
    std::atomic<int> tuningRendererBackend_{static_cast<int>(
        particles::RendererBackendChoice::Auto)};
    std::atomic_bool diagnosticsVisible_{false};
    std::atomic<unsigned int> tuningRevision_{1U};
    std::atomic<int> calibrationCommand_{0};
    std::atomic_bool oneHandMode_{false};
    std::atomic<int> oneHandCommand_{0};
    std::atomic_bool displayFrameInFlight_{false};
    PerformanceTelemetry telemetry_;
};

}  // namespace aether::app
