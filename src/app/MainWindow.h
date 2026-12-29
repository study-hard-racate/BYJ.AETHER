#pragma once

#include "app/OnboardingCoach.h"
#include "app/VisionWorker.h"
#include "particles/VisualPresets.h"
#include "particles/VisualSettings.h"

#include <QMainWindow>

class QLabel;
class QDialog;
class QFrame;
class QKeyEvent;
class QProgressBar;
class QScrollArea;
class QTimer;

namespace aether::app {

class VideoCanvas;
class ControlPanel;

class MainWindow final : public QMainWindow {
    Q_OBJECT

public:
    MainWindow(VisionWorker* worker, double autoExitDuration, QWidget* parent = nullptr);

    static particles::VisualTuning loadVisualTuning();
    static void saveVisualTuning(const particles::VisualTuning& tuning);
    static particles::VisualPreset loadVisualPreset();
    static void saveVisualPreset(particles::VisualPreset preset);
    static bool loadOneHandMode();
    static void saveOneHandMode(bool enabled);

protected:
    void closeEvent(QCloseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private slots:
    void onFrameReady(const QImage& image, const QString& statusText,
                      quint64 frameId, double capturedAtSec, double emittedAtSec);
    void onError(const QString& message);
    void onWorkerFinished(const QString& summary);

private:
    void showOperationGuide();
    void createOnboardingCard();
    void updateOnboardingCard();
    void positionOnboardingCard();
    void applyPresentationState();
    void saveFullscreenPreference(bool fullscreen) const;

    VisionWorker* worker_ = nullptr;
    VideoCanvas* canvas_ = nullptr;
    QScrollArea* panelScroll_ = nullptr;
    ControlPanel* panel_ = nullptr;
    QLabel* statusLabel_ = nullptr;
    QTimer* settingsSaveTimer_ = nullptr;
    QTimer* closePollTimer_ = nullptr;
    QDialog* operationGuideDialog_ = nullptr;
    OnboardingCoach onboarding_;
    QFrame* onboardingCard_ = nullptr;
    QLabel* onboardingStepLabel_ = nullptr;
    QLabel* onboardingTitleLabel_ = nullptr;
    QLabel* onboardingDetailLabel_ = nullptr;
    QProgressBar* onboardingProgress_ = nullptr;
    QString fatalError_;
    double autoExitDuration_ = 0.0;
    bool closePending_ = false;
    bool immersiveActive_ = true;
    bool chromeVisible_ = false;
    bool diagnosticsVisible_ = false;
};

}  // namespace aether::app
