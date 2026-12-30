#include "app/VisionWorker.h"

#include "app/AsyncImageWriter.h"
#include "app/CalibrationStore.h"
#include "app/OnboardingCoach.h"
#include "app/ScreenshotSession.h"
#include "gesture/GestureCalibration.h"
#include "gesture/GestureEngine.h"
#include "interaction/InteractionController.h"
#include "particles/Camera3D.h"
#include "particles/D3D11Renderer.h"
#include "particles/ParticleWorld.h"
#include "particles/SoftwareRenderer.h"
#include "vision/CameraCapture.h"
#include "vision/LatestFrameGrabber.h"
#include "vision/MaskRefiner.h"
#include "vision/OverlayRenderer.h"
#include "vision/PersonSegmenter.h"
#include "vision/VideoEnhancer.h"
#include "vision/VisionEngine.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTextStream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <sstream>

namespace aether::app {
namespace {

using Clock = std::chrono::steady_clock;

void appendRunLog(const std::string& outputDir, const QString& message) {
    const QString directory = QString::fromStdString(outputDir);
    QDir().mkpath(directory);
    QFile file(QDir(directory).filePath(QStringLiteral("ui_run.log")));
    if (file.open(QIODevice::WriteOnly | QIODevice::Append | QIODevice::Text)) {
        QTextStream stream(&file);
        stream << QDateTime::currentDateTime().toString(Qt::ISODateWithMs)
               << QStringLiteral(" | ") << message << '\n';
    }
}

std::filesystem::path resolveModelDir(const std::string& configured) {
    std::vector<std::filesystem::path> candidates;
    if (!configured.empty()) {
        candidates.emplace_back(configured);
    }
    if (const char* env = std::getenv("AETHER_MODELS_DIR"); env != nullptr && *env != '\0') {
        candidates.emplace_back(env);
    }
    const QString appDir = QCoreApplication::applicationDirPath();
    candidates.emplace_back((QDir(appDir).filePath("assets/models")).toStdWString());
    candidates.emplace_back(
        (QDir(appDir).filePath("../assets/models")).toStdWString());
    candidates.emplace_back((QDir::current().filePath("assets/models")).toStdWString());
#ifdef AETHER_DEFAULT_ASSETS_DIR
    candidates.emplace_back(
        (std::filesystem::path(AETHER_DEFAULT_ASSETS_DIR) / "models"));
#endif

    const std::filesystem::path palm = "palm_detection_mediapipe_2023feb.onnx";
    const std::filesystem::path hand = "handpose_estimation_mediapipe_2023feb.onnx";
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate / palm) &&
            std::filesystem::exists(candidate / hand)) {
            return candidate;
        }
    }
    return {};
}

QString postureNameZh(gesture::HandPosture posture) {
    switch (posture) {
        case gesture::HandPosture::Fist: return QStringLiteral("握拳");
        case gesture::HandPosture::Open: return QStringLiteral("张掌");
        case gesture::HandPosture::Pinch: return QStringLiteral("捏合");
        case gesture::HandPosture::Neutral: return QStringLiteral("放松");
        case gesture::HandPosture::Unknown: default: return QStringLiteral("其他");
    }
}

QString thresholdSummary(const gesture::CalibrationThresholds& thresholds) {
    return QStringLiteral(
               "握拳中心 ≤ %1 · 张掌中心 ≥ %2 · 捏合距离 ≤ %3（松开 %4）")
        .arg(thresholds.fistMeanTipToPalmRatioMax, 0, 'f', 2)
        .arg(thresholds.openMeanTipToPalmRatioMin, 0, 'f', 2)
        .arg(thresholds.pinchEnterRatio, 0, 'f', 2)
        .arg(thresholds.pinchExitRatio, 0, 'f', 2);
}

QString captureHint(const gesture::CaptureStatus& status) {
    const QString target = postureNameZh(status.target);
    if (status.finished) {
        if (status.acceptedSamples >= gesture::GestureCalibrationSession::kMinSamplesPerGesture) {
            return QStringLiteral("%1样本已采集：有效 %2 帧，拒绝 %3 帧。")
                .arg(target)
                .arg(status.acceptedSamples)
                .arg(status.rejectedSamples);
        }
        return QStringLiteral("%1有效样本不足（%2 帧，拒绝 %3 帧）；已保留此前样本，可只重采这一组。")
            .arg(target)
            .arg(status.acceptedSamples)
            .arg(status.rejectedSamples);
    }
    if (status.rejectedThisFrame) {
        switch (status.rejectReason) {
            case gesture::CaptureStatus::RejectReason::NoHand:
                return QStringLiteral("未检测到手：请把一只手完整放到画面中。");
            case gesture::CaptureStatus::RejectReason::AmbiguousHand:
                return QStringLiteral("两只手都接近目标姿势，暂时无法锁定采集手；请只保留一只清晰的手。");
            case gesture::CaptureStatus::RejectReason::LockedHandUnavailable:
                return QStringLiteral("已锁定采集手，但这只手暂时离开或身份不稳定；请把它放回画面。");
            case gesture::CaptureStatus::RejectReason::UnreliableLandmarks:
                return QStringLiteral("手部关键点不可靠；请让手掌完整入镜、面向镜头并避免强逆光。");
            case gesture::CaptureStatus::RejectReason::Stabilizing:
                return QStringLiteral("已锁定采集手，正在确认连续稳定 3 帧，请保持%1姿势。").arg(target);
            case gesture::CaptureStatus::RejectReason::PostureMismatch:
                return QStringLiteral("已锁定采集手，但当前姿势还不够像%1；请放慢调整并保持稳定。").arg(target);
            case gesture::CaptureStatus::RejectReason::Outlier:
                return QStringLiteral("这一帧明显偏离前序稳定样本，已作为离群值拒绝；请保持同一姿势。");
            case gesture::CaptureStatus::RejectReason::None:
                break;
        }
    }
    return QStringLiteral("很好，保持%1姿势稳定，正在采集个人样本… 有效 %2 · 拒绝 %3")
        .arg(target)
        .arg(status.acceptedSamples)
        .arg(status.rejectedSamples);
}

}  // namespace

VisionWorker::VisionWorker(Config config, QObject* parent)
    : QThread(parent),
      config_(std::move(config)),
      swapRoles_(config_.swapRoles),
      appliedSwapRoles_(config_.swapRoles) {}

void VisionWorker::requestStop() {
    stopRequested_.store(true, std::memory_order_relaxed);
    requestInterruption();
}

void VisionWorker::requestCameraRetry() {
    retryCameraRequested_.store(true, std::memory_order_release);
}

void VisionWorker::setScreenshotEnabled(bool enabled) {
    const double changedAtSec =
        std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    screenshotSavingRequested_.store(enabled, std::memory_order_release);
    screenshotChangeAtSec_.store(changedAtSec, std::memory_order_relaxed);
    screenshotRevision_.fetch_add(1U, std::memory_order_release);
}

bool VisionWorker::screenshotEnabled() const {
    return screenshotSavingRequested_.load(std::memory_order_acquire);
}

QString VisionWorker::activeStage() const {
    switch (activeStageCode_.load(std::memory_order_relaxed)) {
        case 1: return QStringLiteral("模型加载");
        case 2: return QStringLiteral("等待摄像头");
        case 3: return QStringLiteral("摄像头预热");
        case 4: return QStringLiteral("等待摄像头帧");
        case 5: return QStringLiteral("手部推理");
        case 6: return QStringLiteral("手势状态机");
        case 7: return QStringLiteral("手势校准");
        case 8: return QStringLiteral("粒子交互与模拟");
        case 9: return QStringLiteral("人体分割");
        case 10: return QStringLiteral("粒子渲染与叠加");
        case 11: return QStringLiteral("截图/显示转换");
        case 12: return QStringLiteral("显示帧发送");
        case 13: return QStringLiteral("性能日志");
        case 14: return QStringLiteral("停止异步写图");
        case 15: return QStringLiteral("释放摄像头");
        default: return QStringLiteral("启动");
    }
}

void VisionWorker::recordDisplayQueued(int queueMs) {
    telemetry_.recordQueue(queueMs);
}

void VisionWorker::recordDisplayPainted(int appLatencyMs) {
    telemetry_.recordPaint(appLatencyMs);
}

bool VisionWorker::toggleRoleSwap() {
    const bool swapped = !swapRoles_.load(std::memory_order_relaxed);
    swapRoles_.store(swapped, std::memory_order_release);
    roleSwapCommand_.store(swapped ? 2 : 1, std::memory_order_release);
    return swapped;
}

bool VisionWorker::roleSwapEnabled() const {
    return appliedSwapRoles_.load(std::memory_order_acquire);
}

void VisionWorker::nudgeCamera(float deltaYawRad, float deltaPitchRad) {
    float expectedYaw = pendingOrbitYaw_.load(std::memory_order_relaxed);
    while (!pendingOrbitYaw_.compare_exchange_weak(expectedYaw, expectedYaw + deltaYawRad,
                                                  std::memory_order_relaxed)) {
    }
    float expectedPitch = pendingOrbitPitch_.load(std::memory_order_relaxed);
    while (!pendingOrbitPitch_.compare_exchange_weak(expectedPitch, expectedPitch + deltaPitchRad,
                                                    std::memory_order_relaxed)) {
    }
}

void VisionWorker::setVisualTuning(const particles::VisualTuning& requested) {
    // Boundary check: NaN would pass through std::clamp and poison every radius.
    const particles::VisualTuning tuning = particles::sanitizeVisualTuning(requested);
    tuningDensity_.store(std::clamp(tuning.densityScale, 0.20F, 2.00F),
                         std::memory_order_relaxed);
    tuningOrbSize_.store(std::clamp(tuning.orbSizeScale, 0.50F, 1.80F),
                         std::memory_order_relaxed);
    tuningParticleSize_.store(std::clamp(tuning.particleSizeScale, 0.45F, 1.80F),
                              std::memory_order_relaxed);
    tuningFling_.store(std::clamp(tuning.flingSensitivity, 0.45F, 2.20F),
                       std::memory_order_relaxed);
    tuningBloom_.store(std::clamp(tuning.bloomStrength, 0.0F, 1.60F),
                       std::memory_order_relaxed);
    tuningTrail_.store(std::clamp(tuning.trailStrength, 0.0F, 1.80F),
                       std::memory_order_relaxed);
    tuningCoreGlow_.store(std::clamp(tuning.coreGlow, 0.0F, 2.00F),
                          std::memory_order_relaxed);
    tuningImpact_.store(std::clamp(tuning.impactStrength, 0.0F, 1.80F),
                        std::memory_order_relaxed);
    tuningNearBokehRadius_.store(tuning.nearBokehRadiusPx, std::memory_order_relaxed);
    tuningOcclusion_.store(tuning.occlusionEnabled, std::memory_order_relaxed);
    tuningVideoEnhancement_.store(tuning.videoEnhancementEnabled,
                                  std::memory_order_relaxed);
    tuningVideoEnhancementStrength_.store(
        std::clamp(tuning.videoEnhancementStrength, 0.0F, 1.50F),
        std::memory_order_relaxed);
    tuningCinematic_.store(std::clamp(tuning.cinematicStrength, 0.0F, 1.20F),
                           std::memory_order_relaxed);
    tuningImmersive_.store(tuning.immersivePresentation, std::memory_order_relaxed);
    tuningRendererBackend_.store(static_cast<int>(tuning.rendererBackend),
                                 std::memory_order_relaxed);
    tuningRevision_.fetch_add(1U, std::memory_order_release);
}

particles::VisualTuning VisionWorker::visualTuning() const {
    particles::VisualTuning tuning;
    tuning.densityScale = tuningDensity_.load(std::memory_order_relaxed);
    tuning.orbSizeScale = tuningOrbSize_.load(std::memory_order_relaxed);
    tuning.particleSizeScale = tuningParticleSize_.load(std::memory_order_relaxed);
    tuning.flingSensitivity = tuningFling_.load(std::memory_order_relaxed);
    tuning.bloomStrength = tuningBloom_.load(std::memory_order_relaxed);
    tuning.trailStrength = tuningTrail_.load(std::memory_order_relaxed);
    tuning.coreGlow = tuningCoreGlow_.load(std::memory_order_relaxed);
    tuning.impactStrength = tuningImpact_.load(std::memory_order_relaxed);
    tuning.nearBokehRadiusPx = tuningNearBokehRadius_.load(std::memory_order_relaxed);
    tuning.occlusionEnabled = tuningOcclusion_.load(std::memory_order_relaxed);
    tuning.videoEnhancementEnabled = tuningVideoEnhancement_.load(std::memory_order_relaxed);
    tuning.videoEnhancementStrength =
        tuningVideoEnhancementStrength_.load(std::memory_order_relaxed);
    tuning.cinematicStrength = tuningCinematic_.load(std::memory_order_relaxed);
    tuning.immersivePresentation = tuningImmersive_.load(std::memory_order_relaxed);
    tuning.rendererBackend = static_cast<particles::RendererBackendChoice>(
        std::clamp(tuningRendererBackend_.load(std::memory_order_relaxed),
                   static_cast<int>(particles::RendererBackendChoice::Auto),
                   static_cast<int>(particles::RendererBackendChoice::Cpu)));
    return tuning;
}

void VisionWorker::setDiagnosticsVisible(bool visible) {
    diagnosticsVisible_.store(visible, std::memory_order_relaxed);
}

bool VisionWorker::diagnosticsVisible() const {
    return diagnosticsVisible_.load(std::memory_order_relaxed);
}

void VisionWorker::setOneHandMode(bool enabled) {
    oneHandCommand_.store(enabled ? 2 : 1, std::memory_order_release);
}

bool VisionWorker::oneHandMode() const {
    return oneHandMode_.load(std::memory_order_acquire);
}

void VisionWorker::requestCalibrationCapture(gesture::HandPosture posture) {
    int code = 0;
    switch (posture) {
        case gesture::HandPosture::Fist: code = 1; break;
        case gesture::HandPosture::Open: code = 2; break;
        case gesture::HandPosture::Pinch: code = 3; break;
        default: break;
    }
    if (code != 0) {
        calibrationCommand_.store(code, std::memory_order_release);
    }
}

void VisionWorker::requestApplyCalibration() {
    calibrationCommand_.store(4, std::memory_order_release);
}

void VisionWorker::requestResetCalibration() {
    calibrationCommand_.store(-1, std::memory_order_release);
}

void VisionWorker::acknowledgeDisplayFrame() {
    displayFrameInFlight_.store(false, std::memory_order_release);
}

void VisionWorker::run() {
    QString failureStage = QStringLiteral("startup");
    try {
        appendRunLog(config_.outputDir, QStringLiteral("worker run started"));
        const std::filesystem::path modelDir = resolveModelDir(config_.modelsDir);
        if (modelDir.empty()) {
            appendRunLog(config_.outputDir, QStringLiteral("models not found"));
            emit errorOccurred(QStringLiteral("未找到两个 ONNX 模型，请检查 assets/models。"));
            emit runFinished(QStringLiteral("启动失败"));
            return;
        }
        appendRunLog(config_.outputDir,
                     QStringLiteral("models found: %1").arg(QString::fromStdString(modelDir.string())));

        const std::string palmPath =
            (modelDir / "palm_detection_mediapipe_2023feb.onnx").string();
        const std::string handPath =
            (modelDir / "handpose_estimation_mediapipe_2023feb.onnx").string();
        VisionEngine engine(palmPath, handPath, config_.palmThreshold, config_.handThreshold);
        appendRunLog(config_.outputDir, QStringLiteral("models loaded"));

        PersonSegmenter personSegmenter;
        vision::MaskRefiner maskRefiner;
        vision::VideoEnhancer videoEnhancer;
        const std::string selfiePath =
            (modelDir / "selfie_segmentation_landscape.onnx").string();
        if (personSegmenter.load(selfiePath)) {
            appendRunLog(config_.outputDir, QStringLiteral("person segmentation model loaded"));
        } else {
            appendRunLog(config_.outputDir,
                         QStringLiteral("person segmentation unavailable: %1")
                             .arg(QString::fromStdString(personSegmenter.error())));
        }

        const std::filesystem::path outputDir = std::filesystem::absolute(config_.outputDir);
        std::error_code mkdirError;
        std::filesystem::create_directories(outputDir, mkdirError);
        AsyncImageWriter artifactWriter((outputDir / "latest_ui.jpg").string());
        ScreenshotSession screenshotSession;
        double lastArtifactTime = -10.0;
        unsigned int appliedScreenshotRevision = 0;
        const auto applyScreenshotCommand = [&]() {
            const unsigned int revision =
                screenshotRevision_.load(std::memory_order_acquire);
            if (revision == appliedScreenshotRevision) {
                return;
            }
            appliedScreenshotRevision = revision;
            const bool enabled = screenshotSavingRequested_.load(std::memory_order_acquire);
            const double eligibleFromSec =
                screenshotChangeAtSec_.load(std::memory_order_relaxed);
            const QString directory = QString::fromStdString(outputDir.string());
            if (enabled) {
                // A revision jump can represent off->on merged before this
                // thread observed the off state. Drain any old-session encode
                // and start a fresh interval every time.
                if (artifactWriter.accepting()) {
                    activeStageCode_.store(14, std::memory_order_relaxed);
                    artifactWriter.disableAndDrain();
                }
                screenshotSession.begin(eligibleFromSec);
                lastArtifactTime = -10.0;
                artifactWriter.enable();
                emit screenshotStateChanged(
                    true, QStringLiteral("本次运行截图保存：已开启 · 目录 %1").arg(directory));
                appendRunLog(config_.outputDir, QStringLiteral("screenshot saving enabled"));
            } else {
                screenshotSession.end();
                activeStageCode_.store(14, std::memory_order_relaxed);
                artifactWriter.disableAndDrain();
                emit screenshotStateChanged(
                    false, QStringLiteral("本次运行截图保存：已停止 · 无待写任务"));
                appendRunLog(config_.outputDir, QStringLiteral("screenshot saving disabled and drained"));
            }
        };
        emit screenshotStateChanged(
            false, QStringLiteral("本次运行截图保存：关闭（默认）· 目录 %1")
                       .arg(QString::fromStdString(outputDir.string())));
        emit cameraStateChanged(QStringLiteral("starting"),
                                QStringLiteral("正在初始化摄像头与模型…"), false);
        unsigned int totalFrames = 0;
        unsigned int totalFramesWithHands = 0;

        while (!stopRequested_.load(std::memory_order_relaxed)) {
        activeStageCode_.store(2, std::memory_order_relaxed);
        cv::VideoCapture capture;
        CameraSessionInfo cameraInfo;
        appendRunLog(config_.outputDir, QStringLiteral("opening camera"));
        bool cameraOpened = false;
        auto nextCameraAttempt = Clock::now();
        QString lastOpenError;
        while (!stopRequested_.load(std::memory_order_relaxed) && !cameraOpened) {
            applyScreenshotCommand();
            const bool manualRetry = retryCameraRequested_.exchange(false);
            const auto now = Clock::now();
            if (!manualRetry && now < nextCameraAttempt) {
                QThread::msleep(50);
                continue;
            }
            cameraOpened = openCameraWithFallback(
                config_.cameraIndex, config_.width, config_.height, config_.fps,
                parseBackendPreference(config_.backend), capture, cameraInfo);
            if (cameraOpened) {
                break;
            }
            nextCameraAttempt = Clock::now() + std::chrono::seconds(2);
            const QString detail = QString::fromStdString(cameraInfo.error);
            if (detail != lastOpenError) {
                lastOpenError = detail;
                appendRunLog(config_.outputDir,
                             QStringLiteral("camera open failed (will retry): %1").arg(detail));
            }
            emit cameraStateChanged(
                QStringLiteral("waiting"),
                QStringLiteral("摄像头暂不可用（索引 %1）；释放占用后自动重试，也可点击“重试摄像头”。")
                    .arg(config_.cameraIndex),
                true);
            emit statusMessage(QStringLiteral("等待摄像头恢复 · 将自动重试（索引 %1）")
                                   .arg(config_.cameraIndex));
        }
        if (stopRequested_.load(std::memory_order_relaxed)) {
            break;
        }
        activeStageCode_.store(3, std::memory_order_relaxed);
        appendRunLog(config_.outputDir, QStringLiteral("camera opened"));
        appendRunLog(config_.outputDir,
                     QStringLiteral("camera info: %1 %2x%3 requested=%4 reported=%5 fourcc=%6")
                         .arg(QString::fromStdString(cameraInfo.backendName))
                         .arg(cameraInfo.actualWidth)
                         .arg(cameraInfo.actualHeight)
                         .arg(config_.fps, 0, 'f', 1)
                         .arg(cameraInfo.actualFps, 0, 'f', 1)
                         .arg(QString::fromStdString(cameraInfo.fourcc)));

        LatestFrameGrabber grabber(capture);
        grabber.start();
        emit cameraStateChanged(QStringLiteral("warming"),
                                QStringLiteral("摄像头已打开，正在等待画面稳定…"), false);

        // This DirectShow camera ramps from 15 fps to 30 fps while its first
        // auto-exposure frames settle. Waiting here avoids presenting a visibly
        // choppy feed, and the auto-exit duration starts only after warm-up.
        constexpr double kReadyCaptureFps = 24.0;
        constexpr double kMinWarmupSec = 0.35;
        constexpr double kMaxWarmupSec = 6.5;
        const auto warmupStart = Clock::now();
        double lastWarmupNotice = -1.0;
        while (!stopRequested_.load(std::memory_order_relaxed)) {
            applyScreenshotCommand();
            const double warmElapsed =
                std::chrono::duration<double>(Clock::now() - warmupStart).count();
            const double captureFps = grabber.measuredFps();
            if ((warmElapsed >= kMinWarmupSec && captureFps >= kReadyCaptureFps) ||
                warmElapsed >= kMaxWarmupSec) {
                break;
            }
            if (warmElapsed - lastWarmupNotice >= 0.5) {
                lastWarmupNotice = warmElapsed;
                const QString message = captureFps > 0.0
                                            ? QStringLiteral("摄像头预热中：%1 fps（稳定到 24 fps 以上后开始实时管线）")
                                                  .arg(captureFps, 0, 'f', 0)
                                            : QStringLiteral("摄像头预热中：正在等待稳定画面…");
                appendRunLog(config_.outputDir, message);
                emit statusMessage(message);
            }
            QThread::msleep(40);
        }
        if (stopRequested_.load(std::memory_order_relaxed)) {
            activeStageCode_.store(15, std::memory_order_relaxed);
            grabber.stop();
            capture.release();
            appendRunLog(config_.outputDir, QStringLiteral("worker stopped during camera warm-up"));
            break;
        }
        appendRunLog(config_.outputDir,
                     QStringLiteral("camera warm-up complete at %1 fps after %2 s")
                         .arg(grabber.measuredFps(), 0, 'f', 1)
                         .arg(std::chrono::duration<double>(Clock::now() - warmupStart).count(),
                              0, 'f', 2));
        // Every camera session starts with a full palm refresh. Reusing a box
        // from a disconnected session could point at unrelated pixels after
        // the device reopens.
        engine.resetTracking();

        emit cameraStateChanged(QStringLiteral("ready"),
                                QStringLiteral("摄像头已连接，正在运行实时管线。"), false);

        double smoothedFps = cameraInfo.actualFps > 0.0 ? cameraInfo.actualFps : 30.0;
        double previousFrameTime = 0.0;
        int frames = 0;
        int framesWithHands = 0;
        int failedReads = 0;
        cv::Mat frame;
        cv::Mat rgb;
        cv::Mat cachedPersonMask;
        double lastPersonMaskMs = 0.0;
        particles::VisualTuning currentTuning = visualTuning();
        gesture::GestureConfig calibrationBaseline;
        calibrationBaseline.flingSensitivity = currentTuning.flingSensitivity;
        gesture::GestureCalibrationSession calibration(calibrationBaseline);
        gesture::GestureConfig activeGestureConfig = calibrationBaseline;
        activeGestureConfig.oneHandMode = oneHandMode_.load(std::memory_order_acquire);
        bool personalProfile = false;
        QString calibrationLoadError;
        gesture::CalibrationDataset loadedDataset;
        if (loadCalibrationDataset(loadedDataset, &calibrationLoadError)) {
            calibration.setDataset(loadedDataset);
            const gesture::CalibrationResult loaded = calibration.result(calibrationBaseline);
            if (loaded.valid) {
                calibration.setDataset(loaded.dataset);
                activeGestureConfig = loaded.config;
                activeGestureConfig.flingSensitivity = currentTuning.flingSensitivity;
                personalProfile = true;
                appendRunLog(config_.outputDir, QStringLiteral("personal gesture profile loaded"));
            } else {
                calibration.clear();
                appendRunLog(config_.outputDir, QStringLiteral("stored calibration incomplete; defaults used"));
            }
        } else if (!calibrationLoadError.isEmpty()) {
            appendRunLog(config_.outputDir, calibrationLoadError);
        }

        gesture::GestureEngine gestureEngine(activeGestureConfig);
        bool appliedRolesSwapped = appliedSwapRoles_.load(std::memory_order_acquire);
        gestureEngine.setRolesSwapped(appliedRolesSwapped);
        particles::ParticleWorld particleWorld(8000);
        particleWorld.setDensityScale(currentTuning.densityScale);
        particleWorld.setOrbSizeScale(currentTuning.orbSizeScale);
        particleWorld.setFlingSensitivity(currentTuning.flingSensitivity);
        particles::SoftwareRenderer particleRenderer;
        particles::D3D11Renderer gpuRenderer;
        bool gpuAttempted = false;
        bool gpuReady = false;
        int appliedRendererChoice = -1;
        int activeRendererBackend = 0;  // 0 CPU, 1 D3D11
        particles::Camera3D camera;
        particleWorld.setCamera(camera);
        interaction::InteractionController interaction(camera, particleWorld);
        interaction.setFlingSensitivity(currentTuning.flingSensitivity);
        const auto configureRendererBackend = [&]() {
            const int choice = static_cast<int>(currentTuning.rendererBackend);
            if (choice != appliedRendererChoice) {
                gpuRenderer.shutdown();
                gpuAttempted = false;
                gpuReady = false;
                activeRendererBackend = 0;
                appliedRendererChoice = choice;
            }
            if (choice == static_cast<int>(particles::RendererBackendChoice::Cpu)) {
                if (gpuReady) gpuRenderer.shutdown();
                gpuReady = false;
                activeRendererBackend = 0;
                return;
            }
            if (gpuAttempted) return;
            gpuAttempted = true;
            std::string error;
            gpuReady = gpuRenderer.initialize(&error);
            if (gpuReady) {
                activeRendererBackend = 1;
                const QString message = QStringLiteral("已启用 D3D11 GPU 渲染：%1")
                                            .arg(QString::fromStdString(gpuRenderer.adapterName()));
                appendRunLog(config_.outputDir, message);
                emit statusMessage(message);
            } else {
                activeRendererBackend = 0;
                const QString message = QStringLiteral("GPU 不可用，已自动回退 CPU 软件渲染：%1")
                                            .arg(QString::fromStdString(error));
                appendRunLog(config_.outputDir, message);
                emit statusMessage(message);
            }
        };
        configureRendererBackend();
        unsigned int lastTuningRevision = tuningRevision_.load(std::memory_order_acquire);
        bool previousOcclusionEnabled = currentTuning.occlusionEnabled;
        bool previousVideoEnhancementEnabled = currentTuning.videoEnhancementEnabled;
        bool lastCaptureAccepted = false;
        int lastCaptureRejected = -1;
        int lastCapturePercent = -1;
        QString currentCaptureHint;

        const auto emitCalibrationStatus = [&](const QString& phase, double progress,
                                               const QString& hint,
                                               const gesture::CaptureStatus* status = nullptr) {
            const gesture::CalibrationDataset& data = calibration.dataset();
            int fistCount = data.count(gesture::HandPosture::Fist);
            int openCount = data.count(gesture::HandPosture::Open);
            int pinchCount = data.count(gesture::HandPosture::Pinch);
            int fistRejected = calibration.rejectedCount(gesture::HandPosture::Fist);
            int openRejected = calibration.rejectedCount(gesture::HandPosture::Open);
            int pinchRejected = calibration.rejectedCount(gesture::HandPosture::Pinch);
            if (status != nullptr) {
                if (status->target == gesture::HandPosture::Fist) {
                    fistCount = status->acceptedSamples;
                    fistRejected = status->rejectedSamples;
                } else if (status->target == gesture::HandPosture::Open) {
                    openCount = status->acceptedSamples;
                    openRejected = status->rejectedSamples;
                } else if (status->target == gesture::HandPosture::Pinch) {
                    pinchCount = status->acceptedSamples;
                    pinchRejected = status->rejectedSamples;
                }
            }
            emit calibrationStatusChanged(
                phase, progress, fistCount, fistRejected, openCount, openRejected,
                pinchCount, pinchRejected, calibration.ready(), hint);
        };
        emitCalibrationStatus(
            QStringLiteral("idle"), 0.0,
            personalProfile
                ? QStringLiteral("已载入个人校准；可继续补采任一姿势后重新应用。")
                : QStringLiteral("每次只伸出一只手，依次采集握拳、张掌和捏合。"));
        if (personalProfile) {
            const gesture::CalibrationResult profile = calibration.result(calibrationBaseline);
            emit calibrationProfileChanged(thresholdSummary(profile.thresholds), true);
        } else {
            emit calibrationProfileChanged(QString(), false);
        }
        double previousLoopTime = -1.0;
        bool lastUnlocked = false;
        gesture::InteractionMode lastMode = gesture::InteractionMode::WaitingForUnlock;
        gesture::HandPosture lastLeftConfirmed = gesture::HandPosture::Unknown;
        gesture::HandPosture lastRightConfirmed = gesture::HandPosture::Unknown;
        int lastOnboardingSignals = -1;
        const auto start = Clock::now();
        if (screenshotSession.enabled()) {
            lastArtifactTime = -10.0;
        }
        double perfVisionMs = 0.0;
        double perfSegmentationMs = 0.0;
        double perfRenderMs = 0.0;
        double perfOverlayMs = 0.0;
        double perfArtifactMs = 0.0;
        double perfDisplayMs = 0.0;
        double perfTotalMs = 0.0;
        int perfFrames = 0;
        int perfSkippedDisplays = 0;
        int perfPalmDetections = 0;
        int perfPalmReuseFrames = 0;
        int perfTrackingFallbacks = 0;
        double lastPerfLogSec = 0.0;
        double nextPerfLogSec = 1.0;
        const auto flushPerformanceLog = [&](double nowSec) {
            if (nowSec < nextPerfLogSec || perfFrames == 0) {
                return;
            }
            const double windowSec = std::max(0.001, nowSec - lastPerfLogSec);
            lastPerfLogSec = nowSec;
            nextPerfLogSec = nowSec + 1.0;
            const double framesDenominator = static_cast<double>(perfFrames);
            const PerformanceWindow window = telemetry_.takeWindow(windowSec);
            const QString line = QStringLiteral(
                "perf fps=%1 cam=%2 painted=%3 work=%4ms vision=%5ms seg=%6ms render=%7ms overlay=%8ms artifact=%9ms display=%10ms skipped=%11 | work_p50=%12 work_p95=%13 vision_p50=%14 vision_p95=%15 render_p50=%16 render_p95=%17 seg_p50=%18 seg_p95=%19 confirm_p50=%20 confirm_p95=%21 queue_p50=%22 queue_p95=%23 latency_p50=%24 latency_p95=%25 worker_frames=%26 painted_frames=%27 palm_runs=%28 palm_reuse_frames=%29 track_fallbacks=%30 palm_p50=%31 palm_p95=%32 hand_p50=%33 hand_p95=%34")
                .arg(smoothedFps, 0, 'f', 1)
                .arg(grabber.measuredFps(), 0, 'f', 1)
                .arg(window.paintedFps, 0, 'f', 1)
                .arg(perfTotalMs / framesDenominator, 0, 'f', 2)
                .arg(perfVisionMs / framesDenominator, 0, 'f', 2)
                .arg(perfSegmentationMs / framesDenominator, 0, 'f', 2)
                .arg(perfRenderMs / framesDenominator, 0, 'f', 2)
                .arg(perfOverlayMs / framesDenominator, 0, 'f', 2)
                .arg(perfArtifactMs / framesDenominator, 0, 'f', 2)
                .arg(perfDisplayMs / framesDenominator, 0, 'f', 2)
                .arg(perfSkippedDisplays)
                .arg(window.work.p50, 0, 'f', 2)
                .arg(window.work.p95, 0, 'f', 2)
                .arg(window.vision.p50, 0, 'f', 2)
                .arg(window.vision.p95, 0, 'f', 2)
                .arg(window.render.p50, 0, 'f', 2)
                .arg(window.render.p95, 0, 'f', 2)
                .arg(window.segmentation.p50, 0, 'f', 1)
                .arg(window.segmentation.p95, 0, 'f', 1)
                .arg(window.gestureConfirmation.p50, 0, 'f', 1)
                .arg(window.gestureConfirmation.p95, 0, 'f', 1)
                .arg(window.queue.p50, 0, 'f', 2)
                .arg(window.queue.p95, 0, 'f', 2)
                .arg(window.appLatency.p50, 0, 'f', 2)
                .arg(window.appLatency.p95, 0, 'f', 2)
                .arg(window.workerFrames)
                .arg(window.paintedFrames)
                .arg(perfPalmDetections)
                .arg(perfPalmReuseFrames)
                .arg(perfTrackingFallbacks)
                .arg(window.palmModel.p50, 0, 'f', 2)
                .arg(window.palmModel.p95, 0, 'f', 2)
                .arg(window.handModel.p50, 0, 'f', 2)
                .arg(window.handModel.p95, 0, 'f', 2);
            appendRunLog(config_.outputDir, line);
            perfVisionMs = 0.0;
            perfSegmentationMs = 0.0;
            perfRenderMs = 0.0;
            perfOverlayMs = 0.0;
            perfArtifactMs = 0.0;
            perfDisplayMs = 0.0;
            perfTotalMs = 0.0;
            perfFrames = 0;
            perfSkippedDisplays = 0;
            perfPalmDetections = 0;
            perfPalmReuseFrames = 0;
            perfTrackingFallbacks = 0;
        };

        bool cameraDisconnected = false;
        double firstCapturedAtSec = -1.0;
        while (!stopRequested_.load(std::memory_order_relaxed)) {
            applyScreenshotCommand();
            activeStageCode_.store(4, std::memory_order_relaxed);
            failureStage = QStringLiteral("camera frame wait");
            const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
            if (config_.durationSeconds > 0.0 && elapsed >= config_.durationSeconds) {
                break;
            }

            std::uint64_t frameId = 0;
            double capturedAtSec = 0.0;
            if (!grabber.waitCopy(frame, frameId, capturedAtSec, 500)) {
                ++failedReads;
                if (failedReads >= 10) {
                    cameraDisconnected = true;
                    emit cameraStateChanged(
                        QStringLiteral("disconnected"),
                        QStringLiteral("摄像头断流，已暂停动作与旧轨迹；正在自动重连，重连后需要重新解锁。"),
                        true);
                    emit statusMessage(QStringLiteral("摄像头断流 · 已清空待确认手势 · 正在重连"));
                    appendRunLog(config_.outputDir,
                                 QStringLiteral("camera disconnected after 10 missed frames"));
                    break;
                }
                QThread::msleep(10);
                continue;
            }
            failedReads = 0;
            // Apply toggles after the frame has a capture timestamp but before
            // that frame can become a screenshot candidate.
            applyScreenshotCommand();
            if (firstCapturedAtSec < 0.0) {
                firstCapturedAtSec = capturedAtSec;
            }
            const double gestureTimeSec = std::max(0.0, capturedAtSec - firstCapturedAtSec);
            ++totalFrames;
            if (config_.mirror) {
                cv::flip(frame, frame, 1);
            }
            const auto frameWorkStart = Clock::now();
            double frameVisionMs = 0.0;
            double frameSegmentationMs = 0.0;
            double frameRenderMs = 0.0;

            activeStageCode_.store(5, std::memory_order_relaxed);
            failureStage = QStringLiteral("hand inference");
            const double schedulingFps = grabber.measuredFps();
            if (schedulingFps > 1.0) {
                // Aim for 8-12 full palm refreshes per second independent of
                // camera cadence: 30 FPS -> every 3 frames, 15 FPS -> every 2,
                // 60 FPS -> every 5, while low-rate cameras refresh every frame.
                const int refreshInterval = std::clamp(
                    static_cast<int>(std::ceil(schedulingFps / 12.0)), 1, 6);
                engine.setPalmDetectionInterval(refreshInterval);
            }
            FrameAnalysis analysis = engine.analyze(frame, config_.mirror);
            if (analysis.palmDetectionRan) {
                ++perfPalmDetections;
            } else {
                ++perfPalmReuseFrames;
            }
            if (analysis.trackingFallback) {
                ++perfTrackingFallbacks;
            }
            frameVisionMs = std::chrono::duration<double, std::milli>(
                                Clock::now() - frameWorkStart)
                                .count();
            perfVisionMs += frameVisionMs;
            ++frames;
            if (!analysis.hands.empty()) {
                ++framesWithHands;
                ++totalFramesWithHands;
            }

            const double frameTime = std::chrono::duration<double>(Clock::now() - start).count();
            if (previousFrameTime > 0.0) {
                const double instantFps = 1.0 / std::max(0.001, frameTime - previousFrameTime);
                smoothedFps = smoothedFps * 0.9 + instantFps * 0.1;
            }
            previousFrameTime = frameTime;

            FrameMetrics metrics;
            metrics.inferenceEnabled = true;
            metrics.mirrored = config_.mirror;
            const double measuredCameraFps = grabber.measuredFps() > 0.0
                                                 ? grabber.measuredFps()
                                                 : cameraInfo.actualFps;
            metrics.captureFps = measuredCameraFps;
            metrics.pipelineFps = smoothedFps;
            metrics.palmMs = analysis.palmMs;
            metrics.handMs = analysis.handMs;
            metrics.palmDetectionRan = analysis.palmDetectionRan;
            metrics.palmsReused = analysis.palmsReused;
            metrics.trackingFallback = analysis.trackingFallback;
            const int roleSwapCommand = roleSwapCommand_.exchange(0, std::memory_order_acq_rel);
            if (roleSwapCommand != 0) {
                const bool desiredSwap = roleSwapCommand == 2;
                gesture::RoleSwapResult result = gesture::RoleSwapResult::Busy;
                if (!calibration.capturing()) {
                    result = gestureEngine.setRolesSwapped(desiredSwap);
                }
                if (result == gesture::RoleSwapResult::Busy) {
                    swapRoles_.store(appliedRolesSwapped, std::memory_order_release);
                    const QString message = QStringLiteral(
                        "当前正在聚集、冻结、捏合交互或校准，暂不能切换职责；请先回到空闲状态。");
                    emit roleSwapStateChanged(false, appliedRolesSwapped, message);
                    emit statusMessage(message);
                    appendRunLog(config_.outputDir, QStringLiteral("role swap rejected while busy"));
                } else {
                    appliedRolesSwapped = desiredSwap;
                    appliedSwapRoles_.store(appliedRolesSwapped, std::memory_order_release);
                    const QString message = appliedRolesSwapped
                                                ? QStringLiteral("已切换职责：画面左侧负责聚集，右侧负责张掌冻结；请重新中性解锁。")
                                                : QStringLiteral("已恢复标准职责：画面右侧负责聚集，左侧负责张掌冻结；请重新中性解锁。");
                    emit roleSwapStateChanged(true, appliedRolesSwapped, message);
                    emit statusMessage(message);
                    appendRunLog(config_.outputDir,
                                 appliedRolesSwapped ? QStringLiteral("roles swapped: left gathers")
                                                     : QStringLiteral("roles restored: right gathers"));
                }
            }
            failureStage = QStringLiteral("gesture state update");
            const int oneHandCommand = oneHandCommand_.exchange(0, std::memory_order_acq_rel);
            if (oneHandCommand != 0) {
                const bool enabled = oneHandCommand == 2;
                gestureEngine.setOneHandMode(enabled);
                oneHandMode_.store(enabled, std::memory_order_release);
                lastUnlocked = false;
                const QString message =
                    enabled ? QStringLiteral("单手模式已开启：单手即可解锁、握拳聚集、张掌爆炸与捏合抓取，请重新中性解锁。")
                            : QStringLiteral("单手模式已关闭：已恢复双手分工，请重新中性解锁。");
                emit statusMessage(message);
                appendRunLog(config_.outputDir,
                             enabled ? QStringLiteral("one-hand mode on")
                                     : QStringLiteral("one-hand mode off"));
            }
            const gesture::GestureSnapshot gestureState =
                gestureEngine.update(gestureTimeSec, analysis.hands);
            for (const gesture::GestureEvent& event : gestureState.events) {
                if (event.type == gesture::GestureEventType::RightGatherStarted) {
                    telemetry_.recordGestureConfirmation(static_cast<int>(
                        std::lround(event.confirmationDurationSec * 1000.0)));
                }
            }
            if (gestureState.unlocked != lastUnlocked || gestureState.mode != lastMode ||
                gestureState.left.confirmedPosture != lastLeftConfirmed ||
                gestureState.right.confirmedPosture != lastRightConfirmed) {
                const QString logMessage = QStringLiteral(
                    "手势状态 解锁=%1 模式=%2 左确认=%3 右确认=%4")
                                               .arg(gestureState.unlocked ? 1 : 0)
                                               .arg(QString::fromLatin1(gesture::toString(gestureState.mode)))
                                               .arg(QString::fromLatin1(gesture::toString(gestureState.left.confirmedPosture)))
                                               .arg(QString::fromLatin1(gesture::toString(gestureState.right.confirmedPosture)));
                appendRunLog(config_.outputDir, logMessage);
                lastUnlocked = gestureState.unlocked;
                lastMode = gestureState.mode;
                lastLeftConfirmed = gestureState.left.confirmedPosture;
                lastRightConfirmed = gestureState.right.confirmedPosture;
            }
            int onboardingSignals = 0;
            if (gestureState.unlocked) {
                onboardingSignals |= OnboardingCoach::SignalUnlocked;
            }
            if (gestureState.mode == gesture::InteractionMode::RightGathering) {
                onboardingSignals |= OnboardingCoach::SignalGathering;
            }
            if (gestureState.mode == gesture::InteractionMode::Frozen) {
                onboardingSignals |= OnboardingCoach::SignalFrozen;
            }
            for (const gesture::GestureEvent& event : gestureState.events) {
                if (event.type == gesture::GestureEventType::RightReleaseExplode) {
                    onboardingSignals |= OnboardingCoach::SignalExploded;
                }
                if (event.type == gesture::GestureEventType::LeftPinchStarted ||
                    event.type == gesture::GestureEventType::RightPinchStarted ||
                    event.type == gesture::GestureEventType::LeftFreeze) {
                    onboardingSignals |= OnboardingCoach::SignalPinched;
                }
            }
            if (onboardingSignals != lastOnboardingSignals) {
                lastOnboardingSignals = onboardingSignals;
                emit onboardingSignalsChanged(onboardingSignals);
            }

            failureStage = QStringLiteral("gesture calibration");
            const int calibrationCommand =
                calibrationCommand_.exchange(0, std::memory_order_acq_rel);
            if (calibrationCommand >= 1 && calibrationCommand <= 3 &&
                !calibration.capturing()) {
                const gesture::HandPosture target =
                    calibrationCommand == 1
                        ? gesture::HandPosture::Fist
                        : calibrationCommand == 2 ? gesture::HandPosture::Open
                                                  : gesture::HandPosture::Pinch;
                const gesture::CaptureStatus started =
                    calibration.startCapture(target, gestureTimeSec);
                lastCaptureAccepted = false;
                lastCaptureRejected = -1;
                lastCapturePercent = -1;
                currentCaptureHint =
                    QStringLiteral("请保持%1姿势稳定，正在等待有效样本…")
                        .arg(postureNameZh(started.target));
                emitCalibrationStatus(calibrationCommand == 1
                                          ? QStringLiteral("fist")
                                          : calibrationCommand == 2
                                                ? QStringLiteral("open")
                                                : QStringLiteral("pinch"),
                                      0.0,
                                      currentCaptureHint);
            } else if (calibrationCommand == 4) {
                // Always measure against the shipped defaults so repeated
                // applications cannot compound previous personal margins.
                gesture::GestureConfig baseline = calibrationBaseline;
                baseline.flingSensitivity = currentTuning.flingSensitivity;
                const gesture::CalibrationResult result = calibration.result(baseline);
                if (result.valid) {
                    QString saveError;
                    if (!saveCalibrationDataset(result.dataset, &saveError)) {
                        appendRunLog(config_.outputDir,
                                     QStringLiteral("calibration save failed: %1").arg(saveError));
                        emitCalibrationStatus(
                            QStringLiteral("idle"), 0.0,
                            QStringLiteral("新阈值未通过持久化校验，原个人配置保持不变：%1")
                                .arg(saveError));
                    } else {
                        activeGestureConfig = result.config;
                        activeGestureConfig.flingSensitivity = currentTuning.flingSensitivity;
                        gestureEngine = gesture::GestureEngine(activeGestureConfig);
                        gestureEngine.setRolesSwapped(appliedRolesSwapped);
                        gestureEngine.setOneHandMode(oneHandMode_.load(std::memory_order_acquire));
                        personalProfile = true;
                        emit calibrationProfileChanged(thresholdSummary(result.thresholds), true);
                        emitCalibrationStatus(
                            QStringLiteral("idle"), 0.0,
                            QStringLiteral("个人阈值已校验并应用，请双手放松并分开，等待重新解锁。"));
                    }
                } else {
                    emitCalibrationStatus(
                        QStringLiteral("idle"), 0.0,
                        QStringLiteral("有效样本仍不足（每种姿势至少 %1 帧），请补采后再应用。")
                            .arg(gesture::GestureCalibrationSession::kMinSamplesPerGesture));
                }
            } else if (calibrationCommand == -1) {
                calibration.clear();
                activeGestureConfig = calibrationBaseline;
                activeGestureConfig.flingSensitivity = currentTuning.flingSensitivity;
                gestureEngine = gesture::GestureEngine(activeGestureConfig);
                gestureEngine.setRolesSwapped(appliedRolesSwapped);
                gestureEngine.setOneHandMode(oneHandMode_.load(std::memory_order_acquire));
                personalProfile = false;
                QString clearError;
                if (!clearCalibrationDataset(&clearError)) {
                    appendRunLog(config_.outputDir,
                                 QStringLiteral("calibration clear failed: %1").arg(clearError));
                }
                emit calibrationProfileChanged(QString(), false);
                emitCalibrationStatus(
                    QStringLiteral("idle"), 0.0,
                    QStringLiteral("已恢复默认阈值；请双手放松并分开，等待重新解锁。"));
            }

            if (calibration.capturing()) {
                const gesture::CaptureStatus captureStatus =
                    calibration.update(gestureTimeSec, gestureState);
                const int percent = static_cast<int>(std::lround(captureStatus.progress * 100.0));
                if (percent != lastCapturePercent ||
                    captureStatus.acceptedThisFrame != lastCaptureAccepted ||
                    captureStatus.rejectedSamples != lastCaptureRejected ||
                    captureStatus.finished) {
                    lastCapturePercent = percent;
                    lastCaptureAccepted = captureStatus.acceptedThisFrame;
                    lastCaptureRejected = captureStatus.rejectedSamples;
                    const QString phase = captureStatus.finished
                                              ? QStringLiteral("idle")
                                              : captureStatus.target == gesture::HandPosture::Fist
                                                    ? QStringLiteral("fist")
                                                    : captureStatus.target == gesture::HandPosture::Open
                                                          ? QStringLiteral("open")
                                                          : QStringLiteral("pinch");
                    currentCaptureHint = captureHint(captureStatus);
                    emitCalibrationStatus(phase,
                                          captureStatus.finished ? 1.0 : captureStatus.progress,
                                          currentCaptureHint, &captureStatus);
                }
            }

            const double frameDelta = previousLoopTime >= 0.0
                                          ? std::clamp(elapsed - previousLoopTime, 0.0, 0.12)
                                          : 1.0 / 60.0;
            previousLoopTime = elapsed;

            failureStage = QStringLiteral("visual tuning update");
            const unsigned int tuningRevision =
                tuningRevision_.load(std::memory_order_acquire);
            if (tuningRevision != lastTuningRevision) {
                lastTuningRevision = tuningRevision;
                currentTuning = visualTuning();
                configureRendererBackend();
                particleWorld.setDensityScale(currentTuning.densityScale);
                particleWorld.setOrbSizeScale(currentTuning.orbSizeScale);
                particleWorld.setFlingSensitivity(currentTuning.flingSensitivity);
                interaction.setFlingSensitivity(currentTuning.flingSensitivity);
                gestureEngine.setFlingSensitivity(currentTuning.flingSensitivity);
                activeGestureConfig.flingSensitivity = currentTuning.flingSensitivity;
                if (currentTuning.occlusionEnabled && !previousOcclusionEnabled) {
                    personSegmenter.reset();
                    maskRefiner.reset();
                    cachedPersonMask.release();
                    lastPersonMaskMs = 0.0;
                }
                previousOcclusionEnabled = currentTuning.occlusionEnabled;
                if (currentTuning.videoEnhancementEnabled != previousVideoEnhancementEnabled) {
                    videoEnhancer.reset();
                    previousVideoEnhancementEnabled = currentTuning.videoEnhancementEnabled;
                }
            }

            const float orbitYaw = pendingOrbitYaw_.exchange(0.0F, std::memory_order_relaxed);
            const float orbitPitch = pendingOrbitPitch_.exchange(0.0F, std::memory_order_relaxed);
            failureStage = QStringLiteral("particle interaction");
            interaction.nudgeOrbit(orbitYaw, orbitPitch, gestureState);
            interaction.update(gestureState, frameDelta, frame.cols, frame.rows);
            const interaction::InteractionStatus interactionStatus = interaction.status();

            const cv::Vec3f palmTargetWorld = camera.unprojectToPlaneZ(
                gestureState.right.palmCenterPx, frame.cols, frame.rows, 0.0F);
            particleWorld.setPalmTargetWorld(
                palmTargetWorld,
                gestureState.unlocked && gestureState.right.active);
            // Particle-side state feedback: a hand that just left the frame dims
            // the field instead of popping a status banner.
            particleWorld.setHandFeedback(
                gestureState.unlocked &&
                (gestureState.right.recentlyLost || gestureState.left.recentlyLost));
            const cv::Vec3f prayerLeftWorld = camera.unprojectToPlaneZ(
                gestureState.left.palmCenterPx, frame.cols, frame.rows, 0.0F);
            particleWorld.setPrayerState(gestureState.prayer.active,
                                         gestureState.prayer.compression,
                                         prayerLeftWorld, palmTargetWorld);
            for (const gesture::GestureEvent& event : gestureState.events) {
                if (event.type == gesture::GestureEventType::CircleSwept) {
                    particleWorld.applyCircleVortex(palmTargetWorld, event.circleDirection,
                                                    event.circleTurns);
                }
            }
            failureStage = QStringLiteral("particle simulation");
            particleWorld.handleGestureEvents(gestureState.events, gestureState);
            particleWorld.advance(frameDelta);
            cv::Mat personMask;
            double personMaskMs = 0.0;
            bool refreshMaskMeasured = false;
            failureStage = QStringLiteral("person segmentation");
            const bool needsMatte = currentTuning.occlusionEnabled ||
                                    (currentTuning.videoEnhancementEnabled &&
                                     currentTuning.cinematicStrength > 0.01F);
            if (personSegmenter.ready() && needsMatte) {
                const bool refreshMask = cachedPersonMask.empty() ||
                                         cachedPersonMask.size() != frame.size() ||
                                         (frames % 2) == 0;
                if (refreshMask) {
                    refreshMaskMeasured = true;
                    cv::Mat freshMask = personSegmenter.estimate(frame, &lastPersonMaskMs);
                    if (!freshMask.empty()) {
                        cv::Mat refinedMask = maskRefiner.refine(frame, freshMask);
                        cachedPersonMask = refinedMask.empty() ? std::move(freshMask)
                                                                : std::move(refinedMask);
                    }
                }
                personMask = cachedPersonMask;
                personMaskMs = lastPersonMaskMs;
            }
            frameSegmentationMs = refreshMaskMeasured ? personMaskMs : 0.0;
            perfSegmentationMs += frameSegmentationMs;
            activeStageCode_.store(10, std::memory_order_relaxed);
            failureStage = QStringLiteral("camera display grade");
            const bool pureBlackBackground = currentTuning.pureBlackBackground;
            particles::D3D11Renderer::VideoGrade gpuVideoGrade;
            if (currentTuning.videoEnhancementEnabled && !pureBlackBackground) {
                if (gpuReady && activeRendererBackend == 1) {
                    const vision::VideoEnhancer::GradeParameters grade =
                        videoEnhancer.analyzeForGpu(
                            frame, personMask, static_cast<float>(frameDelta),
                            currentTuning.videoEnhancementStrength,
                            currentTuning.cinematicStrength);
                    gpuVideoGrade.exposureEv = grade.exposureEv;
                    gpuVideoGrade.whiteBalanceB = grade.whiteBalanceB;
                    gpuVideoGrade.whiteBalanceG = grade.whiteBalanceG;
                    gpuVideoGrade.whiteBalanceR = grade.whiteBalanceR;
                    gpuVideoGrade.enhancementStrength = grade.enhancementStrength;
                    gpuVideoGrade.cinematicStrength = grade.cinematicStrength;
                } else {
                    videoEnhancer.process(frame, personMask, static_cast<float>(frameDelta),
                                          currentTuning.videoEnhancementStrength,
                                          currentTuning.cinematicStrength);
                }
            }
            failureStage = QStringLiteral("particle render");
            // Pure black sky: the renderer receives a black display frame and no
            // person mask, so the result is stars only. Detection already used the
            // real frame, and diagnostics still draw onto the black frame after.
            cv::Mat displayMask = personMask;
            if (pureBlackBackground) {
                frame.setTo(cv::Scalar::all(0));
                displayMask = cv::Mat();
            }
            const auto renderStart = Clock::now();
            bool rendered = false;
            if (gpuReady && activeRendererBackend == 1) {
                rendered = gpuRenderer.render(frame, particleWorld, currentTuning, displayMask,
                                              gpuVideoGrade);
                if (!rendered) {
                    gpuRenderer.shutdown();
                    gpuReady = false;
                    activeRendererBackend = 0;
                    const QString message = QStringLiteral(
                        "D3D11 渲染中断，已在本帧自动回退 CPU。");
                    appendRunLog(config_.outputDir, message);
                    emit statusMessage(message);
                    if (currentTuning.videoEnhancementEnabled) {
                        videoEnhancer.process(frame, personMask, static_cast<float>(frameDelta),
                                              currentTuning.videoEnhancementStrength,
                                              currentTuning.cinematicStrength);
                    }
                }
            }
            if (!rendered) {
                particleRenderer.render(frame, particleWorld, currentTuning, displayMask);
            }
            frameRenderMs = std::chrono::duration<double, std::milli>(
                                Clock::now() - renderStart)
                                .count();
            perfRenderMs += frameRenderMs;
            failureStage = QStringLiteral("interaction overlay");
            const auto overlayStart = Clock::now();
            const particles::ParticleWorldStats particleStats = particleWorld.stats();
            failureStage = QStringLiteral("vision overlay");
            const bool diagnostics = diagnosticsVisible_.load(std::memory_order_relaxed) ||
                                     calibration.capturing();
            if (diagnostics) {
                interaction.drawOverlay(frame);
                drawOverlay(frame, analysis, metrics, &gestureState, false);
            }
            perfOverlayMs += std::chrono::duration<double, std::milli>(Clock::now() - overlayStart)
                                 .count();

            // Candidate selection is part of the same enabled interval and
            // capture-time boundary as latest_ui.jpg.
            screenshotSession.consider(frame, static_cast<int>(analysis.hands.size()),
                                       capturedAtSec);

            failureStage = QStringLiteral("artifact image write");
            const auto artifactStart = Clock::now();
            activeStageCode_.store(11, std::memory_order_relaxed);
            if (screenshotSession.accepts(capturedAtSec) && artifactWriter.accepting() &&
                elapsed - lastArtifactTime >= 1.0) {
                lastArtifactTime = elapsed;
                artifactWriter.submit(frame.clone());
            }
            perfArtifactMs += std::chrono::duration<double, std::milli>(Clock::now() - artifactStart)
                                  .count();

            if (displayFrameInFlight_.exchange(true, std::memory_order_acq_rel)) {
                // The Qt thread has not consumed the previous frame yet. Skip
                // RGB conversion and signal queuing so latency cannot build up.
                ++perfFrames;
                ++perfSkippedDisplays;
                const double frameWorkMs = std::chrono::duration<double, std::milli>(
                                               Clock::now() - frameWorkStart)
                                               .count();
                perfTotalMs += frameWorkMs;
                telemetry_.recordWorkerFrame(
                    static_cast<int>(std::lround(frameWorkMs)),
                    static_cast<int>(std::lround(frameVisionMs)),
                    static_cast<int>(std::lround(frameRenderMs)),
                    static_cast<int>(std::lround(frameSegmentationMs)),
                    static_cast<int>(std::lround(analysis.palmMs)),
                    analysis.palmDetectionRan,
                    static_cast<int>(std::lround(analysis.handMs)),
                    analysis.attemptedHands > 0, true);
                flushPerformanceLog(elapsed);
                continue;
            }

            failureStage = QStringLiteral("display image conversion");
            const auto displayStart = Clock::now();
            cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);
            const QImage view(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                              QImage::Format_RGB888);

            failureStage = QStringLiteral("status text assembly");
            const auto displayPosture = [](const gesture::HandSnapshot& hand) {
                return hand.confirmedPosture != gesture::HandPosture::Unknown
                           ? hand.confirmedPosture
                           : hand.rawPosture;
            };
            const auto postureZh = [](gesture::HandPosture posture) {
                switch (posture) {
                    case gesture::HandPosture::Neutral: return QStringLiteral("放松");
                    case gesture::HandPosture::Open: return QStringLiteral("张掌");
                    case gesture::HandPosture::Fist: return QStringLiteral("握拳");
                    case gesture::HandPosture::Pinch: return QStringLiteral("捏合");
                    case gesture::HandPosture::Unknown: default: return QStringLiteral("其他");
                }
            };
            const QString leftText = postureZh(displayPosture(gestureState.left));
            const QString rightText = postureZh(displayPosture(gestureState.right));
            const QString particleStateText = particleStats.frozen
                ? QStringLiteral("冻结")
                : particleStats.gatheredCount > 0
                      ? QStringLiteral("聚集 %1").arg(particleStats.gatheredCount)
                      : particleStats.launchedCount > 0
                            ? QStringLiteral("发射 %1").arg(particleStats.launchedCount)
                            : particleStats.explodingCount > 0
                                  ? QStringLiteral("扩散 %1").arg(particleStats.explodingCount)
                                  : QStringLiteral("漂浮");
            const QString occlusionText = !currentTuning.occlusionEnabled
                                              ? QStringLiteral("遮挡关闭")
                                              : personSegmenter.ready() && !personMask.empty()
                                                    ? QStringLiteral("遮挡 %1 ms")
                                                          .arg(personMaskMs, 0, 'f', 1)
                                                    : QStringLiteral("遮挡不可用");
            const QString particleText = QStringLiteral("%1 · %2 · %3 粒")
                                             .arg(particleStateText)
                                             .arg(occlusionText)
                                             .arg(particleWorld.activeParticleCount());

            QString headline;
            QString detail;
            const bool rolesSwapped = appliedRolesSwapped;
            const QString controlSide = rolesSwapped ? QStringLiteral("画面右侧")
                                                     : QStringLiteral("画面左侧");
            const QString gatherSide = rolesSwapped ? QStringLiteral("画面左侧")
                                                    : QStringLiteral("画面右侧");
            const auto logicalSideName = [&](bool leftLogical) {
                if (!rolesSwapped) {
                    return leftLogical ? QStringLiteral("画面左侧") : QStringLiteral("画面右侧");
                }
                return leftLogical ? QStringLiteral("画面右侧") : QStringLiteral("画面左侧");
            };
            if (calibration.capturing()) {
                headline = QStringLiteral("手势校准中 · %1%").arg(lastCapturePercent);
                detail = currentCaptureHint + QStringLiteral("  ·  采集期间仍可观察实时粒子效果");
            } else if (!gestureState.unlocked) {
                headline = QStringLiteral("等待中性解锁 %1%")
                               .arg(gestureState.unlockProgress * 100.0F, 0, 'f', 0);
                switch (gestureState.guidance.type) {
                    case gesture::GestureGuidance::NeedBothHands:
                        if (gestureState.guidance.missingLeft &&
                            gestureState.guidance.missingRight) {
                            detail = QStringLiteral("双手放松入镜：尚未检测到左右手");
                        } else if (gestureState.guidance.missingLeft) {
                            detail = QStringLiteral("双手放松入镜：缺少%1的手")
                                         .arg(logicalSideName(true));
                        } else {
                            detail = QStringLiteral("双手放松入镜：缺少%1的手")
                                         .arg(logicalSideName(false));
                        }
                        break;
                    case gesture::GestureGuidance::RelaxBothHands:
                        detail = QStringLiteral("请同时放松双手，手指自然弯曲并让两手分开");
                        break;
                    case gesture::GestureGuidance::RelaxLeftHand:
                        detail = QStringLiteral("%1的手请放松，另一只手保持不动")
                                     .arg(logicalSideName(true));
                        break;
                    case gesture::GestureGuidance::RelaxRightHand:
                        detail = QStringLiteral("%1的手请放松，另一只手保持不动")
                                     .arg(logicalSideName(false));
                        break;
                    case gesture::GestureGuidance::HandsTooClose:
                        detail = QStringLiteral("双手已放松，请再分开一些并保持约半秒");
                        break;
                    case gesture::GestureGuidance::HoldNeutral:
                    default:
                        detail = QStringLiteral("保持双手放松并分开约半秒 · 解锁进度 %1%")
                                     .arg(gestureState.guidance.progress * 100.0F, 0, 'f', 0);
                        break;
                }
            } else if (gestureState.mode == gesture::InteractionMode::Frozen) {
                headline = QStringLiteral("时间已冻结");
                detail = QStringLiteral("%1握拳恢复 · %1捏合拖视角 · %2捏合抓粒子 · 双手短暂遮挡会暂停动作")
                             .arg(controlSide, gatherSide);
            } else if (gestureState.mode == gesture::InteractionMode::RightGathering) {
                headline = QStringLiteral("能量正在聚集");
                detail = QStringLiteral(
                    "%1保持握拳蓄力 · 缓慢张掌原地爆炸 · 快速直线甩掌发射 · 当前 %2")
                             .arg(gatherSide, particleText);
            } else if (gestureState.guidance.type == gesture::GestureGuidance::ConfirmGather) {
                headline = QStringLiteral("握拳确认中 %1%")
                               .arg(gestureState.guidance.progress * 100.0F, 0, 'f', 0);
                detail = QStringLiteral("%1保持握拳，进度环完成即开始聚集 · 当前 %2")
                             .arg(gatherSide, particleText);
            } else {
                headline = QStringLiteral("已解锁 · 空闲");
                detail = QStringLiteral(
                    "%1  ·  左手：%2  ·  右手：%3  ·  管线 %4 fps")
                             .arg(rolesSwapped
                                      ? QStringLiteral("画面左侧握拳聚集 · 画面右侧张掌冻结")
                                      : QStringLiteral("画面右侧握拳聚集 · 画面左侧张掌冻结"))
                             .arg(leftText, rightText)
                             .arg(smoothedFps, 0, 'f', 1);
            }
            if (rolesSwapped) {
                detail.prepend(QStringLiteral("左右职责已互换  ·  "));
            }
            QString interactionText = QStringLiteral("无");
            if (interactionStatus.orbitActive) {
                interactionText = QStringLiteral("相机环绕 水平 %1° 俯仰 %2°")
                                      .arg(interactionStatus.yawDegrees, 0, 'f', 1)
                                      .arg(interactionStatus.pitchDegrees, 0, 'f', 1);
            } else if (interactionStatus.grabHeld) {
                interactionText = QStringLiteral("已抓取 %1 颗粒子").arg(interactionStatus.selectedCount);
            } else if (interactionStatus.flying) {
                interactionText = QStringLiteral("局部飞行 %1 颗粒子").arg(interactionStatus.flyingCount);
            }
            if (interactionStatus.orbitActive || interactionStatus.grabHeld || interactionStatus.flying) {
                detail.prepend(interactionText + QStringLiteral("  ·  "));
            }

            const QString buildPrefix =
#if defined(_DEBUG)
                QStringLiteral("Debug 构建（性能较低）  |  ");
#else
                QString();
#endif
            const QString finalStatus = buildPrefix + QStringLiteral(
                "%1  |  %2 %3×%4  |  采集 %5 fps  |  管线 %6 fps  |  手掌 %7 ms  |  手部 %8 ms  |  左手：%9  |  右手：%10  |  粒子：%11  |  控制：%12  |  交互：%13")
                                           .arg(headline)
                                           .arg(QString::fromStdString(cameraInfo.backendName))
                                           .arg(cameraInfo.actualWidth)
                                           .arg(cameraInfo.actualHeight)
                                           .arg(measuredCameraFps, 0, 'f', 1)
                                           .arg(smoothedFps, 0, 'f', 1)
                                           .arg(analysis.palmMs, 0, 'f', 1)
                                           .arg(analysis.handMs, 0, 'f', 1)
                                           .arg(leftText, rightText, particleText)
                                           .arg(rolesSwapped ? QStringLiteral("左右互换") : QStringLiteral("标准"))
                                           .arg(interactionText);
            failureStage = QStringLiteral("display frame emission");
            activeStageCode_.store(12, std::memory_order_relaxed);
            const double emittedAtSec =
                std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
            emit frameReady(view.copy(), headline + '\n' + detail + '\n' + finalStatus,
                            static_cast<quint64>(frameId), capturedAtSec, emittedAtSec);
            const auto frameWorkEnd = Clock::now();
            perfDisplayMs += std::chrono::duration<double, std::milli>(frameWorkEnd - displayStart)
                                 .count();
            const double frameWorkMs =
                std::chrono::duration<double, std::milli>(frameWorkEnd - frameWorkStart).count();
            perfTotalMs += frameWorkMs;
            telemetry_.recordWorkerFrame(
                static_cast<int>(std::lround(frameWorkMs)),
                static_cast<int>(std::lround(frameVisionMs)),
                static_cast<int>(std::lround(frameRenderMs)),
                static_cast<int>(std::lround(frameSegmentationMs)),
                static_cast<int>(std::lround(analysis.palmMs)),
                analysis.palmDetectionRan,
                static_cast<int>(std::lround(analysis.handMs)),
                analysis.attemptedHands > 0, false);
            ++perfFrames;
            flushPerformanceLog(elapsed);
        }

        activeStageCode_.store(15, std::memory_order_relaxed);
        grabber.stop();
        capture.release();
        if (cameraDisconnected && !stopRequested_.load(std::memory_order_relaxed)) {
            personSegmenter.reset();
            QThread::msleep(350);
            continue;
        }
        applyScreenshotCommand();
        const bool saveBest = screenshotSession.enabled() && screenshotSession.hasBest() &&
                              artifactWriter.accepting();
        cv::Mat bestToSave;
        if (saveBest) {
            bestToSave = screenshotSession.bestImage();
        }
        activeStageCode_.store(14, std::memory_order_relaxed);
        artifactWriter.stop();
        if (!bestToSave.empty()) {
            cv::imwrite((outputDir / "best_ui.jpg").string(), bestToSave);
        }
        break;
        }  // camera reconnect loop

        activeStageCode_.store(14, std::memory_order_relaxed);
        artifactWriter.stop();
        const PerformanceSummary runSummary = telemetry_.summary();
        appendRunLog(
            config_.outputDir,
            QStringLiteral(
                "perf_summary worker_frames=%1 painted_frames=%2 skipped=%3 work_p50=%4 work_p95=%5 vision_p95=%6 render_p95=%7 seg_p95=%8 confirm_p95=%9 queue_p95=%10 latency_p50=%11 latency_p95=%12 palm_p95=%13 hand_p95=%14")
                .arg(runSummary.workerFrames)
                .arg(runSummary.paintedFrames)
                .arg(runSummary.skippedDisplays)
                .arg(runSummary.run.work.p50, 0, 'f', 2)
                .arg(runSummary.run.work.p95, 0, 'f', 2)
                .arg(runSummary.run.vision.p95, 0, 'f', 2)
                .arg(runSummary.run.render.p95, 0, 'f', 2)
                .arg(runSummary.run.segmentation.p95, 0, 'f', 1)
                .arg(runSummary.run.gestureConfirmation.p95, 0, 'f', 1)
                .arg(runSummary.run.queue.p95, 0, 'f', 2)
                .arg(runSummary.run.appLatency.p50, 0, 'f', 2)
                .arg(runSummary.run.appLatency.p95, 0, 'f', 2)
                .arg(runSummary.run.palmModel.p95, 0, 'f', 2)
                .arg(runSummary.run.handModel.p95, 0, 'f', 2));
        const QString summary = QStringLiteral(
            "结束：处理 %1 帧，其中 %2 帧检测到手部；截图保存%3；输出目录 %4")
            .arg(totalFrames)
            .arg(totalFramesWithHands)
            .arg(screenshotSavingRequested_.load(std::memory_order_acquire)
                     ? QStringLiteral("开启")
                     : QStringLiteral("关闭"))
            .arg(QString::fromStdString(outputDir.string()));
        emit runFinished(summary);
        appendRunLog(config_.outputDir, QStringLiteral("worker run finished"));
    } catch (const cv::Exception& exception) {
        const QString detail = QString::fromUtf8(exception.what());
        appendRunLog(config_.outputDir,
                     QStringLiteral("worker exception (OpenCV) at [%1]: %2")
                         .arg(failureStage, detail));
        emit errorOccurred(QStringLiteral("OpenCV 错误：%1").arg(detail));
        emit runFinished(QStringLiteral("异常结束"));
    } catch (const std::exception& exception) {
        const QString detail = QString::fromUtf8(exception.what());
        appendRunLog(config_.outputDir,
                     QStringLiteral("worker exception (std) at [%1]: %2")
                         .arg(failureStage, detail));
        emit errorOccurred(QStringLiteral("运行错误：%1").arg(detail));
        emit runFinished(QStringLiteral("异常结束"));
    } catch (...) {
        const QString detail = QStringLiteral("未知的非标准 C++ 异常");
        appendRunLog(config_.outputDir,
                     QStringLiteral("worker exception (unknown) at [%1]: %2")
                         .arg(failureStage, detail));
        emit errorOccurred(QStringLiteral("运行错误：%1").arg(detail));
        emit runFinished(QStringLiteral("异常结束"));
    }
}

}  // namespace aether::app
