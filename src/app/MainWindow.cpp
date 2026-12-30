#include "app/MainWindow.h"

#include "app/ControlPanel.h"
#include "app/OperationGuide.h"

#include <QApplication>
#include <QCloseEvent>
#include <QCoreApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QEvent>
#include <QFontMetrics>
#include <QFrame>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QPainter>
#include <QPainterPath>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QSettings>
#include <QStatusBar>
#include <QTextBrowser>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>

namespace aether::app {
namespace {

constexpr auto kSettingsOrganization = "AETHER";
constexpr auto kSettingsApplication = "AETHER";

QSettings visualSettings() {
    return QSettings(QSettings::IniFormat, QSettings::UserScope,
                     QString::fromLatin1(kSettingsOrganization),
                     QString::fromLatin1(kSettingsApplication));
}

bool loadFullscreenPreference() {
    QSettings settings = visualSettings();
    return settings.value(QStringLiteral("display/fullscreen"), true).toBool();
}

bool loadOnboardingCompleted() {
    QSettings settings = visualSettings();
    return settings.value(QStringLiteral("onboarding/completed"), false).toBool();
}

void saveOnboardingCompleted() {
    QSettings settings = visualSettings();
    settings.setValue(QStringLiteral("onboarding/completed"), true);
    settings.sync();
}

particles::VisualTuning readVisualTuning() {
    particles::VisualTuning tuning;
    QSettings settings = visualSettings();
    settings.beginGroup(QStringLiteral("visual"));
    tuning.densityScale = std::clamp(
        settings.value(QStringLiteral("densityScale"), tuning.densityScale).toFloat(),
        0.45F, 1.50F);
    tuning.orbSizeScale = std::clamp(
        settings.value(QStringLiteral("orbSizeScale"), tuning.orbSizeScale).toFloat(),
        0.55F, 1.50F);
    tuning.particleSizeScale = std::clamp(
        settings.value(QStringLiteral("particleSizeScale"), tuning.particleSizeScale).toFloat(),
        0.55F, 1.45F);
    tuning.flingSensitivity = std::clamp(
        settings.value(QStringLiteral("flingSensitivity"), tuning.flingSensitivity).toFloat(),
        0.50F, 2.00F);
    tuning.bloomStrength = std::clamp(
        settings.value(QStringLiteral("bloomStrength"), tuning.bloomStrength).toFloat(),
        0.0F, 1.50F);
    tuning.trailStrength = std::clamp(
        settings.value(QStringLiteral("trailStrength"), tuning.trailStrength).toFloat(),
        0.20F, 1.50F);
    tuning.coreGlow = std::clamp(
        settings.value(QStringLiteral("coreGlow"), tuning.coreGlow).toFloat(),
        0.0F, 2.00F);
    tuning.impactStrength = std::clamp(
        settings.value(QStringLiteral("impactStrength"), tuning.impactStrength).toFloat(),
        0.0F, 1.80F);
    // Missing in pre-0.3.1 advanced-panel configs: keep the shared 14 px default.
    tuning.nearBokehRadiusPx = std::clamp(
        settings.value(QStringLiteral("nearBokehRadiusPx"), tuning.nearBokehRadiusPx).toFloat(),
        8.0F, 24.0F);
    tuning.occlusionEnabled =
        settings.value(QStringLiteral("occlusionEnabled"), tuning.occlusionEnabled).toBool();
    // Missing keys keep the new pure-black default, so upgrades land on the star sky.
    tuning.pureBlackBackground =
        settings.value(QStringLiteral("pureBlackBackground"), tuning.pureBlackBackground)
            .toBool();
    settings.endGroup();
    tuning.videoEnhancementEnabled = settings.value(
        QStringLiteral("video/enhancementEnabled"), tuning.videoEnhancementEnabled).toBool();
    tuning.videoEnhancementStrength = std::clamp(
        settings.value(QStringLiteral("video/enhancementStrength"),
                       tuning.videoEnhancementStrength).toFloat(),
        0.0F, 1.50F);
    tuning.cinematicStrength = std::clamp(
        settings.value(QStringLiteral("video/cinematicStrength"),
                       tuning.cinematicStrength).toFloat(),
        0.0F, 1.20F);
    tuning.immersivePresentation = settings.value(
        QStringLiteral("display/immersivePresentation"),
        tuning.immersivePresentation).toBool();
    tuning.rendererBackend = static_cast<particles::RendererBackendChoice>(std::clamp(
        settings.value(QStringLiteral("renderer/backend"),
                       static_cast<int>(tuning.rendererBackend)).toInt(),
        0, 2));
    // A hand-edited ini can contain "nan" or "inf"; fall back to defaults there.
    return particles::sanitizeVisualTuning(tuning);
}

gesture::HandPosture postureForControlCode(int code) {
    switch (code) {
        case 1: return gesture::HandPosture::Fist;
        case 2: return gesture::HandPosture::Open;
        case 3: return gesture::HandPosture::Pinch;
        default: return gesture::HandPosture::Unknown;
    }
}

}  // namespace

class VideoCanvas final : public QWidget {
public:
    explicit VideoCanvas(QWidget* parent = nullptr) : QWidget(parent) {
        setMinimumSize(700, 460);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    }

    void setFrame(const QImage& image, quint64 frameId, double capturedAtSec,
                  std::function<void(double, double)> firstPaintCallback) {
        image_ = image;
        frameId_ = frameId;
        capturedAtSec_ = capturedAtSec;
        firstPaintCallback_ = std::move(firstPaintCallback);
        paintReported_ = image_.isNull();
        update();
    }

    void setOverlayText(const QString& headline, const QString& detail) {
        headline_ = headline;
        detail_ = detail;
        update();
    }

    void setImmersive(bool immersive) {
        if (immersive_ == immersive) {
            return;
        }
        immersive_ = immersive;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setRenderHint(QPainter::TextAntialiasing, true);
        painter.fillRect(rect(), QColor(4, 8, 15));

        const int frameMargin = immersive_ ? 0 : 14;
        const QRect available = rect().adjusted(frameMargin, frameMargin,
                                                -frameMargin, -frameMargin);
        if (image_.isNull()) {
            painter.setPen(QColor(122, 151, 183));
            QFont waitFont(QStringLiteral("Microsoft YaHei UI"));
            waitFont.setPixelSize(16);
            painter.setFont(waitFont);
            painter.drawText(available, Qt::AlignCenter,
                             QStringLiteral("正在连接摄像头与本地模型…"));
            return;
        }

        const QSize targetSize = image_.size().scaled(available.size(), Qt::KeepAspectRatio);
        const QRect target(available.left() + (available.width() - targetSize.width()) / 2,
                           available.top() + (available.height() - targetSize.height()) / 2,
                           targetSize.width(), targetSize.height());
        QPainterPath clip;
        const qreal cornerRadius = immersive_ ? 0.0 : 22.0;
        clip.addRoundedRect(QRectF(target), cornerRadius, cornerRadius);
        painter.save();
        painter.setClipPath(clip);
        painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
        painter.drawImage(target, image_);
        painter.restore();

        if (!immersive_) {
            painter.setPen(QPen(QColor(84, 188, 203, 80), 1.0));
            painter.drawRoundedRect(QRectF(target).adjusted(0.5, 0.5, -0.5, -0.5),
                                    cornerRadius, cornerRadius);
        }

        if (!immersive_ && !headline_.isEmpty()) {
            const int margin = std::clamp(target.width() / 64, 12, 20);
            const int cardWidth = std::min(target.width() - margin * 2,
                                           std::max(330, static_cast<int>(target.width() * 0.66)));
            const int cardHeight = std::clamp(target.height() / 10, 66, 82);
            const QRect cardRect(target.left() + margin, target.top() + margin,
                                 cardWidth, cardHeight);
            painter.setPen(QPen(QColor(116, 220, 228, 46), 1.0));
            painter.setBrush(QColor(4, 12, 24, 203));
            painter.drawRoundedRect(QRectF(cardRect), 15.0, 15.0);
            painter.setPen(Qt::NoPen);
            QColor accent(93, 222, 228);
            if (headline_.contains(QStringLiteral("等待")) ||
                headline_.contains(QStringLiteral("未检测"))) {
                accent = QColor(255, 199, 96);
            } else if (headline_.contains(QStringLiteral("冻结"))) {
                accent = QColor(120, 188, 255);
            } else if (headline_.contains(QStringLiteral("聚集")) ||
                       headline_.contains(QStringLiteral("校准"))) {
                accent = QColor(118, 236, 187);
            }
            painter.setBrush(accent);
            painter.drawRoundedRect(QRectF(cardRect.left() + 10, cardRect.top() + 13,
                                            3, cardRect.height() - 26),
                                    1.5, 1.5);

            const int textLeft = cardRect.left() + 24;
            const int textWidth = cardRect.width() - 38;
            QFont titleFont(QStringLiteral("Microsoft YaHei UI"));
            titleFont.setPixelSize(std::clamp(cardHeight / 3, 17, 21));
            titleFont.setWeight(QFont::DemiBold);
            painter.setFont(titleFont);
            painter.setPen(accent.lighter(128));
            const QFontMetrics titleMetrics(titleFont);
            const QRect titleRect(textLeft, cardRect.top() + 7, textWidth,
                                  static_cast<int>(cardHeight * 0.48));
            painter.drawText(titleRect, Qt::AlignLeft | Qt::AlignVCenter,
                             titleMetrics.elidedText(headline_, Qt::ElideRight, textWidth));

            QFont detailFont(QStringLiteral("Microsoft YaHei UI"));
            detailFont.setPixelSize(std::clamp(cardHeight / 6, 11, 13));
            painter.setFont(detailFont);
            painter.setPen(QColor(211, 225, 242));
            const QFontMetrics detailMetrics(detailFont);
            const QRect detailRect(textLeft, cardRect.top() + static_cast<int>(cardHeight * 0.48),
                                   textWidth, static_cast<int>(cardHeight * 0.42));
            painter.drawText(detailRect, Qt::AlignLeft | Qt::AlignVCenter,
                             detailMetrics.elidedText(detail_, Qt::ElideRight, textWidth));
        }
        painter.end();
        if (!paintReported_) {
            paintReported_ = true;
            const double paintedAtSec =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
            if (firstPaintCallback_) {
                firstPaintCallback_(capturedAtSec_, paintedAtSec);
            }
        }
    }

private:
    QImage image_;
    quint64 frameId_ = 0;
    double capturedAtSec_ = 0.0;
    bool paintReported_ = true;
    std::function<void(double, double)> firstPaintCallback_;
    QString headline_;
    QString detail_;
    bool immersive_ = false;
};

MainWindow::MainWindow(VisionWorker* worker, double autoExitDuration, QWidget* parent)
    : QMainWindow(parent), worker_(worker), autoExitDuration_(autoExitDuration) {
#if defined(_DEBUG)
    setWindowTitle(QStringLiteral("AETHER · 实时手势粒子场 · Debug（性能较低）"));
#else
    setWindowTitle(QStringLiteral("AETHER · 实时手势粒子场"));
#endif
    resize(1480, 850);
    setMinimumSize(1080, 700);
    setFocusPolicy(Qt::StrongFocus);

    auto* central = new QWidget(this);
    auto* centralLayout = new QHBoxLayout(central);
    centralLayout->setContentsMargins(0, 0, 0, 0);
    centralLayout->setSpacing(0);
    canvas_ = new VideoCanvas(central);
    centralLayout->addWidget(canvas_, 1);

    panelScroll_ = new QScrollArea(central);
    panelScroll_->setObjectName(QStringLiteral("panelScroll"));
    panelScroll_->setFrameShape(QFrame::NoFrame);
    panelScroll_->setWidgetResizable(true);
    panelScroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    panelScroll_->setFixedWidth(370);
    panelScroll_->setStyleSheet(QStringLiteral(
        "QScrollArea { background: #09111f; border-left: 1px solid #182b45; }"
        "QScrollBar:vertical { width: 8px; background: #09111f; }"
        "QScrollBar::handle:vertical { min-height: 28px; border-radius: 4px; background: #29415f; }"
        "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"));
    panel_ = new ControlPanel(panelScroll_);
#if defined(_DEBUG)
    if (auto* subtitle = panel_->findChild<QLabel*>(QStringLiteral("panelSubtitle"))) {
        subtitle->setText(QStringLiteral(
            "当前为 Debug 构建，模型推理明显较慢；实时体验请使用 Release 配置。"));
    }
#endif
    panelScroll_->setWidget(panel_);
    centralLayout->addWidget(panelScroll_);
    setCentralWidget(central);

    statusLabel_ = new QLabel(
#if defined(_DEBUG)
        QStringLiteral("Debug 构建：正在初始化摄像头与模型（实时体验请用 Release）…"), this);
#else
        QStringLiteral("正在初始化摄像头与模型…"), this);
#endif
    statusLabel_->setMinimumHeight(27);
    statusLabel_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    statusLabel_->setStyleSheet(QStringLiteral(
        "QLabel { color: #b9cbe2; background: #0a1220; padding: 3px 12px; font-size: 12px; }"));
    statusBar()->setStyleSheet(QStringLiteral("QStatusBar { background: #0a1220; border-top: 1px solid #17283f; } QStatusBar::item { border: none; }"));
    statusBar()->addWidget(statusLabel_, 1);

    createOnboardingCard();
    onboarding_.beginIfPending(loadOnboardingCompleted());
    updateOnboardingCard();

    const particles::VisualTuning tuning = loadVisualTuning();
    panel_->setVisualTuning(tuning);
    panel_->setVisualPreset(static_cast<int>(loadVisualPreset()));
    const bool oneHandMode = loadOneHandMode();
    panel_->setOneHandMode(oneHandMode);
    worker_->setOneHandMode(oneHandMode);
    worker_->setVisualTuning(tuning);
    immersiveActive_ = tuning.immersivePresentation;
    applyPresentationState();
    if (autoExitDuration_ <= 0.0 && loadFullscreenPreference()) {
        // show() is called by main after construction; enter borderless full
        // screen on the next event turn so the first displayed frame is already
        // laid out at the final size.
        QTimer::singleShot(0, this, [this]() { showFullScreen(); });
    }
    settingsSaveTimer_ = new QTimer(this);
    settingsSaveTimer_->setSingleShot(true);
    settingsSaveTimer_->setInterval(280);
    connect(settingsSaveTimer_, &QTimer::timeout, this,
            [this]() { saveVisualTuning(panel_->visualTuning()); });
    closePollTimer_ = new QTimer(this);
    closePollTimer_->setInterval(100);
    connect(closePollTimer_, &QTimer::timeout, this, [this]() {
        if (worker_ == nullptr || worker_->isFinished()) {
            closePollTimer_->stop();
            close();
            return;
        }
        statusLabel_->setText(
            QStringLiteral("正在安全退出：已停止接收新任务，等待“%1”结束后释放资源…")
                .arg(worker_->activeStage()));
    });

    connect(panel_, &ControlPanel::visualTuningChanged, this,
            [this](const particles::VisualTuning& changed) {
                worker_->setVisualTuning(changed);
                if (immersiveActive_ != changed.immersivePresentation) {
                    immersiveActive_ = changed.immersivePresentation;
                    chromeVisible_ = false;
                    applyPresentationState();
                }
                // Apply immediately, but coalesce slider drags into one disk
                // write so the UI thread does not hitch on every tick.
                settingsSaveTimer_->start();
            });
    connect(panel_, &ControlPanel::captureRequested, this, [this](int postureCode) {
        worker_->requestCalibrationCapture(postureForControlCode(postureCode));
    });
    connect(panel_, &ControlPanel::applyCalibrationRequested, this,
            [this]() { worker_->requestApplyCalibration(); });
    connect(panel_, &ControlPanel::resetCalibrationRequested, this,
            [this]() { worker_->requestResetCalibration(); });
    connect(panel_, &ControlPanel::screenshotSavingChanged, this,
            [this](bool enabled) { worker_->setScreenshotEnabled(enabled); });
    connect(panel_, &ControlPanel::retryCameraRequested, this,
            [this]() {
                worker_->requestCameraRetry();
                statusLabel_->setText(QStringLiteral("正在重试打开摄像头…"));
            });
    connect(panel_, &ControlPanel::operationGuideRequested,
            this, &MainWindow::showOperationGuide);
    connect(panel_, &ControlPanel::onboardingRequested, this, [this]() {
        onboarding_.begin();
        updateOnboardingCard();
        statusLabel_->setText(
            QStringLiteral("新手引导已重新开始：按提示依次完成四个动作，也可以随时跳过。"));
    });
    connect(panel_, &ControlPanel::oneHandModeChanged, this, [this](bool enabled) {
        worker_->setOneHandMode(enabled);
        saveOneHandMode(enabled);
        statusLabel_->setText(
            enabled ? QStringLiteral("单手模式已开启：单手完成解锁、聚集、爆炸与捏合抓取，请重新中性解锁。")
                    : QStringLiteral("单手模式已关闭：恢复双手分工，请重新中性解锁。"));
    });
    connect(panel_, &ControlPanel::visualPresetRequested, this, [this](int presetCode) {
        const particles::VisualPreset preset =
            static_cast<particles::VisualPreset>(std::clamp(presetCode, 0, 2));
        const particles::VisualTuning applied =
            particles::applyVisualPreset(preset, panel_->visualTuning());
        panel_->setVisualTuning(applied);
        worker_->setVisualTuning(applied);
        saveVisualTuning(applied);
        saveVisualPreset(preset);
        statusLabel_->setText(
            QStringLiteral("已切换画面预设：%1（甩出灵敏度与显示选项保持不变）")
                .arg(QString::fromLatin1(particles::visualPresetKey(preset))));
    });

    connect(worker_, &VisionWorker::frameReady, this, &MainWindow::onFrameReady,
            Qt::QueuedConnection);
    connect(worker_, &VisionWorker::errorOccurred, this, &MainWindow::onError,
            Qt::QueuedConnection);
    connect(worker_, &VisionWorker::runFinished, this, &MainWindow::onWorkerFinished,
            Qt::QueuedConnection);
    connect(worker_, &VisionWorker::cameraStateChanged, panel_,
            &ControlPanel::setCameraState, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::screenshotStateChanged, panel_,
            &ControlPanel::setScreenshotState, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::roleSwapStateChanged, this,
            [this](bool accepted, bool swapped, const QString& message) {
                Q_UNUSED(accepted);
                Q_UNUSED(swapped);
                statusLabel_->setText(message);
            }, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::calibrationStatusChanged, panel_,
            &ControlPanel::setCalibrationStatus, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::calibrationProfileChanged, panel_,
            &ControlPanel::setCalibrationProfile, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::statusMessage, this, [this](const QString& message) {
        statusLabel_->setText(message);
    }, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::onboardingSignalsChanged, this,
            [this](int signalMask) {
                if (!onboarding_.active()) {
                    return;
                }
                onboarding_.update(signalMask);
                if (!onboarding_.active()) {
                    saveOnboardingCompleted();
                }
                updateOnboardingCard();
            }, Qt::QueuedConnection);
    connect(worker_, &QThread::finished, this, [this]() {
        if (autoExitDuration_ > 0.0 && !closePending_) {
            QCoreApplication::exit(0);
        }
    }, Qt::QueuedConnection);
    // main.cpp owns the worker with unique_ptr and releases it only after the
    // event loop returns. Clear this observer pointer if QObject deletion ever
    // happens earlier so the close poller cannot dereference it.
    connect(worker_, &QObject::destroyed, this, [this]() { worker_ = nullptr; });
}

particles::VisualTuning MainWindow::loadVisualTuning() {
    return readVisualTuning();
}

particles::VisualPreset MainWindow::loadVisualPreset() {
    QSettings settings = visualSettings();
    const QString key = settings.value(QStringLiteral("visual/preset"),
                                       QStringLiteral("nebula")).toString();
    return particles::visualPresetFromKey(key.toUtf8().constData());
}

void MainWindow::saveVisualPreset(particles::VisualPreset preset) {
    QSettings settings = visualSettings();
    settings.setValue(QStringLiteral("visual/preset"),
                      QString::fromLatin1(particles::visualPresetKey(preset)));
}

bool MainWindow::loadOneHandMode() {
    QSettings settings = visualSettings();
    return settings.value(QStringLiteral("gesture/oneHandMode"), false).toBool();
}

void MainWindow::saveOneHandMode(bool enabled) {
    QSettings settings = visualSettings();
    settings.setValue(QStringLiteral("gesture/oneHandMode"), enabled);
}

void MainWindow::saveVisualTuning(const particles::VisualTuning& tuning) {
    QSettings settings = visualSettings();
    settings.beginGroup(QStringLiteral("visual"));
    settings.setValue(QStringLiteral("densityScale"), tuning.densityScale);
    settings.setValue(QStringLiteral("orbSizeScale"), tuning.orbSizeScale);
    settings.setValue(QStringLiteral("particleSizeScale"), tuning.particleSizeScale);
    settings.setValue(QStringLiteral("flingSensitivity"), tuning.flingSensitivity);
    settings.setValue(QStringLiteral("bloomStrength"), tuning.bloomStrength);
    settings.setValue(QStringLiteral("trailStrength"), tuning.trailStrength);
    settings.setValue(QStringLiteral("coreGlow"), tuning.coreGlow);
    settings.setValue(QStringLiteral("impactStrength"), tuning.impactStrength);
    settings.setValue(QStringLiteral("nearBokehRadiusPx"), tuning.nearBokehRadiusPx);
    settings.setValue(QStringLiteral("occlusionEnabled"), tuning.occlusionEnabled);
    settings.setValue(QStringLiteral("pureBlackBackground"), tuning.pureBlackBackground);
    settings.endGroup();
    settings.setValue(QStringLiteral("video/enhancementEnabled"),
                      tuning.videoEnhancementEnabled);
    settings.setValue(QStringLiteral("video/enhancementStrength"),
                      tuning.videoEnhancementStrength);
    settings.setValue(QStringLiteral("video/cinematicStrength"), tuning.cinematicStrength);
    settings.setValue(QStringLiteral("display/immersivePresentation"),
                      tuning.immersivePresentation);
    settings.setValue(QStringLiteral("renderer/backend"),
                      static_cast<int>(tuning.rendererBackend));
}

void MainWindow::saveFullscreenPreference(bool fullscreen) const {
    QSettings settings = visualSettings();
    settings.setValue(QStringLiteral("display/fullscreen"), fullscreen);
}

void MainWindow::createOnboardingCard() {
    if (canvas_ == nullptr || onboardingCard_ != nullptr) {
        return;
    }
    auto* card = new QFrame(canvas_);
    card->setObjectName(QStringLiteral("onboardingCard"));
    card->setAttribute(Qt::WA_StyledBackground, true);
    card->setStyleSheet(QStringLiteral(
        "QFrame#onboardingCard { background: rgba(6, 14, 26, 233); "
        "border: 1px solid #2a4767; border-radius: 14px; }"
        "QLabel { color: #b9cbe2; background: transparent; }"
        "QLabel#onboardingStep { color: #58dbe2; font-size: 11px; font-weight: 700; "
        "letter-spacing: 1px; }"
        "QLabel#onboardingTitle { color: #f4f8ff; font-size: 16px; font-weight: 700; }"
        "QLabel#onboardingDetail { color: #9fb4ce; font-size: 12px; }"
        "QProgressBar { background: #1a2a42; border: none; border-radius: 3px; "
        "min-height: 5px; max-height: 5px; }"
        "QProgressBar::chunk { background: #53d7dc; border-radius: 3px; }"
        "QPushButton { color: #aebfd4; background: #1a2a42; border: none; "
        "border-radius: 8px; padding: 5px 14px; font-size: 11px; }"
        "QPushButton:hover { color: white; background: #263d5c; }"));

    auto* layout = new QVBoxLayout(card);
    layout->setContentsMargins(18, 14, 18, 14);
    layout->setSpacing(6);
    onboardingStepLabel_ = new QLabel(card);
    onboardingStepLabel_->setObjectName(QStringLiteral("onboardingStep"));
    layout->addWidget(onboardingStepLabel_);
    onboardingTitleLabel_ = new QLabel(card);
    onboardingTitleLabel_->setObjectName(QStringLiteral("onboardingTitle"));
    onboardingTitleLabel_->setWordWrap(true);
    layout->addWidget(onboardingTitleLabel_);
    onboardingDetailLabel_ = new QLabel(card);
    onboardingDetailLabel_->setObjectName(QStringLiteral("onboardingDetail"));
    onboardingDetailLabel_->setWordWrap(true);
    layout->addWidget(onboardingDetailLabel_);
    onboardingProgress_ = new QProgressBar(card);
    onboardingProgress_->setRange(0, 100);
    onboardingProgress_->setTextVisible(false);
    layout->addWidget(onboardingProgress_);

    auto* actionRow = new QHBoxLayout();
    actionRow->setContentsMargins(0, 4, 0, 0);
    actionRow->addStretch(1);
    auto* skipButton = new QPushButton(QStringLiteral("跳过引导"), card);
    skipButton->setCursor(Qt::PointingHandCursor);
    skipButton->setToolTip(QStringLiteral("关闭引导；之后可从侧栏“重看新手引导”再次打开"));
    actionRow->addWidget(skipButton);
    layout->addLayout(actionRow);

    connect(skipButton, &QPushButton::clicked, this, [this]() {
        onboarding_.skip();
        saveOnboardingCompleted();
        updateOnboardingCard();
        statusLabel_->setText(
            QStringLiteral("已跳过新手引导；可在侧栏“重看新手引导”随时重开。"));
    });

    onboardingCard_ = card;
    onboardingCard_->hide();
    canvas_->installEventFilter(this);
}

void MainWindow::updateOnboardingCard() {
    if (onboardingCard_ == nullptr) {
        return;
    }
    if (!onboarding_.active()) {
        onboardingCard_->hide();
        return;
    }

    QString title;
    QString detail;
    switch (onboarding_.step()) {
        case OnboardingCoach::Step::RelaxHands:
            title = QStringLiteral("① 双手放松 · 解锁画面");
            detail = QStringLiteral(
                "双手自然张开、掌心朝下放松，保持约 0.3 秒即可点亮粒子场。");
            break;
        case OnboardingCoach::Step::Gather:
            title = QStringLiteral("② 握拳 · 聚集能量");
            detail = QStringLiteral(
                "画面右侧的手握拳并保持约 0.2 秒，粒子会向掌心聚成能量球。");
            break;
        case OnboardingCoach::Step::Explode:
            title = QStringLiteral("③ 张掌 · 原地爆炸");
            detail = QStringLiteral("握拳之后突然张掌，能量球会向外炸开并留下冲击波。");
            break;
        case OnboardingCoach::Step::FreezePinch:
            title = QStringLiteral("④ 捏合 · 冻结与环视");
            detail = QStringLiteral(
                "左手张掌即可冻结时间；冻结中左手捏合拖动可以环视，右手捏合抓取粒子，"
                "左手握拳恢复。食指画一圈还能生成星环。");
            break;
        case OnboardingCoach::Step::Completed:
            onboardingCard_->hide();
            return;
    }

    onboardingStepLabel_->setText(
        QStringLiteral("新手引导 · 第 %1 / %2 步")
            .arg(onboarding_.stepIndex() + 1)
            .arg(OnboardingCoach::kStepCount));
    onboardingTitleLabel_->setText(title);
    onboardingDetailLabel_->setText(detail);
    onboardingProgress_->setValue(
        static_cast<int>(std::lround(onboarding_.progress() * 100.0F)));
    onboardingCard_->show();
    onboardingCard_->raise();
    positionOnboardingCard();
}

void MainWindow::positionOnboardingCard() {
    if (onboardingCard_ == nullptr || canvas_ == nullptr) {
        return;
    }
    const int width = std::clamp(canvas_->width() - 56, 300, 430);
    onboardingCard_->setFixedWidth(width);
    onboardingCard_->adjustSize();
    const int x = std::max(0, (canvas_->width() - onboardingCard_->width()) / 2);
    const int y = std::max(12, canvas_->height() - onboardingCard_->height() - 34);
    onboardingCard_->move(x, y);
}

bool MainWindow::eventFilter(QObject* watched, QEvent* event) {
    if (watched == canvas_ && event->type() == QEvent::Resize) {
        positionOnboardingCard();
    }
    return QMainWindow::eventFilter(watched, event);
}

void MainWindow::applyPresentationState() {
    const bool showPanel = !immersiveActive_ || chromeVisible_;
    if (panelScroll_ != nullptr) {
        panelScroll_->setVisible(showPanel);
    }
    statusBar()->setVisible(showPanel || diagnosticsVisible_);
    if (canvas_ != nullptr) {
        canvas_->setImmersive(immersiveActive_ && !diagnosticsVisible_);
    }
}

void MainWindow::showOperationGuide() {
    if (operationGuideDialog_ != nullptr) {
        operationGuideDialog_->show();
        operationGuideDialog_->raise();
        operationGuideDialog_->activateWindow();
        return;
    }

    auto* dialog = new QDialog(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose, true);
    dialog->setWindowTitle(QStringLiteral("AETHER · 操作指南"));
    dialog->setModal(false);
    dialog->setMinimumSize(640, 520);
    dialog->resize(820, 720);
    dialog->setStyleSheet(QStringLiteral(
        "QDialog { background: #09111f; color: #dce8f8; }"
        "QTextBrowser { background: #0b1424; color: #dce8f8; border: 1px solid #243b59; "
        "border-radius: 12px; padding: 4px; selection-background-color: #24596a; }"
        "QPushButton { color: #052126; background: #5bdfe3; border: none; border-radius: 9px; "
        "padding: 8px 24px; font: 600 12px 'Microsoft YaHei UI'; }"
        "QPushButton:hover { background: #78f0f2; }"));

    auto* layout = new QVBoxLayout(dialog);
    layout->setContentsMargins(14, 14, 14, 14);
    layout->setSpacing(10);
    auto* browser = new QTextBrowser(dialog);
    browser->setObjectName(QStringLiteral("operationGuideBrowser"));
    browser->setOpenExternalLinks(false);
    browser->setHtml(operationGuideHtml());
    layout->addWidget(browser, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, dialog);
    if (QPushButton* closeButton = buttons->button(QDialogButtonBox::Close)) {
        closeButton->setText(QStringLiteral("关闭指南"));
    }
    connect(buttons, &QDialogButtonBox::rejected, dialog, &QDialog::reject);
    layout->addWidget(buttons);

    operationGuideDialog_ = dialog;
    connect(dialog, &QObject::destroyed, this, [this]() {
        operationGuideDialog_ = nullptr;
    });
    dialog->show();
    dialog->raise();
    dialog->activateWindow();
}

void MainWindow::onFrameReady(const QImage& image, const QString& statusText,
                              quint64 frameId, double capturedAtSec, double emittedAtSec) {
    const QStringList parts = statusText.split(QLatin1Char('\n'));
    if (image.isNull()) {
        if (worker_ != nullptr) {
            worker_->acknowledgeDisplayFrame();
        }
        return;
    }
    if (worker_ != nullptr) {
        const double nowSec =
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        const int queueMs = static_cast<int>(
            std::lround(std::max(0.0, nowSec - emittedAtSec) * 1000.0));
        worker_->recordDisplayQueued(queueMs);
        canvas_->setFrame(
            image, frameId, capturedAtSec,
            [this, capturedAtSec](double, double paintedAtSec) {
                if (worker_ == nullptr) {
                    return;
                }
                const int latencyMs = static_cast<int>(
                    std::lround(std::max(0.0, paintedAtSec - capturedAtSec) * 1000.0));
                worker_->recordDisplayPainted(latencyMs);
                worker_->acknowledgeDisplayFrame();
            });
    } else {
        canvas_->setFrame(image, frameId, capturedAtSec, {});
    }
    canvas_->setOverlayText(parts.value(0), parts.value(1));
    statusLabel_->setText(parts.value(2, statusText));
}

void MainWindow::onError(const QString& message) {
    fatalError_ = message;
    statusLabel_->setText(message);
    statusLabel_->setStyleSheet(QStringLiteral(
        "QLabel { color: #ffd7d7; background: #481b1b; padding: 3px 12px; font-size: 12px; }"));
}

void MainWindow::onWorkerFinished(const QString& summary) {
    if (!fatalError_.isEmpty()) {
        statusLabel_->setText(summary + QStringLiteral("  |  ") + fatalError_);
    } else {
        statusLabel_->setText(summary);
    }
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (settingsSaveTimer_ != nullptr && settingsSaveTimer_->isActive()) {
        settingsSaveTimer_->stop();
        saveVisualTuning(panel_->visualTuning());
    }
    if (worker_ != nullptr && worker_->isRunning() && !worker_->isFinished()) {
        if (!closePending_) {
            closePending_ = true;
            worker_->requestStop();
            statusLabel_->setText(
                QStringLiteral("正在安全退出：已停止接收新任务，等待“%1”结束后释放资源…")
                    .arg(worker_->activeStage()));
            closePollTimer_->start();
        }
        // Never destroy or forcibly terminate a QThread that may still be inside
        // inference, encoding, or a blocking camera read. The worker owns its
        // resources until run() returns; the window stays alive in the meantime.
        event->ignore();
        return;
    }
    if (closePollTimer_ != nullptr) {
        closePollTimer_->stop();
    }
    QMainWindow::closeEvent(event);
}

void MainWindow::keyPressEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_F11 && !event->isAutoRepeat()) {
        if (isFullScreen()) {
            showNormal();
            saveFullscreenPreference(false);
        } else {
            showFullScreen();
            saveFullscreenPreference(true);
        }
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Escape && isFullScreen()) {
        showNormal();
        saveFullscreenPreference(false);
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_H && !event->isAutoRepeat() && panelScroll_ != nullptr) {
        chromeVisible_ = !chromeVisible_;
        applyPresentationState();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_D && worker_ != nullptr && !event->isAutoRepeat()) {
        diagnosticsVisible_ = !diagnosticsVisible_;
        worker_->setDiagnosticsVisible(diagnosticsVisible_);
        applyPresentationState();
        statusLabel_->setText(diagnosticsVisible_
                                  ? QStringLiteral("诊断层已开启：显示骨架、跟踪框与实时性能")
                                  : QStringLiteral("诊断层已关闭：恢复 Clean 沉浸画面"));
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_S && worker_ != nullptr && !event->isAutoRepeat()) {
        worker_->toggleRoleSwap();
        statusLabel_->setText(QStringLiteral("已提交职责切换请求，等待手势引擎确认…"));
        event->accept();
        return;
    }
    if (worker_ != nullptr) {
        constexpr float kYawStep = 0.02617994F;
        constexpr float kPitchStep = 0.01745329F;
        if (event->key() == Qt::Key_Left) {
            worker_->nudgeCamera(-kYawStep, 0.0F);
        } else if (event->key() == Qt::Key_Right) {
            worker_->nudgeCamera(kYawStep, 0.0F);
        } else if (event->key() == Qt::Key_Up) {
            worker_->nudgeCamera(0.0F, kPitchStep);
        } else if (event->key() == Qt::Key_Down) {
            worker_->nudgeCamera(0.0F, -kPitchStep);
        }
        if (event->key() == Qt::Key_Left || event->key() == Qt::Key_Right ||
            event->key() == Qt::Key_Up || event->key() == Qt::Key_Down) {
            statusLabel_->setText(QStringLiteral(
                "冻结时可用方向键：← → 水平环绕（±12°），↑ ↓ 俯仰（±6°）；也可以左手捏合拖动"));
            event->accept();
            return;
        }
    }
    QMainWindow::keyPressEvent(event);
}

}  // namespace aether::app
