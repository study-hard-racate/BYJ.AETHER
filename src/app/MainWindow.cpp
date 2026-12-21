#include "app/MainWindow.h"

#include "app/ControlPanel.h"
#include "app/OperationGuide.h"

#include <QApplication>
#include <QCloseEvent>
#include <QCoreApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFontMetrics>
#include <QFrame>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QPainter>
#include <QPainterPath>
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

particles::VisualTuning loadVisualTuning() {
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
    tuning.occlusionEnabled =
        settings.value(QStringLiteral("occlusionEnabled"), tuning.occlusionEnabled).toBool();
    return tuning;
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

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setRenderHint(QPainter::TextAntialiasing, true);
        painter.fillRect(rect(), QColor(4, 8, 15));

        const QRect available = rect().adjusted(14, 14, -14, -14);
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
        clip.addRoundedRect(QRectF(target), 22.0, 22.0);
        painter.save();
        painter.setClipPath(clip);
        painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
        painter.drawImage(target, image_);
        painter.restore();

        painter.setPen(QPen(QColor(84, 188, 203, 80), 1.0));
        painter.drawRoundedRect(QRectF(target).adjusted(0.5, 0.5, -0.5, -0.5), 22.0, 22.0);

        if (!headline_.isEmpty()) {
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

    const particles::VisualTuning tuning = loadVisualTuning();
    panel_->setVisualTuning(tuning);
    worker_->setVisualTuning(tuning);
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
    connect(worker_, &VisionWorker::calibrationStatusChanged, panel_,
            &ControlPanel::setCalibrationStatus, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::calibrationProfileChanged, panel_,
            &ControlPanel::setCalibrationProfile, Qt::QueuedConnection);
    connect(worker_, &VisionWorker::statusMessage, this, [this](const QString& message) {
        statusLabel_->setText(message);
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

void MainWindow::saveVisualTuning(const particles::VisualTuning& tuning) const {
    QSettings settings = visualSettings();
    settings.beginGroup(QStringLiteral("visual"));
    settings.setValue(QStringLiteral("densityScale"), tuning.densityScale);
    settings.setValue(QStringLiteral("orbSizeScale"), tuning.orbSizeScale);
    settings.setValue(QStringLiteral("particleSizeScale"), tuning.particleSizeScale);
    settings.setValue(QStringLiteral("flingSensitivity"), tuning.flingSensitivity);
    settings.setValue(QStringLiteral("bloomStrength"), tuning.bloomStrength);
    settings.setValue(QStringLiteral("trailStrength"), tuning.trailStrength);
    settings.setValue(QStringLiteral("occlusionEnabled"), tuning.occlusionEnabled);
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
        } else {
            showFullScreen();
        }
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Escape && isFullScreen()) {
        showNormal();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_H && !event->isAutoRepeat() && panelScroll_ != nullptr) {
        panelScroll_->setVisible(!panelScroll_->isVisible());
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_S && worker_ != nullptr && !event->isAutoRepeat()) {
        const bool swapped = worker_->toggleRoleSwap();
        statusLabel_->setText(swapped
                                  ? QStringLiteral("已交换左右手职责：画面左侧负责聚集，右侧负责时间控制")
                                  : QStringLiteral("已恢复标准职责：画面右侧负责聚集，左侧负责时间控制"));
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
