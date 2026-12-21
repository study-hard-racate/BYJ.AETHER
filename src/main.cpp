#include "app/MainWindow.h"
#include "app/VisionWorker.h"

#include <QApplication>
#include <QCommandLineOption>
#include <QCommandLineParser>
#include <QDir>
#include <QTimer>
#include <QCoreApplication>

#include <memory>

int main(int argc, char** argv) {
    QApplication application(argc, argv);
    QApplication::setApplicationName(QStringLiteral("AETHER"));
    QApplication::setApplicationVersion(QStringLiteral("0.2.2"));

    QCommandLineParser parser;
    parser.setApplicationDescription(
        QStringLiteral("AETHER 实时手势粒子场"));
    parser.addHelpOption();
    parser.addVersionOption();

    const QCommandLineOption cameraOption(
        QStringList{QStringLiteral("c"), QStringLiteral("camera")},
        QStringLiteral("摄像头索引（默认 0）"), QStringLiteral("index"), QStringLiteral("0"));
    const QCommandLineOption widthOption(
        QStringLiteral("width"), QStringLiteral("请求宽度（默认 1280）"), QStringLiteral("pixels"),
        QStringLiteral("1280"));
    const QCommandLineOption heightOption(
        QStringLiteral("height"), QStringLiteral("请求高度（默认 720）"), QStringLiteral("pixels"),
        QStringLiteral("720"));
    const QCommandLineOption fpsOption(
        QStringLiteral("fps"), QStringLiteral("请求帧率（默认 30）"), QStringLiteral("fps"),
        QStringLiteral("30"));
    const QCommandLineOption durationOption(
        QStringLiteral("duration"), QStringLiteral("运行多少秒后自动退出，0 表示持续运行"),
        QStringLiteral("seconds"), QStringLiteral("0"));
    const QCommandLineOption backendOption(
        QStringLiteral("backend"), QStringLiteral("auto、msmf、dshow 或 any"),
        QStringLiteral("name"), QStringLiteral("auto"));
    const QCommandLineOption modelsOption(
        QStringLiteral("models"), QStringLiteral("ONNX 模型目录"), QStringLiteral("dir"));
    const QCommandLineOption outputOption(
        QStringLiteral("output-dir"), QStringLiteral("调试输出目录"), QStringLiteral("dir"),
        QStringLiteral("outputs/probe"));
    const QCommandLineOption palmThresholdOption(
        QStringLiteral("palm-threshold"), QStringLiteral("手掌检测阈值"),
        QStringLiteral("value"), QStringLiteral("0.5"));
    const QCommandLineOption handThresholdOption(
        QStringLiteral("hand-threshold"), QStringLiteral("手部置信度阈值"),
        QStringLiteral("value"), QStringLiteral("0.8"));
    const QCommandLineOption swapRolesOption(
        QStringLiteral("swap-roles"),
        QStringLiteral("交换左右手职责：画面左侧负责聚集，画面右侧负责冻结/恢复"));

    parser.addOption(cameraOption);
    parser.addOption(widthOption);
    parser.addOption(heightOption);
    parser.addOption(fpsOption);
    parser.addOption(durationOption);
    parser.addOption(backendOption);
    parser.addOption(modelsOption);
    parser.addOption(outputOption);
    parser.addOption(palmThresholdOption);
    parser.addOption(handThresholdOption);
    parser.addOption(swapRolesOption);
    parser.process(application);

    aether::app::VisionWorker::Config config;
    config.cameraIndex = parser.value(cameraOption).toInt();
    config.width = parser.value(widthOption).toInt();
    config.height = parser.value(heightOption).toInt();
    config.fps = parser.value(fpsOption).toDouble();
    config.durationSeconds = parser.value(durationOption).toDouble();
    config.backend = parser.value(backendOption).toStdString();
    config.modelsDir = parser.value(modelsOption).toStdString();
    config.outputDir = parser.value(outputOption).toStdString();
    config.palmThreshold = parser.value(palmThresholdOption).toFloat();
    config.handThreshold = parser.value(handThresholdOption).toFloat();
    config.swapRoles = parser.isSet(swapRolesOption);

    auto worker = std::make_unique<aether::app::VisionWorker>(config);
    aether::app::MainWindow window(worker.get(), config.durationSeconds);
    window.show();
    QTimer::singleShot(0, worker.get(), [rawWorker = worker.get()]() { rawWorker->start(); });
    if (config.durationSeconds > 0.0) {
        // Camera startup and teardown can take several seconds on DirectShow.
        // Leave margin so the worker can finish its final artifact/log cleanly.
        const int watchdogMs = static_cast<int>((config.durationSeconds + 15.0) * 1000.0);
        // A timed run still follows the safe close path. If a driver or model
        // call is permanently blocked, keep the thread and its dependencies
        // alive and report the stage instead of destroying a running QThread.
        QTimer::singleShot(watchdogMs, &window, [&window]() { window.close(); });
    }

    const int result = application.exec();
    if (worker->isRunning()) {
        // The window only accepts close after run() has returned. Keep this as
        // a last-resort guard against destroying a still-running QThread if a
        // platform session is terminated by an external event.
        worker.release();
    }
    return result;
}
