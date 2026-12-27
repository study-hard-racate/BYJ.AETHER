#include "app/AsyncImageWriter.h"
#include "app/PerformanceTelemetry.h"
#include "app/ScreenshotSession.h"

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using aether::app::AsyncImageWriter;
using aether::app::PerformanceTelemetry;
using aether::app::ScreenshotSession;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Predicate>
bool waitUntil(Predicate predicate, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return predicate();
}

void testWriterDefaultsOffAndCancelDrainsActiveWrite() {
    std::mutex mutex;
    std::condition_variable condition;
    bool started = false;
    bool release = false;
    int calls = 0;
    AsyncImageWriter writer(
        "unused.jpg",
        [&](const std::string&, const cv::Mat&) {
            std::unique_lock<std::mutex> lock(mutex);
            ++calls;
            started = true;
            condition.notify_all();
            condition.wait(lock, [&]() { return release; });
            return true;
        });
    const cv::Mat image(4, 4, CV_8UC3, cv::Scalar(1, 2, 3));
    require(!writer.accepting(), "writer did not start disabled");
    require(!writer.submit(image), "disabled writer accepted a screenshot");

    require(writer.enable(), "writer could not be enabled");
    require(writer.submit(image), "enabled writer rejected first screenshot");
    {
        std::unique_lock<std::mutex> lock(mutex);
        require(condition.wait_for(lock, std::chrono::seconds(1),
                                   [&]() { return started; }),
                "mock encoder did not start");
    }
    require(writer.submit(image.clone()), "writer rejected queued screenshot");
    require(writer.submit(image.clone()), "writer rejected replacement screenshot");

    std::atomic_bool drainReturned{false};
    std::thread draining([&]() {
        writer.disableAndDrain();
        drainReturned.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    require(!drainReturned.load(),
            "disable returned before the already-started encode finished");
    {
        std::lock_guard<std::mutex> lock(mutex);
        release = true;
    }
    condition.notify_all();
    draining.join();
    require(drainReturned.load(), "writer did not report drained state");
    require(calls == 1, "pending screenshots were written after disable");
    require(writer.completedWrites() == 1 && writer.cancelledPending() >= 2,
            "writer counters do not reflect active completion and pending cancellation");
    require(!writer.submit(image.clone()), "drained writer accepted another screenshot");

    require(writer.enable(), "writer could not be re-enabled for a new run toggle");
    require(writer.submit(image.clone()), "re-enabled writer rejected screenshot");
    require(waitUntil([&]() { return writer.completedWrites() == 2; },
                      std::chrono::seconds(1)),
            "re-enabled writer did not complete");
    writer.disableAndDrain();
    require(calls == 2 && writer.accepting() == false,
            "enable then disable sequence left an unexpected write task");
    writer.stop();
}

void testWriterStopWaitsForSlowEncode() {
    std::mutex mutex;
    std::condition_variable condition;
    bool started = false;
    AsyncImageWriter writer(
        "slow.jpg",
        [&](const std::string&, const cv::Mat&) {
            std::unique_lock<std::mutex> lock(mutex);
            started = true;
            condition.notify_all();
            condition.wait_for(lock, std::chrono::milliseconds(3150),
                               []() { return false; });
            return true;
        });
    writer.enable();
    writer.submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(7)));
    {
        std::unique_lock<std::mutex> lock(mutex);
        require(condition.wait_for(lock, std::chrono::seconds(1),
                                   [&]() { return started; }),
                "slow encoder did not start");
    }
    const auto startedAt = std::chrono::steady_clock::now();
    writer.stop();
    const auto elapsed = std::chrono::steady_clock::now() - startedAt;
    require(elapsed >= std::chrono::milliseconds(3000),
            "stop returned inside the old three-second timeout while the writer was still active");
    require(writer.completedWrites() == 1,
            "stop did not let the active image finish before returning");
}

void testTelemetryQuantilesAndActualPaintedRate() {
    PerformanceTelemetry telemetry;
    for (int value = 1; value <= 100; ++value) {
        telemetry.recordWorkerFrame(value, value / 2, value / 4, value / 8,
                                    value, value % 3 == 0,
                                    value / 2, value % 2 == 0,
                                    value % 10 == 0);
        telemetry.recordQueue(value * 2);
        if (value % 2 == 0) {
            telemetry.recordPaint(value * 3);
        }
    }
    telemetry.recordGestureConfirmation(183);
    const auto window = telemetry.takeWindow(1.0);
    require(window.work.count == 100 && window.work.p50 == 50.0 &&
                window.work.p95 == 95.0,
            "work P50/P95 were not computed from the full sample window");
    require(window.vision.p50 == 25.0 && window.render.p95 == 23.0,
            "vision/render quantiles are incorrect");
    require(window.palmModel.count == 33 && window.handModel.count == 50 &&
                window.palmModel.p95 == 96.0 && window.handModel.p95 == 48.0,
            "model-only execution samples were not separated from reused frames");
    require(window.queue.p95 == 190.0 && window.appLatency.p50 == 150.0 &&
                window.appLatency.p95 == 288.0,
            "queue/app-latency quantiles are incorrect");
    require(window.gestureConfirmation.count == 1 &&
                window.gestureConfirmation.p95 == 183.0,
            "gesture confirmation sample was not retained");
    require(window.workerFrames == 100 && window.paintedFrames == 50 &&
                window.skippedDisplays == 10 && window.paintedFps == 50.0,
            "actual painted FPS or skipped-frame count is incorrect");

    const auto whole = telemetry.summary();
    require(whole.run.work.p95 == 95.0 && whole.run.queue.p95 == 190.0,
            "whole-run P95 was not retained after taking a per-second window");
    telemetry.reset();
    const auto empty = telemetry.summary();
    require(empty.workerFrames == 0 && empty.run.work.count == 0,
            "telemetry reset did not clear run samples");
}

void testScreenshotSessionCannotReuseFramesBeforeEnable() {
    const cv::Mat red(3, 4, CV_8UC3, cv::Scalar(0, 0, 255));
    const cv::Mat green(3, 4, CV_8UC3, cv::Scalar(0, 255, 0));
    ScreenshotSession session;
    require(!session.enabled(), "screenshot session did not start disabled");
    require(!session.consider(red, 2, 1.0), "disabled session accepted a candidate");

    session.begin(10.0);
    require(!session.consider(red, 2, 9.999),
            "session accepted a frame captured before it was enabled");
    require(!session.hasBest(), "pre-enable frame became the best candidate");
    require(session.consider(green, 0, 10.001) && session.hasBest(),
            "session rejected its first eligible frame");
    require(session.bestImage().at<cv::Vec3b>(0, 0)[1] == 255,
            "best candidate did not come from the enabled interval");

    session.end();
    require(!session.enabled() && !session.hasBest(),
            "closing the interval did not clear the old best candidate");
    session.begin(20.0);
    require(!session.hasBest(), "a new enabled interval reused an old candidate");
    require(session.consider(red, 2, 20.001), "second interval rejected its first frame");
    // A merged off->on revision begins another generation at 30.0. The first
    // frame of the old generation must not participate in the new comparison.
    session.begin(30.0);
    require(!session.hasBest() && session.generation() == 3,
            "merged close/reopen did not start a fresh generation");
    require(!session.consider(red, 2, 29.999), "new generation accepted old red frame");
    require(session.consider(green, 0, 30.001) && session.bestHandCount() == 0,
            "new generation did not consider its first eligible frame");
    require(session.bestImage().at<cv::Vec3b>(0, 0)[1] == 255,
            "new generation's best image was contaminated by the prior interval");
}

}  // namespace

int main() {
    try {
        testWriterDefaultsOffAndCancelDrainsActiveWrite();
        testWriterStopWaitsForSlowEncode();
        testTelemetryQuantilesAndActualPaintedRate();
        testScreenshotSessionCannotReuseFramesBeforeEnable();
        std::cout << "App runtime tests passed: screenshot interval isolation, default-off/cancel/drain, "
                     "slow writer shutdown, P50/P95 telemetry and actual painted FPS.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "App runtime test failed: " << exception.what() << '\n';
        return 1;
    }
}
