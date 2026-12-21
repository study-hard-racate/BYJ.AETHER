#include "app/PerformanceTelemetry.h"

#include <algorithm>
#include <cmath>

namespace aether::app {
namespace {

int clampedMilliseconds(int value) {
    return std::max(0, value);
}

}  // namespace

PerformanceTelemetry::PerformanceTelemetry() {
    window_.work.reserve(kWindowCapacity);
    window_.vision.reserve(kWindowCapacity);
    window_.render.reserve(kWindowCapacity);
    window_.segmentation.reserve(kWindowCapacity);
    window_.palmModel.reserve(kWindowCapacity);
    window_.handModel.reserve(kWindowCapacity);
    window_.confirmation.reserve(kWindowCapacity);
    window_.queue.reserve(kWindowCapacity);
    window_.appLatency.reserve(kWindowCapacity);
    run_.work.reserve(kRunCapacity);
    run_.vision.reserve(kRunCapacity);
    run_.render.reserve(kRunCapacity);
    run_.segmentation.reserve(kRunCapacity);
    run_.palmModel.reserve(kRunCapacity);
    run_.handModel.reserve(kRunCapacity);
    run_.confirmation.reserve(kRunCapacity);
    run_.queue.reserve(kRunCapacity);
    run_.appLatency.reserve(kRunCapacity);
}

void PerformanceTelemetry::appendBounded(std::vector<int>& samples, int value,
                                         std::size_t capacity) {
    if (samples.size() < capacity) {
        samples.push_back(value);
        return;
    }
    // Reports cover minutes while ordinary desktop runs stay far below this
    // cap. If a very long run reaches it, keep the newest observations.
    std::move(samples.begin() + 1, samples.end(), samples.begin());
    samples.back() = value;
}

void PerformanceTelemetry::recordWorkerFrame(int workMs, int visionMs, int renderMs,
                                             int segmentationMs, int palmMs, bool palmRan,
                                             int handMs, bool handRan, bool skippedDisplay) {
    const int work = clampedMilliseconds(workMs);
    const int vision = clampedMilliseconds(visionMs);
    const int render = clampedMilliseconds(renderMs);
    const int segmentation = clampedMilliseconds(segmentationMs);
    std::lock_guard<std::mutex> lock(mutex_);
    for (WindowSamples* samples : {&window_, &run_}) {
        const std::size_t capacity = samples == &window_ ? kWindowCapacity : kRunCapacity;
        appendBounded(samples->work, work, capacity);
        appendBounded(samples->vision, vision, capacity);
        appendBounded(samples->render, render, capacity);
        appendBounded(samples->segmentation, segmentation, capacity);
        if (palmRan) {
            appendBounded(samples->palmModel, clampedMilliseconds(palmMs), capacity);
        }
        if (handRan) {
            appendBounded(samples->handModel, clampedMilliseconds(handMs), capacity);
        }
        ++samples->workerFrames;
        if (skippedDisplay) {
            ++samples->skippedDisplays;
        }
    }
    ++totalWorkerFrames_;
    if (skippedDisplay) {
        ++totalSkippedDisplays_;
    }
}

void PerformanceTelemetry::recordGestureConfirmation(int confirmationMs) {
    const int value = clampedMilliseconds(confirmationMs);
    std::lock_guard<std::mutex> lock(mutex_);
    appendBounded(window_.confirmation, value, kWindowCapacity);
    appendBounded(run_.confirmation, value, kRunCapacity);
}

void PerformanceTelemetry::recordQueue(int queueMs) {
    const int value = clampedMilliseconds(queueMs);
    std::lock_guard<std::mutex> lock(mutex_);
    appendBounded(window_.queue, value, kWindowCapacity);
    appendBounded(run_.queue, value, kRunCapacity);
}

void PerformanceTelemetry::recordPaint(int appLatencyMs) {
    const int value = clampedMilliseconds(appLatencyMs);
    std::lock_guard<std::mutex> lock(mutex_);
    for (WindowSamples* samples : {&window_, &run_}) {
        const std::size_t capacity = samples == &window_ ? kWindowCapacity : kRunCapacity;
        appendBounded(samples->appLatency, value, capacity);
        ++samples->paintedFrames;
    }
    ++totalPaintedFrames_;
}

MetricSummary PerformanceTelemetry::summarize(std::vector<int> samples) {
    MetricSummary result;
    result.count = samples.size();
    if (samples.empty()) {
        return result;
    }
    std::sort(samples.begin(), samples.end());
    const auto pick = [&](double quantile) {
        const double rank = std::ceil(quantile * static_cast<double>(samples.size()));
        const std::size_t index = static_cast<std::size_t>(std::clamp(
            rank - 1.0, 0.0, static_cast<double>(samples.size() - 1)));
        return static_cast<double>(samples[index]);
    };
    result.p50 = pick(0.50);
    result.p95 = pick(0.95);
    return result;
}

PerformanceWindow PerformanceTelemetry::summarizeWindow(WindowSamples samples,
                                                        double elapsedSeconds) {
    PerformanceWindow result;
    result.work = summarize(std::move(samples.work));
    result.vision = summarize(std::move(samples.vision));
    result.render = summarize(std::move(samples.render));
    result.segmentation = summarize(std::move(samples.segmentation));
    result.palmModel = summarize(std::move(samples.palmModel));
    result.handModel = summarize(std::move(samples.handModel));
    result.gestureConfirmation = summarize(std::move(samples.confirmation));
    result.queue = summarize(std::move(samples.queue));
    result.appLatency = summarize(std::move(samples.appLatency));
    result.workerFrames = samples.workerFrames;
    result.paintedFrames = samples.paintedFrames;
    result.skippedDisplays = samples.skippedDisplays;
    result.paintedFps = elapsedSeconds > 1.0e-6
                            ? static_cast<double>(samples.paintedFrames) / elapsedSeconds
                            : 0.0;
    return result;
}

PerformanceWindow PerformanceTelemetry::takeWindow(double elapsedSeconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    WindowSamples current = std::move(window_);
    window_ = {};
    window_.work.reserve(kWindowCapacity);
    window_.vision.reserve(kWindowCapacity);
    window_.render.reserve(kWindowCapacity);
    window_.segmentation.reserve(kWindowCapacity);
    window_.palmModel.reserve(kWindowCapacity);
    window_.handModel.reserve(kWindowCapacity);
    window_.confirmation.reserve(kWindowCapacity);
    window_.queue.reserve(kWindowCapacity);
    window_.appLatency.reserve(kWindowCapacity);
    return summarizeWindow(std::move(current), elapsedSeconds);
}

PerformanceSummary PerformanceTelemetry::summary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    PerformanceSummary result;
    result.run = summarizeWindow(run_, 1.0);
    result.run.paintedFps = 0.0;
    result.workerFrames = totalWorkerFrames_;
    result.paintedFrames = totalPaintedFrames_;
    result.skippedDisplays = totalSkippedDisplays_;
    return result;
}

void PerformanceTelemetry::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    window_ = {};
    run_ = {};
    totalWorkerFrames_ = 0;
    totalPaintedFrames_ = 0;
    totalSkippedDisplays_ = 0;
}

}  // namespace aether::app
