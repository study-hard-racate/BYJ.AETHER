#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace aether::app {

struct MetricSummary {
    std::size_t count = 0;
    double p50 = 0.0;
    double p95 = 0.0;
};

struct PerformanceWindow {
    MetricSummary work;
    MetricSummary vision;
    MetricSummary render;
    MetricSummary segmentation;
    MetricSummary palmModel;
    MetricSummary handModel;
    MetricSummary gestureConfirmation;
    MetricSummary queue;
    MetricSummary appLatency;
    int workerFrames = 0;
    int paintedFrames = 0;
    int skippedDisplays = 0;
    double paintedFps = 0.0;
};

struct PerformanceSummary {
    PerformanceWindow run;
    std::uint64_t workerFrames = 0;
    std::uint64_t paintedFrames = 0;
    std::uint64_t skippedDisplays = 0;
};

// Thread-safe, bounded sample storage shared by the worker and the Qt thread.
// Per-frame paths only append values; sorting happens once per report window.
class PerformanceTelemetry {
public:
    static constexpr std::size_t kWindowCapacity = 4096;
    static constexpr std::size_t kRunCapacity = 262144;

    PerformanceTelemetry();

    void recordWorkerFrame(int workMs, int visionMs, int renderMs, int segmentationMs,
                           int palmMs, bool palmRan, int handMs, bool handRan,
                           bool skippedDisplay);
    void recordGestureConfirmation(int confirmationMs);
    void recordQueue(int queueMs);
    void recordPaint(int appLatencyMs);

    PerformanceWindow takeWindow(double elapsedSeconds);
    PerformanceSummary summary() const;
    void reset();

    static MetricSummary summarize(std::vector<int> samples);

private:
    struct WindowSamples {
        std::vector<int> work;
        std::vector<int> vision;
        std::vector<int> render;
        std::vector<int> segmentation;
        std::vector<int> palmModel;
        std::vector<int> handModel;
        std::vector<int> confirmation;
        std::vector<int> queue;
        std::vector<int> appLatency;
        int workerFrames = 0;
        int paintedFrames = 0;
        int skippedDisplays = 0;
    };

    static void appendBounded(std::vector<int>& samples, int value, std::size_t capacity);
    static PerformanceWindow summarizeWindow(WindowSamples samples, double elapsedSeconds);

    mutable std::mutex mutex_;
    WindowSamples window_;
    WindowSamples run_;
    std::uint64_t totalWorkerFrames_ = 0;
    std::uint64_t totalPaintedFrames_ = 0;
    std::uint64_t totalSkippedDisplays_ = 0;
};

}  // namespace aether::app
