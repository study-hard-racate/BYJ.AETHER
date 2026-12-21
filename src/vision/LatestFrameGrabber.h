#pragma once

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace aether {

// Continuously drains a camera on its own thread and keeps only the newest
// frame. Consumers never block camera reads with model inference.
class LatestFrameGrabber {
public:
    explicit LatestFrameGrabber(cv::VideoCapture& capture);
    ~LatestFrameGrabber();

    LatestFrameGrabber(const LatestFrameGrabber&) = delete;
    LatestFrameGrabber& operator=(const LatestFrameGrabber&) = delete;

    void start();
    void stop();

    bool waitCopy(cv::Mat& destination, int timeoutMs = 500);
    bool waitCopy(cv::Mat& destination, std::uint64_t& sequence, double& capturedAtSec,
                  int timeoutMs = 500);
    double measuredFps() const;
    std::uint64_t grabbedFrames() const;

private:
    void run();

    cv::VideoCapture& capture_;
    std::thread thread_;
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    cv::Mat latestFrame_;
    double latestCapturedAtSec_ = 0.0;
    std::uint64_t sequence_ = 0;
    std::uint64_t deliveredSequence_ = 0;
    std::atomic_bool stopRequested_{false};
    std::atomic_bool started_{false};
    std::atomic<double> measuredFps_{0.0};
    std::atomic<std::uint64_t> grabbedFrames_{0};
};

}  // namespace aether
