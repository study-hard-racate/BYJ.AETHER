#include "vision/LatestFrameGrabber.h"

#include <algorithm>
#include <chrono>

namespace aether {

LatestFrameGrabber::LatestFrameGrabber(cv::VideoCapture& capture)
    : capture_(capture) {}

LatestFrameGrabber::~LatestFrameGrabber() {
    stop();
}

void LatestFrameGrabber::start() {
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true)) {
        return;
    }
    stopRequested_.store(false, std::memory_order_relaxed);
    thread_ = std::thread(&LatestFrameGrabber::run, this);
}

void LatestFrameGrabber::stop() {
    if (!started_.exchange(false)) {
        return;
    }
    stopRequested_.store(true, std::memory_order_relaxed);
    condition_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void LatestFrameGrabber::run() {
    using Clock = std::chrono::steady_clock;
    double previousTime = 0.0;
    double smoothedFps = 0.0;

    while (!stopRequested_.load(std::memory_order_relaxed)) {
        cv::Mat frame;
        if (!capture_.read(frame) || frame.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        const double now = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
        if (previousTime > 0.0) {
            const double instantFps = 1.0 / std::max(0.001, now - previousTime);
            smoothedFps = smoothedFps <= 0.0 ? instantFps
                                             : smoothedFps * 0.90 + instantFps * 0.10;
            measuredFps_.store(smoothedFps, std::memory_order_relaxed);
        }
        previousTime = now;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            latestFrame_ = frame;
            latestCapturedAtSec_ = now;
            ++sequence_;
            grabbedFrames_.fetch_add(1, std::memory_order_relaxed);
        }
        condition_.notify_all();
    }
}

bool LatestFrameGrabber::waitCopy(cv::Mat& destination, int timeoutMs) {
    std::uint64_t sequence = 0;
    double capturedAtSec = 0.0;
    return waitCopy(destination, sequence, capturedAtSec, timeoutMs);
}

bool LatestFrameGrabber::waitCopy(cv::Mat& destination, std::uint64_t& sequence,
                                  double& capturedAtSec, int timeoutMs) {
    cv::Mat frameToCopy;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const bool ready = condition_.wait_for(
            lock, std::chrono::milliseconds(timeoutMs),
            [&]() { return sequence_ > deliveredSequence_ || stopRequested_.load(); });
        if (!ready || sequence_ <= deliveredSequence_) {
            return false;
        }
        // Take a shallow reference while holding the lock, then release the
        // grabber immediately. The deep copy into the reusable destination
        // happens outside the critical section.
        frameToCopy = latestFrame_;
        sequence = sequence_;
        capturedAtSec = latestCapturedAtSec_;
        deliveredSequence_ = sequence_;
    }
    frameToCopy.copyTo(destination);
    return true;
}

double LatestFrameGrabber::measuredFps() const {
    return measuredFps_.load(std::memory_order_relaxed);
}

std::uint64_t LatestFrameGrabber::grabbedFrames() const {
    return grabbedFrames_.load(std::memory_order_relaxed);
}

}  // namespace aether
