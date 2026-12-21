#pragma once

#include <opencv2/core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace aether::app {

// A latest-frame asynchronous image writer. Disabling cancels the queued image
// and waits for any already-started encode to finish before returning.
class AsyncImageWriter {
public:
    using Encoder = std::function<bool(const std::string&, const cv::Mat&)>;

    explicit AsyncImageWriter(std::string path, Encoder encoder = {});
    ~AsyncImageWriter();

    AsyncImageWriter(const AsyncImageWriter&) = delete;
    AsyncImageWriter& operator=(const AsyncImageWriter&) = delete;

    bool enable();
    void disableAndDrain();
    bool submit(cv::Mat image);
    void stop();

    bool accepting() const;
    std::uint64_t completedWrites() const;
    std::uint64_t failedWrites() const;
    std::uint64_t cancelledPending() const;

private:
    void run();

    std::string path_;
    Encoder encoder_;
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    cv::Mat pending_;
    bool hasPending_ = false;
    bool accepting_ = false;
    bool activeWrite_ = false;
    bool stopping_ = false;
    std::atomic<std::uint64_t> completedWrites_{0};
    std::atomic<std::uint64_t> failedWrites_{0};
    std::atomic<std::uint64_t> cancelledPending_{0};
    std::thread worker_;
};

}  // namespace aether::app
