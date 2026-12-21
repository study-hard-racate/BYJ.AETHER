#include "app/AsyncImageWriter.h"

#include <opencv2/imgcodecs.hpp>

namespace aether::app {

AsyncImageWriter::AsyncImageWriter(std::string path, Encoder encoder)
    : path_(std::move(path)),
      encoder_(encoder ? std::move(encoder)
                       : Encoder([](const std::string& file, const cv::Mat& image) {
                             return cv::imwrite(file, image);
                         })) {
    worker_ = std::thread([this]() { run(); });
}

AsyncImageWriter::~AsyncImageWriter() {
    stop();
}

bool AsyncImageWriter::enable() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
        return false;
    }
    accepting_ = true;
    condition_.notify_all();
    return true;
}

void AsyncImageWriter::disableAndDrain() {
    std::unique_lock<std::mutex> lock(mutex_);
    accepting_ = false;
    if (hasPending_) {
        hasPending_ = false;
        pending_.release();
        cancelledPending_.fetch_add(1);
    }
    condition_.notify_all();
    condition_.wait(lock, [this]() { return !activeWrite_; });
}

bool AsyncImageWriter::submit(cv::Mat image) {
    if (image.empty()) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!accepting_ || stopping_) {
            return false;
        }
        if (hasPending_) {
            cancelledPending_.fetch_add(1);
        }
        pending_ = std::move(image);
        hasPending_ = true;
    }
    condition_.notify_one();
    return true;
}

void AsyncImageWriter::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        accepting_ = false;
        if (hasPending_) {
            hasPending_ = false;
            pending_.release();
            cancelledPending_.fetch_add(1);
        }
    }
    condition_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool AsyncImageWriter::accepting() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return accepting_ && !stopping_;
}

std::uint64_t AsyncImageWriter::completedWrites() const {
    return completedWrites_.load();
}

std::uint64_t AsyncImageWriter::failedWrites() const {
    return failedWrites_.load();
}

std::uint64_t AsyncImageWriter::cancelledPending() const {
    return cancelledPending_.load();
}

void AsyncImageWriter::run() {
    for (;;) {
        cv::Mat image;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this]() {
                return hasPending_ || stopping_;
            });
            if (stopping_) {
                if (hasPending_) {
                    hasPending_ = false;
                    pending_.release();
                    cancelledPending_.fetch_add(1);
                }
                return;
            }
            if (!accepting_) {
                if (hasPending_) {
                    hasPending_ = false;
                    pending_.release();
                    cancelledPending_.fetch_add(1);
                }
                continue;
            }
            if (!hasPending_) {
                continue;
            }
            image = std::move(pending_);
            hasPending_ = false;
            activeWrite_ = true;
        }

        bool succeeded = false;
        try {
            succeeded = encoder_(path_, image);
        } catch (...) {
            succeeded = false;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            activeWrite_ = false;
            if (succeeded) {
                completedWrites_.fetch_add(1);
            } else {
                failedWrites_.fetch_add(1);
            }
        }
        condition_.notify_all();
    }
}

}  // namespace aether::app
