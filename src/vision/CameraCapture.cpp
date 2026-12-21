#include "vision/CameraCapture.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <vector>

namespace aether {
namespace {

struct OpenCandidate {
    int api;
    int width;
    int height;
    bool useMjpg;
    bool useParams;
};

std::string fourccToString(double fourccValue) {
    const int value = static_cast<int>(fourccValue);
    std::string text(4, ' ');
    text[0] = static_cast<char>(value & 0xFF);
    text[1] = static_cast<char>((value >> 8) & 0xFF);
    text[2] = static_cast<char>((value >> 16) & 0xFF);
    text[3] = static_cast<char>((value >> 24) & 0xFF);
    return text;
}

std::string trim(std::string value) {
    value.erase(value.begin(), std::find_if(value.begin(), value.end(),
                                             [](unsigned char c) { return !std::isspace(c); }));
    value.erase(std::find_if(value.rbegin(), value.rend(),
                             [](unsigned char c) { return !std::isspace(c); }).base(),
                value.end());
    return value;
}

}  // namespace

BackendPreference parseBackendPreference(const std::string& value) {
    std::string lower = value;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "msmf") {
        return BackendPreference::MSMF;
    }
    if (lower == "dshow" || lower == "directshow") {
        return BackendPreference::DSHOW;
    }
    if (lower == "any") {
        return BackendPreference::ANY;
    }
    return BackendPreference::Auto;
}

std::string backendPreferenceName(BackendPreference preference) {
    switch (preference) {
        case BackendPreference::MSMF: return "msmf";
        case BackendPreference::DSHOW: return "dshow";
        case BackendPreference::ANY: return "any";
        case BackendPreference::Auto: default: return "auto";
    }
}

bool openCameraWithFallback(int cameraIndex, int width, int height, double fps,
                            BackendPreference preference,
                            cv::VideoCapture& capture,
                            CameraSessionInfo& sessionInfo) {
    capture.release();
    sessionInfo = {};
    sessionInfo.requestedWidth = width;
    sessionInfo.requestedHeight = height;
    sessionInfo.requestedFps = fps;

    std::vector<OpenCandidate> candidates;
    const auto addDefaultCandidates = [&](int api) {
        candidates.push_back({api, width, height, true, true});
        candidates.push_back({api, width, height, false, true});
        candidates.push_back({api, width, height, true, false});
        candidates.push_back({api, width, height, false, false});
        if (width > 640 || height > 480) {
            candidates.push_back({api, 640, 480, true, true});
            candidates.push_back({api, 640, 480, false, true});
        }
    };

    switch (preference) {
        case BackendPreference::MSMF:
            addDefaultCandidates(cv::CAP_MSMF);
            break;
        case BackendPreference::DSHOW:
            addDefaultCandidates(cv::CAP_DSHOW);
            break;
        case BackendPreference::ANY:
            addDefaultCandidates(cv::CAP_ANY);
            break;
        case BackendPreference::Auto:
        default:
            addDefaultCandidates(cv::CAP_DSHOW);
            addDefaultCandidates(cv::CAP_MSMF);
            candidates.push_back({cv::CAP_ANY, 640, 480, false, false});
            break;
    }

    std::ostringstream errors;
    int attempt = 0;
    for (const OpenCandidate& candidate : candidates) {
        ++attempt;
        capture.release();

        bool opened = false;
        if (candidate.useParams) {
            std::vector<int> params{
                cv::CAP_PROP_FRAME_WIDTH, candidate.width,
                cv::CAP_PROP_FRAME_HEIGHT, candidate.height,
                cv::CAP_PROP_FPS, static_cast<int>(std::lround(fps)),
            };
            if (candidate.useMjpg) {
                params.insert(params.end(), {cv::CAP_PROP_FOURCC,
                                             cv::VideoWriter::fourcc('M', 'J', 'P', 'G')});
            }
            opened = capture.open(cameraIndex, candidate.api, params);
        } else {
            opened = capture.open(cameraIndex, candidate.api);
            if (opened && capture.isOpened()) {
                capture.set(cv::CAP_PROP_FRAME_WIDTH, candidate.width);
                capture.set(cv::CAP_PROP_FRAME_HEIGHT, candidate.height);
                capture.set(cv::CAP_PROP_FPS, fps);
                if (candidate.useMjpg) {
                    capture.set(cv::CAP_PROP_FOURCC,
                                cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
                }
            }
        }
        if (opened && capture.isOpened()) {
            capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
            cv::Mat probeFrame;
            if (capture.read(probeFrame) && !probeFrame.empty()) {
                sessionInfo.opened = true;
                sessionInfo.backendApi = candidate.api;
                try {
                    sessionInfo.backendName = capture.getBackendName();
                } catch (const cv::Exception&) {
                    sessionInfo.backendName = candidate.api == cv::CAP_MSMF ? "MSMF" :
                                              candidate.api == cv::CAP_DSHOW ? "DSHOW" : "ANY";
                }
                sessionInfo.actualWidth = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
                sessionInfo.actualHeight = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
                sessionInfo.actualFps = capture.get(cv::CAP_PROP_FPS);
                sessionInfo.fourcc = trim(fourccToString(capture.get(cv::CAP_PROP_FOURCC)));
                if (sessionInfo.actualWidth <= 0 || sessionInfo.actualHeight <= 0) {
                    sessionInfo.actualWidth = probeFrame.cols;
                    sessionInfo.actualHeight = probeFrame.rows;
                }
                return true;
            }
        }

        if (attempt > 1) {
            errors << "; ";
        }
        errors << "candidate " << attempt << " (api=" << candidate.api << ", "
               << candidate.width << "x" << candidate.height
               << (candidate.useMjpg ? ", MJPG" : "")
               << (candidate.useParams ? ", props" : ", plain") << ") failed";
    }

    capture.release();
    sessionInfo.error = errors.str();
    return false;
}

}  // namespace aether
