#pragma once

#include <opencv2/videoio.hpp>

#include <string>

namespace aether {

enum class BackendPreference {
    Auto,
    MSMF,
    DSHOW,
    ANY,
};

struct CameraSessionInfo {
    bool opened = false;
    int backendApi = 0;
    std::string backendName;
    int requestedWidth = 0;
    int requestedHeight = 0;
    double requestedFps = 0.0;
    int actualWidth = 0;
    int actualHeight = 0;
    double actualFps = 0.0;
    std::string fourcc;
    std::string error;
};

BackendPreference parseBackendPreference(const std::string& value);
std::string backendPreferenceName(BackendPreference preference);

bool openCameraWithFallback(int cameraIndex, int width, int height, double fps,
                            BackendPreference preference,
                            cv::VideoCapture& capture,
                            CameraSessionInfo& sessionInfo);

}  // namespace aether
