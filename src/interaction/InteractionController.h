#pragma once

#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/ParticleWorld.h"

#include <opencv2/core.hpp>

#include <deque>
#include <vector>

namespace aether::interaction {

struct InteractionStatus {
    bool orbitActive = false;
    bool grabHeld = false;
    bool flying = false;
    int selectedCount = 0;
    int flyingCount = 0;
    float yawDegrees = 0.0F;
    float pitchDegrees = 0.0F;
};

class InteractionController {
public:
    InteractionController(particles::Camera3D& camera, particles::ParticleWorld& world);

    void update(const gesture::GestureSnapshot& gesture, double realDeltaSeconds,
                int width, int height);
    void nudgeOrbit(float deltaYawRad, float deltaPitchRad,
                    const gesture::GestureSnapshot& gesture);
    void setFlingSensitivity(float sensitivity);
    void drawOverlay(cv::Mat& bgrImage) const;

    const InteractionStatus& status() const { return status_; }

private:
    struct PointerSample {
        double timeSec = 0.0;
        cv::Point2f screen{};
        cv::Vec3f plane{};
    };

    enum class Mode { None, Orbit, GrabHeld };

    static cv::Vec3f normalizedOr(const cv::Vec3f& value, const cv::Vec3f& fallback);
    bool beginGrab(const gesture::HandSnapshot& right, int width, int height);
    void updateGrab(const gesture::HandSnapshot& right, double dt, int width, int height);
    void finishGrab(const gesture::HandSnapshot& right);
    void updateCameraReturn(double dt);

    particles::Camera3D& camera_;
    particles::ParticleWorld& world_;
    Mode mode_ = Mode::None;
    InteractionStatus status_;

    float startYawRad_ = 0.0F;
    float startPitchRad_ = 0.0F;
    cv::Point2f orbitStartPx_{};
    cv::Point2f orbitPointerPx_{};

    std::vector<int> selectedMembers_;
    std::vector<cv::Vec3f> selectedOffsets_;
    cv::Vec3f anchorWorld_{};
    cv::Vec3f anchorNormal_{};
    cv::Vec3f anchorPlaneOffset_{};
    float selectionRadiusWorld_ = 0.34F;
    cv::Point2f grabPointerPx_{};
    std::deque<PointerSample> pointerHistory_;

    bool leftPinchWasHeld_ = false;
    bool rightPinchWasHeld_ = false;
    double timeSec_ = 0.0;

    bool cameraReturning_ = false;
    float flingSensitivity_ = 1.0F;
    double cameraReturnElapsed_ = 0.0;
    float cameraReturnStartYaw_ = 0.0F;
    float cameraReturnStartPitch_ = 0.0F;
};

}  // namespace aether::interaction
