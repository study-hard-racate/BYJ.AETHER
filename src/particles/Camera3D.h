#pragma once

#include <opencv2/core.hpp>

namespace aether::particles {

struct ProjectedPoint {
    cv::Point2f screen{};
    float depth = 0.0F;
    bool visible = false;
};

class Camera3D {
public:
    float yawRad = 0.0F;
    float pitchRad = 0.0F;
    float distance = 3.2F;
    float fovYRad = 0.8726646F;

    float focalLength(int viewportHeight) const;
    ProjectedPoint project(const cv::Vec3f& world, int width, int height) const;
    cv::Vec3f unprojectToPlaneZ(const cv::Point2f& screen, int width, int height,
                                float planeZ = 0.0F) const;
    cv::Vec3f unprojectToPlane(const cv::Point2f& screen, int width, int height,
                               const cv::Vec3f& pointOnPlane,
                               const cv::Vec3f& planeNormal) const;
    cv::Vec3f originWorld() const;
    cv::Vec3f rayDirection(const cv::Point2f& screen, int width, int height) const;

    cv::Vec3f worldToCameraRotated(const cv::Vec3f& world) const;
    cv::Vec3f cameraRotatedToWorld(const cv::Vec3f& rotated) const;
};

}  // namespace aether::particles
