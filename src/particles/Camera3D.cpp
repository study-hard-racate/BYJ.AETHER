#include "particles/Camera3D.h"

#include <cmath>

namespace aether::particles {

float Camera3D::focalLength(int viewportHeight) const {
    return static_cast<float>(viewportHeight * 0.5) / std::tan(fovYRad * 0.5F);
}

cv::Vec3f Camera3D::worldToCameraRotated(const cv::Vec3f& world) const {
    const float cy = std::cos(yawRad);
    const float sy = std::sin(yawRad);
    const float cp = std::cos(pitchRad);
    const float sp = std::sin(pitchRad);

    const float x1 = cy * world[0] + sy * world[2];
    const float y1 = world[1];
    const float z1 = -sy * world[0] + cy * world[2];

    return {x1, cp * y1 - sp * z1, sp * y1 + cp * z1};
}

cv::Vec3f Camera3D::cameraRotatedToWorld(const cv::Vec3f& rotated) const {
    const float cy = std::cos(yawRad);
    const float sy = std::sin(yawRad);
    const float cp = std::cos(pitchRad);
    const float sp = std::sin(pitchRad);

    const float y1 = cp * rotated[1] + sp * rotated[2];
    const float z1 = -sp * rotated[1] + cp * rotated[2];
    return {cy * rotated[0] - sy * z1, y1, sy * rotated[0] + cy * z1};
}

ProjectedPoint Camera3D::project(const cv::Vec3f& world, int width, int height) const {
    ProjectedPoint projected;
    const cv::Vec3f rotated = worldToCameraRotated(world);
    projected.depth = distance - rotated[2];
    if (projected.depth <= 0.08F) {
        return projected;
    }
    const float focal = focalLength(height);
    projected.screen.x = static_cast<float>(width) * 0.5F + focal * rotated[0] / projected.depth;
    projected.screen.y = static_cast<float>(height) * 0.5F - focal * rotated[1] / projected.depth;
    projected.visible = projected.screen.x >= -128.0F && projected.screen.x <= width + 128.0F &&
                        projected.screen.y >= -128.0F && projected.screen.y <= height + 128.0F;
    return projected;
}

cv::Vec3f Camera3D::unprojectToPlaneZ(const cv::Point2f& screen, int width, int height,
                                      float planeZ) const {
    const float focal = focalLength(height);
    const float ndcX = (screen.x - static_cast<float>(width) * 0.5F) / focal;
    const float ndcY = (static_cast<float>(height) * 0.5F - screen.y) / focal;
    const cv::Vec3f cameraOriginRotated{0.0F, 0.0F, distance};
    const cv::Vec3f cameraOriginWorld = cameraRotatedToWorld(cameraOriginRotated);
    const cv::Vec3f rayWorld = cameraRotatedToWorld({ndcX, ndcY, -1.0F});
    const float t = std::abs(rayWorld[2]) > 1.0e-4F
                        ? (planeZ - cameraOriginWorld[2]) / rayWorld[2]
                        : distance;
    return cameraOriginWorld + rayWorld * t;
}

cv::Vec3f Camera3D::originWorld() const {
    return cameraRotatedToWorld({0.0F, 0.0F, distance});
}

cv::Vec3f Camera3D::rayDirection(const cv::Point2f& screen, int width, int height) const {
    const float focal = focalLength(height);
    const float ndcX = (screen.x - static_cast<float>(width) * 0.5F) / focal;
    const float ndcY = (static_cast<float>(height) * 0.5F - screen.y) / focal;
    return cameraRotatedToWorld({ndcX, ndcY, -1.0F});
}

cv::Vec3f Camera3D::unprojectToPlane(const cv::Point2f& screen, int width, int height,
                                     const cv::Vec3f& pointOnPlane,
                                     const cv::Vec3f& planeNormal) const {
    const cv::Vec3f origin = originWorld();
    const cv::Vec3f ray = rayDirection(screen, width, height);
    const float denominator = ray.dot(planeNormal);
    if (std::abs(denominator) < 1.0e-5F) {
        return pointOnPlane;
    }
    const float t = (pointOnPlane - origin).dot(planeNormal) / denominator;
    return origin + ray * std::max(0.0F, t);
}

}  // namespace aether::particles
