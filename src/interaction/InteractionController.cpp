#include "interaction/InteractionController.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace aether::interaction {
namespace {

constexpr float kYawLimit = 0.2094395F;    // 12 degrees
constexpr float kPitchLimit = 0.1047198F;  // 6 degrees
constexpr float kPi = 3.14159265358979323846F;

float length(const cv::Vec3f& value) {
    return std::sqrt(value.dot(value));
}

float screenDistance(const cv::Point2f& a, const cv::Point2f& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

}  // namespace

InteractionController::InteractionController(particles::Camera3D& camera,
                                             particles::ParticleWorld& world)
    : camera_(camera), world_(world) {}

cv::Vec3f InteractionController::normalizedOr(const cv::Vec3f& value,
                                              const cv::Vec3f& fallback) {
    const float len = length(value);
    return len > 1.0e-6F ? value * (1.0F / len) : fallback;
}

void InteractionController::nudgeOrbit(float deltaYawRad, float deltaPitchRad,
                                       const gesture::GestureSnapshot& gesture) {
    if (gesture.mode != gesture::InteractionMode::Frozen || mode_ == Mode::GrabHeld) {
        return;
    }
    camera_.yawRad = std::clamp(camera_.yawRad + deltaYawRad, -kYawLimit, kYawLimit);
    camera_.pitchRad = std::clamp(camera_.pitchRad + deltaPitchRad, -kPitchLimit, kPitchLimit);
    cameraReturning_ = false;
    if (mode_ == Mode::Orbit) {
        startYawRad_ = camera_.yawRad;
        startPitchRad_ = camera_.pitchRad;
        orbitStartPx_ = orbitPointerPx_;
    }
}

void InteractionController::setFlingSensitivity(float sensitivity) {
    flingSensitivity_ = std::clamp(sensitivity, 0.45F, 2.20F);
}

bool InteractionController::beginGrab(const gesture::HandSnapshot& right,
                                      int width, int height) {
    const auto& particles = world_.particles();
    const float pickRadiusPx = std::max(22.0F, right.palmWidthPx * 0.24F);
    int anchorIndex = -1;
    float frontDepth = std::numeric_limits<float>::max();

    const std::size_t activeCount = static_cast<std::size_t>(world_.activeParticleCount());
    for (std::size_t i = 0; i < activeCount; ++i) {
        const particles::Particle& particle = particles[i];
        if (particle.state != particles::ParticleState::Exploding || particle.locallyActive) {
            continue;
        }
        const particles::ProjectedPoint projected = camera_.project(particle.position, width, height);
        if (!projected.visible || screenDistance(projected.screen, right.pinchPointPx) > pickRadiusPx) {
            continue;
        }
        if (projected.depth < frontDepth) {
            frontDepth = projected.depth;
            anchorIndex = static_cast<int>(i);
        }
    }
    if (anchorIndex < 0) {
        return false;
    }

    anchorWorld_ = particles[static_cast<std::size_t>(anchorIndex)].position;
    selectedMembers_.clear();
    auraMembers_.clear();
    struct Candidate {
        int index = -1;
        float distancePx = 0.0F;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(activeCount);
    const float coreRadiusPx = std::clamp(right.palmWidthPx * 0.72F, 42.0F, 104.0F);
    const float auraRadiusPx = std::clamp(std::max(coreRadiusPx * 2.45F,
                                                   right.palmWidthPx * 1.90F),
                                          118.0F, 270.0F);
    for (std::size_t i = 0; i < activeCount; ++i) {
        const particles::Particle& particle = particles[i];
        if (particle.state != particles::ParticleState::Exploding || particle.locallyActive) {
            continue;
        }
        const particles::ProjectedPoint projected = camera_.project(particle.position, width, height);
        if (!projected.visible) {
            continue;
        }
        const float distancePx = screenDistance(projected.screen, right.pinchPointPx);
        if (static_cast<int>(i) == anchorIndex || distancePx <= auraRadiusPx) {
            candidates.push_back({static_cast<int>(i), distancePx});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& lhs, const Candidate& rhs) {
        return lhs.distancePx < rhs.distancePx;
    });
    std::vector<int> coreMembers;
    coreMembers.reserve(160);
    auraMembers_.reserve(420);
    for (const Candidate& candidate : candidates) {
        if (candidate.distancePx <= coreRadiusPx || candidate.index == anchorIndex) {
            if (coreMembers.size() < 160U) {
                coreMembers.push_back(candidate.index);
            }
        } else if (auraMembers_.size() < 420U) {
            auraMembers_.push_back(candidate.index);
        }
    }
    if (coreMembers.empty()) {
        return false;
    }
    selectedMembers_ = coreMembers;
    selectedMembers_.insert(selectedMembers_.end(), auraMembers_.begin(), auraMembers_.end());

    world_.beginLocalFluidGrab(coreMembers, auraMembers_, anchorWorld_);
    anchorNormal_ = normalizedOr(camera_.originWorld() - anchorWorld_, {0.0F, 0.0F, 1.0F});
    const cv::Vec3f pointerPlane = camera_.unprojectToPlane(
        right.pinchPointPx, width, height, anchorWorld_, anchorNormal_);
    anchorPlaneOffset_ = anchorWorld_ - pointerPlane;
    grabPointerPx_ = right.pinchPointPx;
    pointerHistory_.clear();
    pointerHistory_.push_back({timeSec_, right.pinchPointPx, pointerPlane});
    const float focal = camera_.focalLength(height);
    const particles::ProjectedPoint anchorProjection = camera_.project(anchorWorld_, width, height);
    selectionRadiusWorld_ = auraRadiusPx * std::max(anchorProjection.depth, 0.1F) /
                            std::max(1.0F, focal);
    mode_ = Mode::GrabHeld;
    return true;
}

void InteractionController::updateGrab(const gesture::HandSnapshot& right, double dt,
                                       int width, int height) {
    grabPointerPx_ = right.pinchPointPx;
    const cv::Vec3f pointerPlane = camera_.unprojectToPlane(
        right.pinchPointPx, width, height, anchorWorld_, anchorNormal_);
    const cv::Vec3f newAnchor = pointerPlane + anchorPlaneOffset_;
    world_.dragLocalGroup(selectedMembers_, {}, newAnchor, static_cast<float>(dt));
    anchorWorld_ = newAnchor;
    pointerHistory_.push_back({timeSec_, right.pinchPointPx, pointerPlane});
    while (pointerHistory_.size() > 2 &&
           timeSec_ - pointerHistory_.front().timeSec > 0.18) {
        pointerHistory_.pop_front();
    }
}

void InteractionController::finishGrab(const gesture::HandSnapshot& right) {
    bool fast = false;
    cv::Vec3f throwVelocity{};
    if (pointerHistory_.size() >= 2) {
        const PointerSample& first = pointerHistory_.front();
        const PointerSample& last = pointerHistory_.back();
        const double duration = last.timeSec - first.timeSec;
        if (duration >= 0.045) {
            float pathPx = 0.0F;
            for (std::size_t i = 1; i < pointerHistory_.size(); ++i) {
                pathPx += screenDistance(pointerHistory_[i - 1].screen, pointerHistory_[i].screen);
            }
            const float speedPalmWidths = pathPx /
                                          std::max(1.0F, right.palmWidthPx) /
                                          static_cast<float>(duration);
            const cv::Vec3f displacement = last.plane - first.plane;
            const float worldSpeed = length(displacement) / static_cast<float>(duration);
            const float speedThreshold = 1.70F / flingSensitivity_;
            const float worldThreshold = 1.50F / std::sqrt(flingSensitivity_);
            fast = speedPalmWidths >= speedThreshold && worldSpeed >= worldThreshold;
            if (fast) {
                throwVelocity = displacement * static_cast<float>(1.0 / duration) *
                                (0.82F + 0.18F * flingSensitivity_);
                const float speed = length(throwVelocity);
                if (speed > 8.0F) {
                    throwVelocity *= 8.0F / speed;
                }
            }
        }
    }
    if (fast) {
        world_.throwLocalGroup(selectedMembers_, throwVelocity);
    } else {
        world_.parkLocalGroup(selectedMembers_);
    }
    selectedMembers_.clear();
    auraMembers_.clear();
    pointerHistory_.clear();
    mode_ = Mode::None;
}

void InteractionController::updateCameraReturn(double dt) {
    if (!cameraReturning_) {
        return;
    }
    cameraReturnElapsed_ += dt;
    const float t = static_cast<float>(std::clamp(cameraReturnElapsed_ / 0.40, 0.0, 1.0));
    const float remaining = 1.0F - (3.0F * t * t - 2.0F * t * t * t);
    camera_.yawRad = cameraReturnStartYaw_ * remaining;
    camera_.pitchRad = cameraReturnStartPitch_ * remaining;
    if (t >= 1.0F) {
        camera_.yawRad = 0.0F;
        camera_.pitchRad = 0.0F;
        cameraReturning_ = false;
    }
}

void InteractionController::update(const gesture::GestureSnapshot& gesture,
                                   double realDeltaSeconds, int width, int height) {
    const double dt = std::clamp(realDeltaSeconds, 0.0, 0.12);
    timeSec_ += dt;
    const bool frozen = gesture.mode == gesture::InteractionMode::Frozen;
    const bool leftPinch = frozen && gesture.left.active &&
                           gesture.left.confirmedPosture == gesture::HandPosture::Pinch;
    const bool rightPinch = frozen && gesture.right.active &&
                            gesture.right.confirmedPosture == gesture::HandPosture::Pinch;

    if (!frozen) {
        if (mode_ == Mode::GrabHeld) {
            finishGrab(gesture.right);
        } else if (mode_ == Mode::Orbit) {
            mode_ = Mode::None;
        }
        if (!cameraReturning_ && (std::abs(camera_.yawRad) > 1.0e-4F ||
                                  std::abs(camera_.pitchRad) > 1.0e-4F)) {
            cameraReturning_ = true;
            cameraReturnElapsed_ = 0.0;
            cameraReturnStartYaw_ = camera_.yawRad;
            cameraReturnStartPitch_ = camera_.pitchRad;
        }
        updateCameraReturn(dt);
    } else if (mode_ == Mode::Orbit) {
        if (!leftPinch) {
            mode_ = Mode::None;
        } else {
            orbitPointerPx_ = gesture.left.pinchPointPx;
            const float dx = orbitPointerPx_.x - orbitStartPx_.x;
            const float dy = orbitPointerPx_.y - orbitStartPx_.y;
            camera_.yawRad = std::clamp(startYawRad_ + dx / std::max(1, width) * 1.00F,
                                         -kYawLimit, kYawLimit);
            camera_.pitchRad = std::clamp(startPitchRad_ - dy / std::max(1, height) * 0.65F,
                                           -kPitchLimit, kPitchLimit);
            cameraReturning_ = false;
        }
    } else if (mode_ == Mode::GrabHeld) {
        if (!rightPinch) {
            finishGrab(gesture.right);
        } else {
            updateGrab(gesture.right, dt, width, height);
        }
    } else if (mode_ == Mode::None && frozen) {
        if (leftPinch && !leftPinchWasHeld_) {
            mode_ = Mode::Orbit;
            startYawRad_ = camera_.yawRad;
            startPitchRad_ = camera_.pitchRad;
            orbitStartPx_ = gesture.left.pinchPointPx;
            orbitPointerPx_ = orbitStartPx_;
        } else if (rightPinch && !rightPinchWasHeld_) {
            beginGrab(gesture.right, width, height);
        }
    }

    world_.updateLocalSelection(static_cast<float>(dt));
    status_.orbitActive = mode_ == Mode::Orbit;
    status_.grabHeld = mode_ == Mode::GrabHeld;
    status_.selectedCount = mode_ == Mode::GrabHeld
                                ? static_cast<int>(selectedMembers_.size())
                                : 0;
    status_.flyingCount = world_.locallyActiveCount();
    status_.flying = status_.flyingCount > 0;
    status_.yawDegrees = camera_.yawRad * 180.0F / kPi;
    status_.pitchDegrees = camera_.pitchRad * 180.0F / kPi;
    leftPinchWasHeld_ = leftPinch;
    rightPinchWasHeld_ = rightPinch;
}

void InteractionController::drawOverlay(cv::Mat& bgrImage) const {
    if (bgrImage.empty()) {
        return;
    }
    if (mode_ == Mode::Orbit) {
        const cv::Point pointer(static_cast<int>(std::lround(orbitPointerPx_.x)),
                                static_cast<int>(std::lround(orbitPointerPx_.y)));
        cv::circle(bgrImage, pointer, 18, cv::Scalar(120, 255, 180), 3, cv::LINE_AA);
        cv::circle(bgrImage, pointer, 5, cv::Scalar(230, 255, 230), cv::FILLED, cv::LINE_AA);
    }
    if (mode_ == Mode::GrabHeld && selectedMembers_.size() > 0) {
        const particles::ProjectedPoint anchor = camera_.project(
            anchorWorld_, bgrImage.cols, bgrImage.rows);
        if (anchor.visible) {
            const float focal = camera_.focalLength(bgrImage.rows);
            const int radius = std::max(12, static_cast<int>(std::lround(
                                                selectionRadiusWorld_ * focal / anchor.depth)));
            const cv::Point center(static_cast<int>(std::lround(anchor.screen.x)),
                                   static_cast<int>(std::lround(anchor.screen.y)));
            cv::circle(bgrImage, center, radius, cv::Scalar(255, 215, 80), 2, cv::LINE_AA);
            cv::circle(bgrImage, center, 5, cv::Scalar(255, 245, 180), cv::FILLED, cv::LINE_AA);
        }
        const cv::Point pointer(static_cast<int>(std::lround(grabPointerPx_.x)),
                                static_cast<int>(std::lround(grabPointerPx_.y)));
        cv::circle(bgrImage, pointer, 14, cv::Scalar(255, 220, 110), 2, cv::LINE_AA);
    }
}

}  // namespace aether::interaction
