#include "particles/LocalGrabField.h"

#include <algorithm>
#include <cmath>

namespace aether::particles {
namespace {

cv::Vec3f normalizedOr(const cv::Vec3f& value, const cv::Vec3f& fallback) {
    const float squared = value.dot(value);
    if (!std::isfinite(squared) || squared <= 1.0e-12F) {
        return fallback;
    }
    return value * (1.0F / std::sqrt(squared));
}

cv::Vec3f clampLength(const cv::Vec3f& value, float maximum) {
    const float squared = value.dot(value);
    if (!std::isfinite(squared) || squared <= maximum * maximum) {
        return value;
    }
    return value * (maximum / std::sqrt(squared));
}

cv::Vec3f rotateAroundZ(const cv::Vec3f& value, float angle) {
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    return {value[0] * c - value[1] * s,
            value[0] * s + value[1] * c,
            value[2]};
}

}  // namespace

bool LocalGrabField::finite(const cv::Vec3f& value) {
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

float LocalGrabField::length(const cv::Vec3f& value) {
    return std::sqrt(std::max(0.0F, value.dot(value)));
}

bool LocalGrabField::validHandle(const Handle& handle,
                                 const std::vector<Particle>& particles,
                                 int activeCount) {
    return handle.index >= 0 && handle.index < activeCount &&
           static_cast<std::size_t>(handle.index) < particles.size() &&
           particles[static_cast<std::size_t>(handle.index)].generation == handle.generation;
}

void LocalGrabField::addHandle(std::vector<Particle>& particles, int activeCount,
                               int index, bool aura, float follow) {
    if (index < 0 || index >= activeCount ||
        static_cast<std::size_t>(index) >= particles.size()) {
        return;
    }
    if (std::any_of(handles_.begin(), handles_.end(),
                    [index](const Handle& handle) { return handle.index == index; })) {
        return;
    }
    Particle& particle = particles[static_cast<std::size_t>(index)];
    if (!finite(particle.position)) {
        return;
    }
    particle.savedVelocity = particle.velocity;
    particle.hasSavedVelocity = true;
    particle.locallyActive = false;

    Handle handle;
    handle.index = index;
    handle.generation = particle.generation;
    handle.aura = aura;
    handle.follow = std::clamp(follow, 0.0F, 1.0F);
    handle.phase = std::fmod(static_cast<float>(index) * 2.3999632F +
                                 particle.twinklePhase * 0.37F,
                             6.2831853F);
    handle.initialPosition = particle.position;
    handle.restOffset = particle.position - initialAnchor_;
    handle.position = particle.position;
    handle.velocity = particle.velocity;
    handles_.push_back(handle);
}

void LocalGrabField::begin(std::vector<Particle>& particles, int activeCount,
                           const std::vector<int>& coreMembers,
                           const std::vector<int>& auraMembers,
                           const cv::Vec3f& anchorWorld) {
    clear(&particles);
    if (!finite(anchorWorld)) {
        return;
    }
    initialAnchor_ = anchorWorld;
    anchor_ = anchorWorld;
    targetAnchor_ = anchorWorld;
    anchorVelocity_ = {};
    displayStretch_ = 1.0F;

    const int coreCap = std::max(1, tuning_.maxCoreHandles);
    const int auraCap = std::max(0, tuning_.maxAuraHandles);
    handles_.reserve(static_cast<std::size_t>(std::min(coreCap, static_cast<int>(coreMembers.size())) +
                                              std::min(auraCap, static_cast<int>(auraMembers.size()))));
    for (int index : coreMembers) {
        if (static_cast<int>(handles_.size()) >= coreCap) {
            break;
        }
        addHandle(particles, activeCount, index, false, 1.0F);
    }
    const int coreCount = static_cast<int>(handles_.size());
    for (int index : auraMembers) {
        if (static_cast<int>(handles_.size()) >= coreCount + auraCap) {
            break;
        }
        // Aura always trails its core: the first rings follow visibly, the
        // outer haze mostly stretches and swirls in place.
        const float relative = static_cast<float>(index % 23) / 22.0F;
        const float follow = 0.22F + 0.34F * std::clamp(1.0F - relative, 0.0F, 1.0F);
        addHandle(particles, activeCount, index, true, follow);
    }
}

void LocalGrabField::drag(std::vector<Particle>& particles,
                          const cv::Vec3f& targetAnchor, float dt) {
    if (handles_.empty() || !finite(targetAnchor)) {
        return;
    }
    targetAnchor_ = targetAnchor;
    const float clampedDt = std::clamp(dt, 1.0F / 240.0F, 0.08F);
    const int substeps = std::clamp(static_cast<int>(std::ceil(clampedDt * 120.0F)), 1, 8);
    const float step = clampedDt / static_cast<float>(substeps);
    for (int i = 0; i < substeps; ++i) {
        integrate(particles, step);
    }
}

void LocalGrabField::integrate(std::vector<Particle>& particles, float dt) {
    const cv::Vec3f anchorAcceleration =
        clampLength((targetAnchor_ - anchor_) * tuning_.anchorStiffness -
                        anchorVelocity_ * tuning_.anchorDamping,
                    36.0F);
    anchorVelocity_ += anchorAcceleration * dt;
    anchorVelocity_ = clampLength(anchorVelocity_, 8.0F);
    anchor_ += anchorVelocity_ * dt;
    if (!finite(anchor_)) {
        release(particles);
        return;
    }

    const float speed = length(anchorVelocity_);
    const cv::Vec3f direction = normalizedOr(anchorVelocity_, {1.0F, 0.0F, 0.0F});
    displayStretch_ = 1.0F + std::clamp(tuning_.stretchGain * speed * 0.24F, 0.0F,
                                        std::max(0.0F, tuning_.maxStretch - 1.0F));

    for (Handle& handle : handles_) {
        if (!validHandle(handle, particles, static_cast<int>(particles.size()))) {
            continue;
        }
        const float zoneFollow = handle.aura ? handle.follow : 1.0F;
        cv::Vec3f offset = handle.restOffset;
        if (handle.aura) {
            // Aura starts at its own frozen position and only receives part of
            // the anchor displacement, which makes the trail feel volumetric.
            const float lateral = offset.dot(direction);
            const float stretch = 1.0F + (displayStretch_ - 1.0F) * 0.72F;
            offset += direction * lateral * (stretch - 1.0F);
        } else {
            const float along = offset.dot(direction);
            offset += direction * along * (displayStretch_ - 1.0F);
            const float compression = 1.0F - 0.10F * (displayStretch_ - 1.0F);
            offset = direction * offset.dot(direction) +
                     (offset - direction * offset.dot(direction)) * compression;
        }
        const float swirl = tuning_.swirlStrength *
                            std::clamp(speed, 0.0F, 3.5F) *
                            (handle.aura ? 0.16F : 0.065F) *
                            (0.72F + 0.28F * std::sin(handle.phase));
        offset = rotateAroundZ(offset, swirl);

        cv::Vec3f desired{};
        if (handle.aura) {
            desired = handle.initialPosition + (anchor_ - initialAnchor_) * zoneFollow +
                      (offset - handle.restOffset) * tuning_.fluidStrength;
        } else {
            desired = anchor_ + offset;
            const float speedRatio = std::clamp(length(handle.velocity) / 10.0F, 0.0F, 1.0F);
            desired += cv::Vec3f{std::sin(handle.phase + speed), std::cos(handle.phase * 1.31F),
                                 0.35F * std::sin(handle.phase * 0.71F)} *
                       (tuning_.fluidStrength * 0.025F * speedRatio);
        }

        const float stiffness = tuning_.handleStiffness * (handle.aura ? 0.34F : 1.0F);
        const float damping = 2.0F * 0.92F * std::sqrt(std::max(1.0F, stiffness));
        cv::Vec3f acceleration = (desired - handle.position) * stiffness -
                                 handle.velocity * damping;
        acceleration = clampLength(acceleration, 90.0F);
        handle.velocity += acceleration * dt;
        handle.velocity = clampLength(handle.velocity, handle.aura ? 7.0F : 12.0F);
        handle.position += handle.velocity * dt;
        if (!finite(handle.position) || !finite(handle.velocity)) {
            handle.position = desired;
            handle.velocity = {};
        }

        Particle& particle = particles[static_cast<std::size_t>(handle.index)];
        particle.position = handle.position;
        particle.velocity = handle.velocity;
        particle.hasSavedVelocity = true;
        particle.locallyActive = false;
    }
}

void LocalGrabField::release(std::vector<Particle>& particles,
                             const cv::Vec3f& inheritedVelocity, float carryScale) {
    const float carry = std::clamp(tuning_.releaseVelocityCarry * carryScale, 0.0F, 1.25F);
    const cv::Vec3f safeInherited = finite(inheritedVelocity) ? inheritedVelocity : cv::Vec3f{};
    for (Handle& handle : handles_) {
        if (handle.index < 0 || static_cast<std::size_t>(handle.index) >= particles.size() ||
            particles[static_cast<std::size_t>(handle.index)].generation != handle.generation) {
            continue;
        }
        Particle& particle = particles[static_cast<std::size_t>(handle.index)];
        const cv::Vec3f original = particle.hasSavedVelocity ? particle.savedVelocity : cv::Vec3f{};
        particle.position = handle.position;
        particle.velocity = original * (0.18F * (1.0F - carry)) +
                            handle.velocity * carry + safeInherited;
        particle.velocity = clampLength(particle.velocity, 10.0F);
        particle.savedVelocity = {};
        particle.hasSavedVelocity = false;
        particle.locallyActive = false;
    }
    handles_.clear();
    anchorVelocity_ = {};
    displayStretch_ = 1.0F;
}

void LocalGrabField::clear(std::vector<Particle>* particles) {
    if (particles != nullptr) {
        release(*particles);
        return;
    }
    handles_.clear();
    anchor_ = {};
    anchorVelocity_ = {};
    targetAnchor_ = {};
    displayStretch_ = 1.0F;
}

LocalGrabField::Snapshot LocalGrabField::snapshot() const {
    Snapshot result;
    result.active = !handles_.empty();
    for (const Handle& handle : handles_) {
        if (handle.aura) {
            ++result.auraHandles;
        } else {
            ++result.coreHandles;
        }
    }
    result.stretch = displayStretch_;
    result.anchor = anchor_;
    result.anchorVelocity = anchorVelocity_;
    return result;
}

}  // namespace aether::particles
