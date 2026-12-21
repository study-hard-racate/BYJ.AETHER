#include "particles/ParticleWorld.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aether::particles {
namespace {

constexpr float kPi = 3.14159265358979323846F;
constexpr float kTwoPi = 2.0F * kPi;

float length(const cv::Vec3f& value) {
    return std::sqrt(value.dot(value));
}

cv::Vec3f normalizedOr(const cv::Vec3f& value, const cv::Vec3f& fallback) {
    const float len = length(value);
    return len > 1.0e-6F ? value * (1.0F / len) : fallback;
}

}  // namespace

ParticleWorld::ParticleWorld(int capacity, std::uint32_t seed)
    : particles_(static_cast<std::size_t>(std::max(1, capacity))),
      shockwaves_(4),
      randomState_(seed == 0 ? 1U : seed),
      initialSeed_(seed == 0 ? 1U : seed) {
    reset();
}

float ParticleWorld::random01() {
    std::uint32_t x = randomState_;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    randomState_ = x;
    return static_cast<float>(x & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
}

cv::Vec3f ParticleWorld::randomUnitVector() {
    const float z = random01() * 2.0F - 1.0F;
    const float phi = random01() * kTwoPi;
    const float r = std::sqrt(std::max(0.0F, 1.0F - z * z));
    return {r * std::cos(phi), z, r * std::sin(phi)};
}

void ParticleWorld::initializeParticle(Particle& particle, bool randomizeHome) {
    if (randomizeHome || length(particle.ambientHome) <= 1.0e-6F) {
        particle.ambientHome = {
            (random01() * 2.0F - 1.0F) * 2.75F,
            (random01() * 2.0F - 1.0F) * 1.48F,
            (random01() * 2.0F - 1.0F) * 0.90F,
        };
    }
    particle.position = particle.ambientHome;
    particle.velocity = {0.0F, 0.0F, 0.0F};
    particle.savedVelocity = {0.0F, 0.0F, 0.0F};
    particle.launchOffset = {0.0F, 0.0F, 0.0F};
    particle.state = ParticleState::Ambient;
    particle.groupId = 0;
    particle.ageSec = 0.0F;
    particle.lifetimeSec = 0.0F;
    particle.baseBrightness = 0.20F + random01() * 0.32F;
    particle.brightness = particle.baseBrightness;
    particle.sizeWorld = 0.006F + random01() * 0.009F;
    particle.driftPhaseX = random01() * kTwoPi;
    particle.driftPhaseY = random01() * kTwoPi;
    particle.driftPhaseZ = random01() * kTwoPi;
    particle.driftSpeed = 0.18F + random01() * 0.42F;
    particle.driftAmplitude = 0.025F + random01() * 0.075F;
    particle.twinklePhase = random01() * kTwoPi;
    particle.hasSavedVelocity = false;
    particle.locallyActive = false;
}

void ParticleWorld::reset() {
    randomState_ = initialSeed_;
    sceneTime_ = 0.0;
    accumulator_ = 0.0;
    nextGroupId_ = 0;
    frozen_ = false;
    palmTargetActive_ = false;
    ball_ = {};
    for (Particle& particle : particles_) {
        particle = {};
        initializeParticle(particle, true);
    }
    for (Shockwave& shockwave : shockwaves_) {
        shockwave = {};
    }
    activeCount_ = std::clamp(static_cast<int>(std::lround(5000.0F * densityScale_)), 1,
                              static_cast<int>(particles_.size()));
    gatherCount_ = std::clamp(static_cast<int>(std::lround(1600.0F * densityScale_)), 1,
                              activeCount_);
}

void ParticleWorld::setPalmTargetWorld(const cv::Vec3f& target, bool active) {
    palmTargetActive_ = active;
    palmTargetWorld_ = target;
    if (active && ball_.phase == BallPhase::Gathering) {
        ball_.center = target;
    }
}

void ParticleWorld::setDensityScale(float scale) {
    const float clamped = std::clamp(scale, 0.20F, 2.00F);
    const int requested = std::clamp(
        static_cast<int>(std::lround(5000.0F * clamped)), 1,
        static_cast<int>(particles_.size()));
    if (requested < activeCount_) {
        for (int i = requested; i < activeCount_; ++i) {
            Particle& particle = particles_[static_cast<std::size_t>(i)];
            if (particle.state != ParticleState::Ambient || particle.locallyActive) {
                initializeParticle(particle, true);
            }
        }
        if (ball_.phase != BallPhase::Inactive) {
            auto& members = ball_.members;
            members.erase(std::remove_if(members.begin(), members.end(),
                                         [requested](int index) { return index >= requested; }),
                          members.end());
            if (members.empty()) {
                ball_ = {};
            }
        }
    }
    densityScale_ = clamped;
    activeCount_ = requested;
    gatherCount_ = std::clamp(static_cast<int>(std::lround(1600.0F * clamped)), 1,
                              activeCount_);
}

void ParticleWorld::setOrbSizeScale(float scale) {
    orbSizeScale_ = std::clamp(scale, 0.50F, 1.80F);
}

void ParticleWorld::setFlingSensitivity(float sensitivity) {
    flingSensitivity_ = std::clamp(sensitivity, 0.45F, 2.20F);
}

void ParticleWorld::setFrozen(bool frozen) {
    frozen_ = frozen;
    accumulator_ = 0.0;
    if (!frozen) {
        for (Particle& particle : particles_) {
            particle.locallyActive = false;
        }
    }
}

void ParticleWorld::handleGestureEvents(const std::vector<gesture::GestureEvent>& events,
                                        const gesture::GestureSnapshot& gesture) {
    for (const gesture::GestureEvent& event : events) {
        switch (event.type) {
            case gesture::GestureEventType::RightGatherStarted:
                if (!frozen_) {
                    startGather(palmTargetActive_ ? palmTargetWorld_ : cv::Vec3f{0.0F, 0.0F, 0.0F});
                }
                break;
            case gesture::GestureEventType::RightReleaseExplode:
                if (!frozen_) {
                    releaseBall(GatherRelease::Explode, {}, 1.0F);
                }
                break;
            case gesture::GestureEventType::RightReleaseLaunch:
                if (!frozen_) {
                    const cv::Point2f pixelDirection = event.motion.directionPxPerSec;
                    float dx = pixelDirection.x;
                    float dy = -pixelDirection.y;
                    const float magnitude = std::sqrt(dx * dx + dy * dy);
                    if (magnitude > 1.0F) {
                        dx /= magnitude;
                        dy /= magnitude;
                    } else {
                        dx = 1.0F;
                        dy = 0.35F;
                    }
                    const float baseSpeed = std::clamp(
                        2.2F + event.motion.averageSpeedPalmWidthsPerSec * 0.22F,
                        2.5F, 4.6F);
                    const float speed = baseSpeed * (0.78F + 0.22F * flingSensitivity_);
                    const float depthSpeed = 0.16F * flingSensitivity_;
                    pendingLaunchDirection_ = normalizedOr(
                        cv::Vec3f{dx, dy, depthSpeed}, {1.0F, 0.0F, 0.0F});
                    pendingLaunchStrength_ = std::clamp(
                        speed / 3.0F * (0.88F + 0.12F * flingSensitivity_), 0.72F, 2.05F);
                    releaseBall(GatherRelease::Launch, pendingLaunchDirection_, speed);
                }
                break;
            case gesture::GestureEventType::LeftFreeze:
                setFrozen(true);
                break;
            case gesture::GestureEventType::LeftUnfreeze:
                setFrozen(false);
                if (ball_.phase == BallPhase::Gathering &&
                    gesture.right.confirmedPosture != gesture::HandPosture::Fist) {
                    releaseBall(GatherRelease::Dissipate, {}, 0.35F);
                }
                break;
            default:
                break;
        }
    }
    (void)gesture;
}

void ParticleWorld::startGather(const cv::Vec3f& target) {
    if (ball_.phase != BallPhase::Inactive) {
        return;
    }

    std::vector<int> candidates;
    candidates.reserve(static_cast<std::size_t>(activeCount_));
    for (std::size_t i = 0; i < static_cast<std::size_t>(activeCount_); ++i) {
        if (particles_[i].state == ParticleState::Ambient) {
            candidates.push_back(static_cast<int>(i));
        }
    }
    const int count = std::min<int>(gatherCount_, static_cast<int>(candidates.size()));
    if (count <= 0) {
        return;
    }
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                      [&](int lhs, int rhs) {
                          const cv::Vec3f dl = particles_[static_cast<std::size_t>(lhs)].position - target;
                          const cv::Vec3f dr = particles_[static_cast<std::size_t>(rhs)].position - target;
                          return dl.dot(dl) < dr.dot(dr);
                      });

    ball_ = {};
    ball_.phase = BallPhase::Gathering;
    ball_.groupId = ++nextGroupId_;
    ball_.center = target;
    ball_.members.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const int index = candidates[static_cast<std::size_t>(i)];
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.state = ParticleState::Gathered;
        particle.groupId = ball_.groupId;
        particle.ageSec = 0.0F;
        particle.lifetimeSec = 0.0F;
        particle.velocity = {0.0F, 0.0F, 0.0F};
        particle.orbitRadius = 0.055F + 0.29F * std::cbrt(random01());
        particle.orbitAngle = random01() * kTwoPi;
        particle.orbitAngularSpeed = 1.5F + random01() * 1.6F;
        particle.orbitElevation = std::asin(std::clamp(random01() * 2.0F - 1.0F,
                                                       -1.0F, 1.0F));
        particle.brightness = 0.72F + random01() * 0.28F;
        ball_.members.push_back(index);
    }
}

void ParticleWorld::releaseBall(GatherRelease release, const cv::Vec3f& launchDirection,
                                float strength) {
    if (ball_.phase == BallPhase::Inactive) {
        return;
    }
    if (release == GatherRelease::Launch && ball_.phase == BallPhase::Gathering) {
        ball_.phase = BallPhase::Launched;
        ball_.ageSec = 0.0F;
        ball_.flightDurationSec = 0.65F;
        ball_.velocity = normalizedOr(launchDirection, {1.0F, 0.0F, 0.0F}) * strength;
        for (int index : ball_.members) {
            Particle& particle = particles_[static_cast<std::size_t>(index)];
            particle.state = ParticleState::Launched;
            particle.launchOffset = particle.position - ball_.center;
            particle.velocity = ball_.velocity;
            particle.ageSec = 0.0F;
        }
        return;
    }
    if (ball_.phase == BallPhase::Gathering) {
        const float scale = release == GatherRelease::Dissipate ? 0.35F : 1.0F;
        explodeBall(ball_.center, {}, scale, release == GatherRelease::Dissipate ? 0.7F : 1.0F);
        spawnShockwave(ball_.center, release == GatherRelease::Dissipate ? 0.55F : 1.0F);
    }
}

void ParticleWorld::updateGathering(float dt) {
    ball_.ageSec += dt;
    const float charge = std::clamp(ball_.ageSec / 1.5F, 0.0F, 1.0F);
    const float radiusScale = 0.80F + 0.34F * charge;
    const float omega = 7.5F + 3.5F * charge;
    const float damping = 2.0F * 0.92F * omega;

    for (int index : ball_.members) {
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.orbitAngle += particle.orbitAngularSpeed * (0.65F + 0.85F * charge) * dt;
        const float radius = particle.orbitRadius * radiusScale * orbSizeScale_;
        const float cosElevation = std::cos(particle.orbitElevation);
        const cv::Vec3f offset{
            radius * cosElevation * std::cos(particle.orbitAngle),
            radius * std::sin(particle.orbitElevation),
            radius * cosElevation * std::sin(particle.orbitAngle),
        };
        const cv::Vec3f target = ball_.center + offset;
        cv::Vec3f acceleration = (target - particle.position) * (omega * omega) -
                                 particle.velocity * damping;
        particle.velocity += acceleration * dt;
        const float speed = length(particle.velocity);
        if (speed > 18.0F) {
            particle.velocity *= 18.0F / speed;
        }
        particle.position += particle.velocity * dt;
        particle.ageSec += dt;
        particle.brightness = 0.72F + 0.28F * charge;
        particle.sizeWorld = (0.009F + 0.007F * particle.orbitRadius / 0.35F) *
                             std::sqrt(orbSizeScale_);
    }
}

void ParticleWorld::updateLaunched(float dt) {
    ball_.ageSec += dt;
    ball_.center += ball_.velocity * dt;
    for (int index : ball_.members) {
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.position = ball_.center + particle.launchOffset;
        particle.velocity = ball_.velocity;
        particle.ageSec += dt;
        particle.brightness = 0.96F;
    }
    if (ball_.ageSec >= ball_.flightDurationSec) {
        const cv::Vec3f burstCenter = ball_.center;
        explodeBall(burstCenter, ball_.velocity * 0.32F, 1.0F, 1.0F);
        spawnShockwave(burstCenter, 1.15F);
    }
}

void ParticleWorld::explodeBall(const cv::Vec3f& center, const cv::Vec3f& inheritedVelocity,
                                float speedScale, float particleSizeScale) {
    for (int index : ball_.members) {
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        cv::Vec3f radial = normalizedOr(particle.position - center, randomUnitVector());
        const cv::Vec3f jitter = randomUnitVector() * 0.38F;
        radial = normalizedOr(radial + jitter, radial);
        const float speed = (0.85F + random01() * 1.85F) * speedScale;
        particle.velocity = inheritedVelocity + radial * speed;
        particle.state = ParticleState::Exploding;
        particle.groupId = 0;
        particle.ageSec = 0.0F;
        particle.lifetimeSec = 2.2F + random01() * 1.8F;
        particle.brightness = 0.90F + random01() * 0.10F;
        particle.sizeWorld = (0.010F + random01() * 0.010F) * particleSizeScale;
        particle.hasSavedVelocity = false;
        particle.locallyActive = false;
    }
    ball_.phase = BallPhase::Inactive;
    ball_.velocity = {0.0F, 0.0F, 0.0F};
    ball_.ageSec = 0.0F;
    ball_.members.clear();
}

void ParticleWorld::updateExploding(Particle& particle, float dt) {
    particle.ageSec += dt;
    if (particle.ageSec >= particle.lifetimeSec) {
        initializeParticle(particle, true);
        return;
    }
    const float drag = 0.42F;
    particle.velocity *= std::max(0.0F, 1.0F - drag * dt);
    particle.velocity[1] -= 0.10F * dt;
    particle.position += particle.velocity * dt;
    const float remaining = particle.lifetimeSec - particle.ageSec;
    particle.brightness = std::clamp(remaining / 0.9F, 0.0F, 1.0F);
}

void ParticleWorld::updateAmbient(Particle& particle, float dt) {
    (void)dt;
    const float t = static_cast<float>(sceneTime_) * particle.driftSpeed;
    particle.position = {
        particle.ambientHome[0] + std::sin(t + particle.driftPhaseX) * particle.driftAmplitude,
        particle.ambientHome[1] + std::sin(t * 1.17F + particle.driftPhaseY) *
                                      particle.driftAmplitude * 0.72F,
        particle.ambientHome[2] + std::sin(t * 0.83F + particle.driftPhaseZ) *
                                      particle.driftAmplitude * 1.20F,
    };
    particle.velocity = {0.0F, 0.0F, 0.0F};
    const float twinkle = 0.72F + 0.28F * std::sin(
                                            static_cast<float>(sceneTime_) * 1.8F +
                                            particle.twinklePhase);
    particle.brightness = particle.baseBrightness * (0.62F + 0.38F * twinkle);
}

void ParticleWorld::spawnShockwave(const cv::Vec3f& center, float strength) {
    Shockwave* slot = nullptr;
    for (Shockwave& shockwave : shockwaves_) {
        if (!shockwave.active) {
            slot = &shockwave;
            break;
        }
    }
    if (slot == nullptr) {
        slot = &*std::max_element(shockwaves_.begin(), shockwaves_.end(),
                                  [](const Shockwave& lhs, const Shockwave& rhs) {
                                      return lhs.ageSec / lhs.lifetimeSec <
                                             rhs.ageSec / rhs.lifetimeSec;
                                  });
    }
    slot->active = true;
    slot->center = center;
    slot->ageSec = 0.0F;
    slot->lifetimeSec = 0.52F;
    slot->maxRadius = 0.95F * strength * orbSizeScale_;
}

void ParticleWorld::stepFixed(float dt) {
    if (frozen_) {
        return;
    }
    sceneTime_ += dt;

    if (ball_.phase == BallPhase::Gathering) {
        updateGathering(dt);
    } else if (ball_.phase == BallPhase::Launched) {
        updateLaunched(dt);
    }

    for (int i = 0; i < activeCount_; ++i) {
        Particle& particle = particles_[static_cast<std::size_t>(i)];
        switch (particle.state) {
            case ParticleState::Ambient: updateAmbient(particle, dt); break;
            case ParticleState::Exploding: updateExploding(particle, dt); break;
            case ParticleState::Gathered:
            case ParticleState::Launched:
                // Driven by the active ball group before this loop.
                break;
        }
    }
    for (Shockwave& shockwave : shockwaves_) {
        if (!shockwave.active) {
            continue;
        }
        shockwave.ageSec += dt;
        if (shockwave.ageSec >= shockwave.lifetimeSec) {
            shockwave.active = false;
        }
    }
}

void ParticleWorld::advance(double realDeltaSeconds) {
    if (frozen_) {
        accumulator_ = 0.0;
        return;
    }
    accumulator_ += std::clamp(realDeltaSeconds, 0.0, 0.12);
    int steps = 0;
    while (accumulator_ + 1.0e-9 >= fixedStep_ && steps < 3) {
        stepFixed(fixedStep_);
        accumulator_ -= fixedStep_;
        ++steps;
    }
    if (steps == 3 && accumulator_ > fixedStep_) {
        accumulator_ = 0.0;
    }
}

void ParticleWorld::beginLocalDrag(const std::vector<int>& members) {
    for (int index : members) {
        if (index < 0 || index >= activeCount_) {
            continue;
        }
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.savedVelocity = particle.velocity;
        particle.hasSavedVelocity = true;
        particle.locallyActive = false;
    }
}

void ParticleWorld::dragLocalGroup(const std::vector<int>& members,
                                   const std::vector<cv::Vec3f>& offsets,
                                   const cv::Vec3f& newAnchor, float dt) {
    const std::size_t count = std::min(members.size(), offsets.size());
    const float safeDt = std::max(dt, 1.0F / 120.0F);
    for (std::size_t i = 0; i < count; ++i) {
        const int index = members[i];
        if (index < 0 || index >= activeCount_) {
            continue;
        }
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        const cv::Vec3f previous = particle.position;
        particle.position = newAnchor + offsets[i];
        particle.velocity = (particle.position - previous) * (1.0F / safeDt);
        particle.locallyActive = false;
    }
}

void ParticleWorld::parkLocalGroup(const std::vector<int>& members) {
    for (int index : members) {
        if (index < 0 || index >= activeCount_) {
            continue;
        }
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        if (particle.hasSavedVelocity) {
            particle.velocity = particle.savedVelocity;
        }
        particle.hasSavedVelocity = false;
        particle.locallyActive = false;
    }
}

void ParticleWorld::throwLocalGroup(const std::vector<int>& members,
                                    const cv::Vec3f& velocity) {
    for (int index : members) {
        if (index < 0 || index >= activeCount_) {
            continue;
        }
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.state = ParticleState::Exploding;
        particle.velocity = velocity;
        particle.savedVelocity = velocity;
        particle.hasSavedVelocity = false;
        particle.locallyActive = true;
        particle.ageSec = std::min(particle.ageSec, 0.4F);
        particle.lifetimeSec = std::max(particle.lifetimeSec, 2.8F);
        particle.brightness = 0.95F;
    }
}

void ParticleWorld::updateLocalSelection(float dt) {
    if (!frozen_ || dt <= 0.0F) {
        return;
    }
    for (int i = 0; i < activeCount_; ++i) {
        Particle& particle = particles_[static_cast<std::size_t>(i)];
        if (particle.locallyActive) {
            updateExploding(particle, dt);
        }
    }
}

int ParticleWorld::locallyActiveCount() const {
    int count = 0;
    for (int i = 0; i < activeCount_; ++i) {
        const Particle& particle = particles_[static_cast<std::size_t>(i)];
        if (particle.locallyActive) {
            ++count;
        }
    }
    return count;
}

ParticleWorldStats ParticleWorld::stats() const {
    ParticleWorldStats result;
    for (int i = 0; i < activeCount_; ++i) {
        const Particle& particle = particles_[static_cast<std::size_t>(i)];
        switch (particle.state) {
            case ParticleState::Ambient: ++result.ambientCount; break;
            case ParticleState::Gathered: ++result.gatheredCount; break;
            case ParticleState::Launched: ++result.launchedCount; break;
            case ParticleState::Exploding: ++result.explodingCount; break;
        }
    }
    result.charge = ball_.phase == BallPhase::Gathering
                        ? std::clamp(ball_.ageSec / 1.5F, 0.0F, 1.0F)
                        : 0.0F;
    result.frozen = frozen_;
    result.sceneTimeSec = sceneTime_;
    return result;
}

}  // namespace aether::particles
