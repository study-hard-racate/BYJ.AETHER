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

cv::Vec3f crossProduct(const cv::Vec3f& lhs, const cv::Vec3f& rhs) {
    return {lhs[1] * rhs[2] - lhs[2] * rhs[1],
            lhs[2] * rhs[0] - lhs[0] * rhs[2],
            lhs[0] * rhs[1] - lhs[1] * rhs[0]};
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
    particle.generation = ++nextGeneration_;
    if (particle.generation == 0U) {
        particle.generation = ++nextGeneration_;
    }
    particle.groupId = 0;
    particle.ageSec = 0.0F;
    particle.lifetimeSec = 0.0F;
    particle.baseBrightness = 0.20F + random01() * 0.32F;
    particle.brightness = particle.baseBrightness;
    particle.driftPhaseX = random01() * kTwoPi;
    particle.driftPhaseY = random01() * kTwoPi;
    particle.driftPhaseZ = random01() * kTwoPi;
    particle.driftSpeed = 0.18F + random01() * 0.42F;
    particle.driftAmplitude = 0.025F + random01() * 0.075F;
    particle.twinklePhase = random01() * kTwoPi;
    particle.ribbonPhase = particle.twinklePhase * 1.6180339F;
    // Three ambient depths: far dust, a mid mist veil and a sparse near-bokeh
    // layer. Each layer owns its own depth band so the idle scene has parallax
    // instead of one flat plane of dots.
    const float rolePick = particle.twinklePhase / kTwoPi;
    if (rolePick < 0.50F) {
        const float local = rolePick / 0.50F;
        particle.visualRole = ParticleVisualRole::AmbientDust;
        particle.baseBrightness = 0.30F + 0.30F * local;
        particle.sizeWorld = 0.0045F + 0.0040F * local;
        particle.ambientHome[2] = -0.95F + 0.55F * random01();
    } else if (rolePick < 0.85F) {
        const float local = (rolePick - 0.50F) / 0.35F;
        particle.visualRole = ParticleVisualRole::AmbientMist;
        particle.baseBrightness = 0.09F + 0.09F * local;
        particle.sizeWorld = 0.016F + 0.016F * local;
        particle.ambientHome[2] = -0.45F + 0.85F * random01();
    } else if (rolePick < 0.972F) {
        const float local = (rolePick - 0.85F) / 0.122F;
        particle.visualRole = ParticleVisualRole::AmbientBokeh;
        particle.baseBrightness = 0.20F + 0.16F * local;
        particle.sizeWorld = 0.040F + 0.032F * local;
        particle.ambientHome[2] = 0.30F + 0.65F * random01();
    } else {
        // Sparse bright stars: the top of the brightness hierarchy, drawn with a
        // four-point flare by both backends.
        const float local = (rolePick - 0.972F) / 0.028F;
        particle.visualRole = ParticleVisualRole::AmbientStar;
        particle.baseBrightness = 0.80F + 0.20F * local;
        particle.sizeWorld = 0.0090F + 0.0050F * local;
        particle.ambientHome[2] = -0.20F + 1.00F * random01();
    }
    particle.brightness = particle.baseBrightness;
    particle.hasSavedVelocity = false;
    particle.locallyActive = false;
}

void ParticleWorld::reset() {
    localField_.clear();
    randomState_ = initialSeed_;
    sceneTime_ = 0.0;
    accumulator_ = 0.0;
    nextGroupId_ = 0;
    frozen_ = false;
    handLost_ = false;
    freezeTone_ = 0.0F;
    handFade_ = 0.0F;
    prayerActive_ = false;
    prayerCompression_ = 0.0F;
    prayerAxis_ = {1.0F, 0.0F, 0.0F};
    vortex_ = {};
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
        if (localField_.active()) {
            localField_.clear(&particles_);
        }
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
        if (localField_.active()) {
            localField_.clear(&particles_);
        }
        for (Particle& particle : particles_) {
            particle.locallyActive = false;
        }
    }
}

void ParticleWorld::setHandFeedback(bool handLost) {
    handLost_ = handLost;
}

void ParticleWorld::applyCircleVortex(const cv::Vec3f& center, int direction, float strength) {
    const float clampedStrength = std::clamp(strength, 0.30F, 2.20F);
    vortex_.active = true;
    vortex_.center = center;
    vortex_.ageSec = 0.0F;
    // Two seconds, and the ring never shrinks below a preset-independent floor:
    // the gesture has to be readable even in the lightest look.
    vortex_.lifetimeSec = 2.00F;
    vortex_.direction = direction >= 0 ? 1 : -1;
    vortex_.rateRadPerSec = std::clamp(3.4F * clampedStrength, 1.4F, 6.2F);
    vortex_.ringRadius = 1.18F * clampedStrength * std::max(orbSizeScale_, 0.95F);
    // Trigger flash plus the dedicated ring: the flash lifts the whole frame for a
    // moment, the ring then carries the "something happened" cue for two seconds.
    circleFlash_ = 1.0F;
    spawnCircleRing(center, vortex_.ringRadius);
}

void ParticleWorld::spawnCircleRing(const cv::Vec3f& center, float radius) {
    Shockwave* slot = nullptr;
    for (Shockwave& shockwave : shockwaves_) {
        if (!shockwave.active) {
            slot = &shockwave;
            break;
        }
    }
    if (slot == nullptr) {
        slot = &*std::min_element(shockwaves_.begin(), shockwaves_.end(),
                                  [](const Shockwave& lhs, const Shockwave& rhs) {
                                      return lhs.ageSec / std::max(1.0e-3F, lhs.lifetimeSec) <
                                             rhs.ageSec / std::max(1.0e-3F, rhs.lifetimeSec);
                                  });
    }
    slot->active = true;
    slot->circle = true;
    slot->center = center;
    slot->ageSec = 0.0F;
    slot->lifetimeSec = 2.00F;
    slot->maxRadius = std::max(0.30F, radius);
    slot->strength = 1.30F;
}

void ParticleWorld::setPrayerState(bool active, float compression,
                                   const cv::Vec3f& leftAnchor,
                                   const cv::Vec3f& rightAnchor) {
    const float clampedCompression = std::clamp(compression, 0.0F, 1.0F);
    const cv::Vec3f midpoint = (leftAnchor + rightAnchor) * 0.5F;
    if (active && !prayerActive_) {
        prayerAxis_ = normalizedOr(rightAnchor - leftAnchor, {1.0F, 0.0F, 0.0F});
        prayerSpan_ = std::max(0.35F, length(rightAnchor - leftAnchor));
        prayerCompression_ = clampedCompression;
        prayerActive_ = !frozen_;
        if (prayerActive_) {
            // The bridge core charges up exactly like a held gather.
            startGather(midpoint);
            if (ball_.phase == BallPhase::Gathering) {
                ball_.center = midpoint;
            }
        }
        return;
    }
    if (!active && prayerActive_) {
        prayerActive_ = false;
        if (!frozen_ && ball_.phase == BallPhase::Gathering) {
            const float strength = 0.82F + 0.62F * prayerCompression_;
            explodeBall(ball_.center, {}, strength, 1.0F, prayerAxis_, 0.70F);
            spawnShockwave(ball_.center, std::clamp(strength, 0.75F, 1.35F));
        }
        prayerCompression_ = 0.0F;
        return;
    }
    if (!prayerActive_) {
        return;
    }
    prayerCompression_ = clampedCompression;
    prayerSpan_ = std::max(0.35F, length(rightAnchor - leftAnchor));
    if (ball_.phase == BallPhase::Gathering) {
        ball_.center = midpoint;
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
                    if (event.motion.valid) {
                        const cv::Point2f pixelDirection = event.motion.directionPxPerSec;
                        const float magnitude = std::sqrt(pixelDirection.x * pixelDirection.x +
                                                          pixelDirection.y * pixelDirection.y);
                        if (magnitude > 1.0F) {
                            pendingReleaseDirection_ = normalizedOr(
                                cv::Vec3f{pixelDirection.x / magnitude,
                                          -pixelDirection.y / magnitude, 0.16F},
                                pendingReleaseDirection_);
                        }
                    }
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
        particle.orbitAngle = random01() * kTwoPi;
        const float rolePick = random01();
        const bool ringMember = (i % 14) == 0;
        if (ringMember) {
            // Every 14th member sits on one flat, tight band: the charging ring.
            // Reusing gathered particles keeps both backends in sync for free.
            particle.visualRole = ParticleVisualRole::EnergyRing;
            particle.orbitRadius = 0.238F + 0.016F * random01();
            particle.orbitAngularSpeed = 0.80F + random01() * 0.24F;
            particle.orbitElevation = 0.0F;
            particle.baseBrightness = 0.90F + random01() * 0.10F;
        } else if (rolePick < 0.13F) {
            // Dense incandescent core so the gathered orb has a real centre.
            particle.visualRole = ParticleVisualRole::EnergyCore;
            particle.orbitRadius = 0.022F + 0.062F * std::cbrt(random01());
            particle.orbitAngularSpeed = 2.4F + random01() * 1.6F;
            particle.orbitElevation = std::asin(std::clamp(random01() * 1.25F - 0.625F,
                                                           -1.0F, 1.0F));
            particle.baseBrightness = 0.92F + random01() * 0.08F;
        } else if (rolePick < 0.53F) {
            // Cool shell keeps its distance from the warm core so overlap cannot
            // average the two hues into grey.
            particle.visualRole = ParticleVisualRole::EnergyShell;
            particle.orbitRadius = 0.118F + 0.155F * std::cbrt(random01());
            particle.orbitAngularSpeed = 1.4F + random01() * 1.5F;
            particle.orbitElevation = std::asin(std::clamp(random01() * 1.70F - 0.85F,
                                                           -1.0F, 1.0F));
            particle.baseBrightness = 0.44F + random01() * 0.18F;
        } else if (rolePick < 0.79F) {
            particle.visualRole = ParticleVisualRole::EnergyRibbon;
            particle.orbitRadius = 0.152F + 0.150F * random01();
            particle.orbitAngularSpeed = 2.6F + random01() * 1.2F;
            // Ribbons live on a few inclined bands instead of a uniform shell.
            particle.orbitElevation = (static_cast<int>(random01() * 4.0F) - 1.5F) * 0.22F;
            particle.baseBrightness = 0.60F + random01() * 0.16F;
        } else {
            // Outer halo: dim, wide and slow, it only reads once bloom is on.
            particle.visualRole = ParticleVisualRole::EnergyAura;
            particle.orbitRadius = 0.315F + 0.205F * random01();
            particle.orbitAngularSpeed = 0.75F + random01() * 0.70F;
            particle.orbitElevation = std::asin(std::clamp(random01() * 1.8F - 0.9F,
                                                           -1.0F, 1.0F));
            particle.baseBrightness = 0.16F + random01() * 0.14F;
        }
        particle.ribbonPhase = random01() * kTwoPi;
        particle.brightness = particle.baseBrightness;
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
        explodeBall(ball_.center, {}, scale,
                    release == GatherRelease::Dissipate ? 0.7F : 1.0F,
                    pendingReleaseDirection_,
                    release == GatherRelease::Dissipate ? 0.12F : 0.56F);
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
        // Vortex feel: the orbit angle breathes instead of advancing at a
        // constant rate, so trails wrap around the core instead of radiating.
        const float vortex = 0.4F + 0.6F * charge;
        particle.orbitAngle += particle.orbitAngularSpeed * (0.65F + 0.85F * charge) *
                               (1.0F + 0.20F * std::sin(ball_.ageSec * 3.1F + particle.ribbonPhase)) *
                               dt;
        const float radius = particle.orbitRadius * radiusScale * orbSizeScale_;
        const float cosElevation = std::cos(particle.orbitElevation);
        const float swirl = particle.ageSec * 2.4F + particle.ribbonPhase;
        const float lift = std::sin(swirl) * radius * 0.10F * vortex;
        const float curl = std::cos(swirl * 0.87F) * radius * 0.09F * vortex;
        cv::Vec3f offset{
            radius * cosElevation * std::cos(particle.orbitAngle) + curl * cosElevation,
            radius * std::sin(particle.orbitElevation) + lift,
            radius * cosElevation * std::sin(particle.orbitAngle) + curl * 0.55F,
        };
        if (prayerActive_) {
            // Stretch along the palm axis until the band reaches both palms and
            // squeeze across it, so the charge reads as one bright light bar with a
            // hot core instead of an orb that is easy to miss.
            const float along = offset.dot(prayerAxis_);
            const float nominalHalf = std::max(0.05F, 0.42F * orbSizeScale_);
            const float stretch =
                std::clamp(0.62F * prayerSpan_ / nominalHalf, 1.0F, 3.00F) *
                (1.0F - 0.15F * prayerCompression_);
            const float squeeze = 0.30F + 0.22F * (1.0F - prayerCompression_);
            offset = prayerAxis_ * (along * stretch) +
                     (offset - prayerAxis_ * along) * squeeze;
        }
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
        particle.brightness = particle.baseBrightness * (0.78F + 0.22F * charge);
        float roleSize = 0.90F;
        if (particle.visualRole == ParticleVisualRole::EnergyCore) {
            roleSize = 0.60F;
            particle.brightness = std::min(1.0F, particle.brightness * 1.12F);
        } else if (particle.visualRole == ParticleVisualRole::EnergyShell) {
            roleSize = 1.02F;
        } else if (particle.visualRole == ParticleVisualRole::EnergyRibbon) {
            roleSize = 0.88F;
        } else if (particle.visualRole == ParticleVisualRole::EnergyAura) {
            roleSize = 1.55F;
        } else if (particle.visualRole == ParticleVisualRole::EnergyRing) {
            roleSize = 0.92F;
            particle.brightness = std::min(1.0F, particle.brightness * 1.22F);
        }
        if (prayerActive_) {
            // The band has to be obvious on a black sky: charge whiteness climbs
            // fast and the core burns brighter than the rest of the band.
            float boost = 1.0F + 1.05F * prayerCompression_;
            if (particle.visualRole == ParticleVisualRole::EnergyCore) {
                boost *= 1.55F;
            }
            particle.brightness = std::min(1.0F, particle.brightness * boost);
        }
        particle.sizeWorld = (0.0060F + 0.0075F * particle.orbitRadius / 0.35F) *
                             roleSize * std::sqrt(orbSizeScale_);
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
        explodeBall(burstCenter, ball_.velocity * 0.32F, 1.0F, 1.0F,
                    normalizedOr(ball_.velocity, pendingLaunchDirection_), 0.68F);
        spawnShockwave(burstCenter, 1.15F);
    }
}

void ParticleWorld::explodeBall(const cv::Vec3f& center, const cv::Vec3f& inheritedVelocity,
                                float speedScale, float particleSizeScale,
                                const cv::Vec3f& preferredDirection,
                                float directionalStrength) {
    const cv::Vec3f preferred = normalizedOr(preferredDirection, {1.0F, 0.0F, 0.0F});
    cv::Vec3f side = normalizedOr(crossProduct(preferred, {0.0F, 1.0F, 0.0F}),
                                  {0.0F, 1.0F, 0.0F});
    for (int index : ball_.members) {
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        const cv::Vec3f radial = normalizedOr(particle.position - center, randomUnitVector());
        const cv::Vec3f random = randomUnitVector();
        const float family = random01();
        cv::Vec3f direction = radial;
        float speed = 1.0F;
        float lifetime = 2.6F;
        if (family < 0.20F) {
            // Small, fast embers carry the release direction and the longest
            // spark tails of the burst.
            direction = normalizedOr(preferred + random * 0.24F + radial * 0.12F, preferred);
            speed = (1.70F + random01() * 1.45F) * speedScale;
            particle.visualRole = ParticleVisualRole::Ember;
            particle.baseBrightness = 0.76F + random01() * 0.16F;
            particle.sizeWorld = (0.006F + random01() * 0.004F) * particleSizeScale;
            lifetime = 1.7F + random01() * 0.9F;
        } else if (family < 0.50F) {
            // Slow ink mist supplies volume and does not form a starburst.
            direction = normalizedOr(radial * 0.72F + random * 0.72F - preferred * 0.16F,
                                     radial);
            speed = (0.36F + random01() * 0.68F) * speedScale;
            particle.visualRole = ParticleVisualRole::InkPlume;
            particle.baseBrightness = 0.22F + random01() * 0.18F;
            particle.sizeWorld = (0.012F + random01() * 0.009F) * particleSizeScale;
            lifetime = 3.0F + random01() * 1.35F;
        } else {
            // Directional wings use curved, tangential bands instead of a
            // uniform radial fan. Sign follows the particle's side of the axis.
            const float sign = radial.dot(side) >= 0.0F ? 1.0F : -1.0F;
            const float crossGain = 0.62F + random01() * 0.32F;
            direction = normalizedOr(preferred * (0.42F + 0.38F * directionalStrength) +
                                         side * (sign * crossGain) + radial * 0.24F,
                                     preferred);
            speed = (0.85F + random01() * 1.25F) * speedScale;
            particle.visualRole = family < 0.78F
                                      ? ParticleVisualRole::EnergyRibbon
                                      : ParticleVisualRole::EnergyShell;
            particle.baseBrightness = 0.50F + random01() * 0.22F;
            particle.sizeWorld = (0.007F + random01() * 0.006F) * particleSizeScale;
            lifetime = 2.2F + random01() * 1.3F;
        }
        particle.velocity = inheritedVelocity +
                            direction * speed * (0.86F + 0.14F * directionalStrength);
        particle.state = ParticleState::Exploding;
        particle.groupId = 0;
        particle.ageSec = 0.0F;
        particle.lifetimeSec = lifetime;
        particle.brightness = particle.baseBrightness;
        particle.ribbonPhase = random01() * kTwoPi;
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
    if (particle.visualRole == ParticleVisualRole::InkPlume ||
        particle.visualRole == ParticleVisualRole::EnergyAura) {
        const float curl = particle.ageSec * 2.15F + particle.ribbonPhase;
        particle.velocity[0] += std::sin(curl) * 0.10F * dt;
        particle.velocity[2] += std::cos(curl * 0.83F) * 0.08F * dt;
    }
    particle.position += particle.velocity * dt;
    const float remaining = particle.lifetimeSec - particle.ageSec;
    const float fadeWindow = std::max(0.55F, particle.lifetimeSec * 0.58F);
    particle.brightness = particle.baseBrightness *
                          std::clamp(remaining / fadeWindow, 0.0F, 1.0F);
}

void ParticleWorld::updateAmbient(Particle& particle, float dt) {
    const float t = static_cast<float>(sceneTime_) * particle.driftSpeed;
    particle.position = {
        particle.ambientHome[0] + std::sin(t + particle.driftPhaseX) * particle.driftAmplitude,
        particle.ambientHome[1] + std::sin(t * 1.17F + particle.driftPhaseY) *
                                      particle.driftAmplitude * 0.72F,
        particle.ambientHome[2] + std::sin(t * 0.83F + particle.driftPhaseZ) *
                                      particle.driftAmplitude * 1.20F,
    };
    particle.velocity = {0.0F, 0.0F, 0.0F};
    float vortexBand = 0.0F;
    float vortexRemaining = 0.0F;
    if (vortex_.active) {
        vortexRemaining =
            1.0F - std::clamp(vortex_.ageSec / std::max(1.0e-3F, vortex_.lifetimeSec),
                              0.0F, 1.0F);
        const cv::Vec3f delta = particle.position - vortex_.center;
        const float planar = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1]);
        // The band sits exactly on the drawn ring radius, with a tolerance that
        // keeps a visible amount of stars on it in every density preset.
        const float bandWidth = std::max(0.70F, vortex_.ringRadius * 0.62F);
        vortexBand = std::clamp(1.0F - std::abs(planar - vortex_.ringRadius) / bandWidth,
                                0.0F, 1.0F);
        if (vortexBand > 0.0F && vortexRemaining > 0.0F) {
            const float angle = vortex_.rateRadPerSec * vortexRemaining * vortexBand *
                                static_cast<float>(vortex_.direction) * dt;
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            particle.position[0] = vortex_.center[0] + delta[0] * cosine - delta[1] * sine;
            particle.position[1] = vortex_.center[1] + delta[0] * sine + delta[1] * cosine;
            // Pull the band particles onto one radius so the swirl reads as a
            // drawn ring instead of a loose cloud.
            if (planar > 1.0e-4F) {
                const float pull = (vortex_.ringRadius - planar) *
                                   std::clamp(2.6F * vortexRemaining * dt, 0.0F, 0.45F);
                particle.position[0] += delta[0] / planar * pull;
                particle.position[1] += delta[1] / planar * pull;
            }
        }
    }
    const float twinkle = 0.72F + 0.28F * std::sin(
                                            static_cast<float>(sceneTime_) * 1.8F +
                                            particle.twinklePhase);
    particle.brightness = particle.baseBrightness * (0.62F + 0.38F * twinkle);
    if (vortexBand > 0.0F && vortexRemaining > 0.0F) {
        // The ring reads through the particles themselves: a hard brightness bump
        // plus bloom, so the star ring is unmistakable on a black sky.
        particle.brightness = std::min(1.0F, particle.brightness *
                                                 (1.0F + 3.20F * vortexBand * vortexRemaining));
    }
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
    slot->circle = false;
    slot->center = center;
    slot->ageSec = 0.0F;
    slot->lifetimeSec = 0.62F;
    slot->maxRadius = 1.08F * strength * orbSizeScale_;
    slot->strength = strength;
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
    if (vortex_.active) {
        vortex_.ageSec += dt;
        if (vortex_.ageSec >= vortex_.lifetimeSec) {
            vortex_.active = false;
        }
    }
    // The trigger flash is a short full-screen lift, independent of any preset.
    if (circleFlash_ > 0.0F) {
        circleFlash_ = std::max(0.0F, circleFlash_ - dt / 0.42F);
    }
}

void ParticleWorld::advance(double realDeltaSeconds) {
    const double clampedDelta = std::clamp(realDeltaSeconds, 0.0, 0.12);
    // Feedback envelopes keep running while frozen so "solidifying" and "hand
    // lost" both read without a single UI element.
    const float deltaSec = static_cast<float>(clampedDelta);
    if (frozen_) {
        freezeTone_ = std::min(1.0F, freezeTone_ + deltaSec / 0.30F);
    } else {
        freezeTone_ = std::max(0.0F, freezeTone_ - deltaSec / 0.22F);
    }
    if (handLost_) {
        handFade_ = std::min(1.0F, handFade_ + deltaSec / 0.45F);
    } else {
        handFade_ = std::max(0.0F, handFade_ - deltaSec / 0.80F);
    }
    if (frozen_) {
        accumulator_ = 0.0;
        return;
    }
    accumulator_ += clampedDelta;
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
    beginLocalFluidGrab(members, {}, members.empty()
                                         ? cv::Vec3f{}
                                         : particles_[static_cast<std::size_t>(members.front())].position);
}

void ParticleWorld::beginLocalFluidGrab(const std::vector<int>& coreMembers,
                                        const std::vector<int>& auraMembers,
                                        const cv::Vec3f& anchorWorld) {
    localField_.begin(particles_, activeCount_, coreMembers, auraMembers, anchorWorld);
}

void ParticleWorld::dragLocalGroup(const std::vector<int>& members,
                                   const std::vector<cv::Vec3f>& offsets,
                                   const cv::Vec3f& newAnchor, float dt) {
    (void)members;
    (void)offsets;
    localField_.drag(particles_, newAnchor, dt);
}

void ParticleWorld::parkLocalGroup(const std::vector<int>& members) {
    if (localField_.active()) {
        localField_.release(particles_, {}, 1.0F);
    }
    for (int index : members) {
        if (index < 0 || index >= activeCount_) {
            continue;
        }
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.hasSavedVelocity = false;
        particle.locallyActive = false;
    }
}

void ParticleWorld::throwLocalGroup(const std::vector<int>& members,
                                    const cv::Vec3f& velocity) {
    if (localField_.active()) {
        localField_.release(particles_, velocity, 1.0F);
    }
    for (int index : members) {
        if (index < 0 || index >= activeCount_) {
            continue;
        }
        Particle& particle = particles_[static_cast<std::size_t>(index)];
        particle.state = ParticleState::Exploding;
        if (!localField_.active() && length(particle.velocity) < 0.1F) {
            particle.velocity = velocity;
        }
        particle.savedVelocity = {};
        particle.hasSavedVelocity = false;
        particle.locallyActive = true;
        particle.ageSec = std::min(particle.ageSec, 0.4F);
        particle.lifetimeSec = std::max(particle.lifetimeSec, 2.8F);
        particle.baseBrightness = particle.visualRole == ParticleVisualRole::EnergyCore
                                      ? 0.88F
                                      : 0.62F;
        particle.brightness = particle.baseBrightness;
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
    // Release shockwaves own the transient impact envelope. Both backends read
    // this single value so the burst flash cannot drift between CPU and GPU.
    float pulse = 0.0F;
    for (const Shockwave& shockwave : shockwaves_) {
        if (!shockwave.active || shockwave.lifetimeSec <= 0.0F || shockwave.circle) {
            // The circle ring keeps its own envelope: it must not hold the burst
            // exposure lift up for its whole two second life.
            continue;
        }
        const float remaining = 1.0F - std::clamp(shockwave.ageSec / shockwave.lifetimeSec,
                                                  0.0F, 1.0F);
        pulse += shockwave.strength * remaining * remaining;
    }
    // Circle trigger: one short, preset-independent full-frame flash.
    pulse = std::max(pulse, 2.20F * circleFlash_);
    result.impactPulse = std::clamp(pulse, 0.0F, 1.0F);
    result.circleFlash = std::clamp(circleFlash_, 0.0F, 1.0F);
    result.freezeTone = std::clamp(freezeTone_, 0.0F, 1.0F);
    result.handFade = std::clamp(handFade_, 0.0F, 1.0F);
    result.frozen = frozen_;
    result.vortexActive = vortex_.active;
    result.prayerGlow = prayerActive_ ? (0.55F + 0.45F * prayerCompression_) : 0.0F;
    result.sceneTimeSec = sceneTime_;
    return result;
}

}  // namespace aether::particles
