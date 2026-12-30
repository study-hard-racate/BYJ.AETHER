#pragma once

#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/LocalGrabField.h"
#include "particles/ParticleTypes.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace aether::particles {

class ParticleWorld {
public:
    explicit ParticleWorld(int capacity = 5000, std::uint32_t seed = 0xA37E2026U);

    void reset();
    void setCamera(const Camera3D& camera) { camera_ = camera; }
    void setPalmTargetWorld(const cv::Vec3f& target, bool active);
    void setDensityScale(float scale);
    void setOrbSizeScale(float scale);
    void setFlingSensitivity(float sensitivity);

    float densityScale() const { return densityScale_; }
    float orbSizeScale() const { return orbSizeScale_; }
    float flingSensitivity() const { return flingSensitivity_; }
    int activeParticleCount() const { return activeCount_; }

    void handleGestureEvents(const std::vector<gesture::GestureEvent>& events,
                             const gesture::GestureSnapshot& gesture);
    void setFrozen(bool frozen);
    bool frozen() const { return frozen_; }
    // Drives the particle-side "the light lets go" hint; no UI element is added.
    void setHandFeedback(bool handLost);
    // Two-palm bridge: particles charge between the palms, compress along the
    // palm axis while held, and burst apart on separation.
    void setPrayerState(bool active, float compression, const cv::Vec3f& leftAnchor,
                        const cv::Vec3f& rightAnchor);
    // Circle gesture: twists ambient stars into a decaying vortex ring.
    void applyCircleVortex(const cv::Vec3f& center, int direction, float strength);

    void advance(double realDeltaSeconds);
    void stepFixed(float dt = 1.0F / 60.0F);

    void beginLocalDrag(const std::vector<int>& members);
    void beginLocalFluidGrab(const std::vector<int>& coreMembers,
                             const std::vector<int>& auraMembers,
                             const cv::Vec3f& anchorWorld);
    void dragLocalGroup(const std::vector<int>& members,
                        const std::vector<cv::Vec3f>& offsets,
                        const cv::Vec3f& newAnchor, float dt);
    void parkLocalGroup(const std::vector<int>& members);
    void throwLocalGroup(const std::vector<int>& members, const cv::Vec3f& velocity);
    void updateLocalSelection(float dt);
    int locallyActiveCount() const;
    LocalGrabField::Snapshot localGrabSnapshot() const { return localField_.snapshot(); }

    const std::vector<Particle>& particles() const { return particles_; }
    const std::vector<Shockwave>& shockwaves() const { return shockwaves_; }
    const BallGroup& ball() const { return ball_; }
    ParticleWorldStats stats() const;
    float fixedStepSeconds() const { return fixedStep_; }
    const Camera3D& camera() const { return camera_; }

private:
    float random01();
    cv::Vec3f randomUnitVector();
    void initializeParticle(Particle& particle, bool randomizeHome);
    void updateAmbient(Particle& particle, float dt);
    void startGather(const cv::Vec3f& target);
    void releaseBall(GatherRelease release, const cv::Vec3f& launchDirection, float strength);
    void updateGathering(float dt);
    void updateLaunched(float dt);
    void updateExploding(Particle& particle, float dt);
    void explodeBall(const cv::Vec3f& center, const cv::Vec3f& inheritedVelocity,
                     float speedScale, float particleSizeScale,
                     const cv::Vec3f& preferredDirection = {1.0F, 0.0F, 0.0F},
                     float directionalStrength = 0.55F);
    void spawnShockwave(const cv::Vec3f& center, float strength);
    // Dedicated circle-gesture ring: long lived, thick and preset independent.
    void spawnCircleRing(const cv::Vec3f& center, float radius);

    Camera3D camera_;
    std::vector<Particle> particles_;
    std::vector<Shockwave> shockwaves_;
    BallGroup ball_;
    int activeCount_ = 0;
    int gatherCount_ = 1600;
    float densityScale_ = 1.0F;
    float orbSizeScale_ = 1.0F;
    float flingSensitivity_ = 1.0F;
    std::uint32_t randomState_ = 0xA37E2026U;
    const std::uint32_t initialSeed_ = 0xA37E2026U;
    double sceneTime_ = 0.0;
    double accumulator_ = 0.0;
    float fixedStep_ = 1.0F / 60.0F;
    int nextGroupId_ = 0;
    std::uint32_t nextGeneration_ = 0;
    LocalGrabField localField_;
    bool frozen_ = false;
    bool handLost_ = false;
    float freezeTone_ = 0.0F;
    float handFade_ = 0.0F;
    bool prayerActive_ = false;
    float prayerCompression_ = 0.0F;
    cv::Vec3f prayerAxis_{1.0F, 0.0F, 0.0F};
    // Distance between the two palms while bridging: the light band is stretched to
    // reach them instead of sitting as a small orb in the middle.
    float prayerSpan_ = 1.10F;
    CircleVortex vortex_;
    // Full-screen flash envelope fired by the circle gesture (0..1, decays fast).
    float circleFlash_ = 0.0F;
    bool palmTargetActive_ = false;
    cv::Vec3f palmTargetWorld_{};
    cv::Vec3f pendingLaunchDirection_{1.0F, 0.0F, 0.0F};
    cv::Vec3f pendingReleaseDirection_{0.84F, 0.25F, 0.18F};
    float pendingLaunchStrength_ = 1.0F;
};

}  // namespace aether::particles
