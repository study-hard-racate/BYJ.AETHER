#pragma once

#include "particles/ParticleTypes.h"

#include <cstdint>
#include <vector>

namespace aether::particles {

// Owns the transient handles used while a frozen particle cloud is held.
// ParticleWorld remains the owner of the particle pool; this class only writes
// positions and velocities for handles whose index and generation still match.
class LocalGrabField {
public:
    struct Tuning {
        float coreRadiusPx = 72.0F;
        float auraRadiusPx = 190.0F;
        int maxCoreHandles = 160;
        int maxAuraHandles = 420;
        float anchorStiffness = 34.0F;
        float anchorDamping = 9.0F;
        float handleStiffness = 90.0F;
        float stretchGain = 0.55F;
        float maxStretch = 1.8F;
        float swirlStrength = 0.35F;
        float fluidStrength = 0.60F;
        float releaseVelocityCarry = 0.65F;
        float lossHold = 0.12F;
    };

    struct Snapshot {
        bool active = false;
        int coreHandles = 0;
        int auraHandles = 0;
        float stretch = 1.0F;
        cv::Vec3f anchor{};
        cv::Vec3f anchorVelocity{};
    };

    LocalGrabField() = default;
    explicit LocalGrabField(Tuning tuning) : tuning_(tuning) {}

    // Marks the selected particles and snapshots their original velocity.
    // Handles with stale indices or non-finite positions are ignored.
    void begin(std::vector<Particle>& particles, int activeCount,
               const std::vector<int>& coreMembers,
               const std::vector<int>& auraMembers,
               const cv::Vec3f& anchorWorld);

    // Advances the anchor lag, elastic handles and restrained swirl by dt.
    void drag(std::vector<Particle>& particles, const cv::Vec3f& targetAnchor,
              float dt);

    // Releases at current display positions. inheritedVelocity is used for a
    // fast local throw; carryScale controls how much handle motion survives.
    void release(std::vector<Particle>& particles,
                 const cv::Vec3f& inheritedVelocity = {},
                 float carryScale = 1.0F);

    // Cancels handles and clears selection flags. Positions are preserved so a
    // group cancellation or density change can never teleport visible smoke.
    void clear(std::vector<Particle>* particles = nullptr);

    bool active() const { return !handles_.empty(); }
    const Tuning& tuning() const { return tuning_; }
    Tuning& tuning() { return tuning_; }
    Snapshot snapshot() const;
    int activeHandleCount() const { return static_cast<int>(handles_.size()); }

private:
    struct Handle {
        int index = -1;
        std::uint32_t generation = 0;
        bool aura = false;
        float follow = 1.0F;
        float phase = 0.0F;
        cv::Vec3f initialPosition{};
        cv::Vec3f restOffset{};
        cv::Vec3f position{};
        cv::Vec3f velocity{};
    };

    static bool validHandle(const Handle& handle, const std::vector<Particle>& particles,
                            int activeCount);
    static bool finite(const cv::Vec3f& value);
    static float length(const cv::Vec3f& value);
    void addHandle(std::vector<Particle>& particles, int activeCount, int index,
                   bool aura, float follow);
    void integrate(std::vector<Particle>& particles, float dt);

    Tuning tuning_;
    std::vector<Handle> handles_;
    cv::Vec3f initialAnchor_{};
    cv::Vec3f anchor_{};
    cv::Vec3f anchorVelocity_{};
    cv::Vec3f targetAnchor_{};
    float displayStretch_ = 1.0F;
};

}  // namespace aether::particles
