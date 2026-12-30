#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace aether::particles {

enum class ParticleState : std::uint8_t {
    Ambient,
    Gathered,
    Launched,
    Exploding,
};

enum class BallPhase : std::uint8_t {
    Inactive,
    Gathering,
    Launched,
};

enum class GatherRelease : std::uint8_t {
    Explode,
    Launch,
    Dissipate,
};

enum class ParticleVisualRole : std::uint8_t {
    // Ambient stage is split into three camera depths so the idle scene reads
    // as a nebula volume instead of a flat sprinkle of dots.
    AmbientDust,   // far, small, cool and numerous
    AmbientMist,   // mid, wide and very dim haze
    AmbientBokeh,  // near, large warm light spots
    // Sparse bright stars: white-blue, slightly larger, drawn with a four-point
    // flare on both backends so the sky has a clear brightness hierarchy.
    AmbientStar,
    EnergyCore,
    EnergyShell,
    EnergyRibbon,
    EnergyAura,
    // Tight bright band that forms while the orb charges. Drawn from gathered
    // particles so both backends get the charging ring for free.
    EnergyRing,
    InkPlume,
    Ember,
};

struct Particle {
    cv::Vec3f position{};
    cv::Vec3f velocity{};
    cv::Vec3f savedVelocity{};
    cv::Vec3f ambientHome{};
    cv::Vec3f launchOffset{};

    ParticleState state = ParticleState::Ambient;
    ParticleVisualRole visualRole = ParticleVisualRole::AmbientDust;
    int groupId = 0;
    std::uint32_t generation = 0;
    float ageSec = 0.0F;
    float lifetimeSec = 0.0F;
    float brightness = 0.6F;
    float baseBrightness = 0.35F;
    float sizeWorld = 0.012F;

    float driftPhaseX = 0.0F;
    float driftPhaseY = 0.0F;
    float driftPhaseZ = 0.0F;
    float driftSpeed = 0.3F;
    float driftAmplitude = 0.03F;

    float orbitRadius = 0.2F;
    float orbitAngle = 0.0F;
    float orbitAngularSpeed = 1.0F;
    float orbitElevation = 0.0F;
    float twinklePhase = 0.0F;
    float ribbonPhase = 0.0F;
    bool hasSavedVelocity = false;
    bool locallyActive = false;
};

struct Shockwave {
    bool active = false;
    cv::Vec3f center{};
    float ageSec = 0.0F;
    float lifetimeSec = 0.5F;
    float maxRadius = 0.9F;
    // Normalised release power; feeds the transient bloom/exposure pulse.
    float strength = 1.0F;
    // Circle-gesture ring: long lived, thick and bright on its own, so the star
    // ring stays visible even in a low-bloom preset.
    bool circle = false;
};

// Rotary field spawned by the circle gesture: a ring of the ambient star field
// twists around the traced centre while it decays. Positional, so it needs no
// extra velocity state and stays identical on both backends.
struct CircleVortex {
    bool active = false;
    cv::Vec3f center{};
    float rateRadPerSec = 2.6F;
    float lifetimeSec = 0.95F;
    float ageSec = 0.0F;
    int direction = 1;
    // World radius the stars are pulled onto; matches the drawn circle ring so the
    // band and the ring read as one object.
    float ringRadius = 0.78F;
};

struct BallGroup {
    BallPhase phase = BallPhase::Inactive;
    int groupId = 0;
    cv::Vec3f center{};
    cv::Vec3f velocity{};
    float ageSec = 0.0F;
    float flightDurationSec = 0.65F;
    std::vector<int> members;
};

struct ParticleWorldStats {
    int ambientCount = 0;
    int gatheredCount = 0;
    int launchedCount = 0;
    int explodingCount = 0;
    float charge = 0.0F;
    // Decaying 0..1 impact envelope shared by both renderers so the burst
    // brightens bloom and exposure for a few frames after a release.
    float impactPulse = 0.0F;
    // 0 = live scene, 1 = fully solidified: charged by the freeze hold and read
    // by both renderers to cool and still the emission.
    float freezeTone = 0.0F;
    // 0 = tracked hand present, 1 = hand lost for a while. Fades the field so
    // losing a hand reads as the light letting go instead of a status banner.
    float handFade = 0.0F;
    bool frozen = false;
    bool vortexActive = false;
    // 0..1 bloom boost while the two-palm bridge charges; both backends add it to
    // their bloom gain so the bridge pulses visibly.
    float prayerGlow = 0.0F;
    // 0..1 flash envelope of the circle gesture trigger (decays in ~0.42 s).
    float circleFlash = 0.0F;
    double sceneTimeSec = 0.0;
};

}  // namespace aether::particles
