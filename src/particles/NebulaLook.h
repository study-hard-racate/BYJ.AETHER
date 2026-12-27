#pragma once

#include "particles/ParticleTypes.h"

#include <opencv2/core.hpp>

#include <cstddef>

namespace aether::particles::look {

// Shared look tables for the CPU software renderer and the D3D11 renderer.
// Both backends turn the same role into the same colour, the same emission
// energy and the same pixel radius, so switching backend only changes the
// implementation of blending, not the art direction.

// One composite gain for both backends: identical emission weights land on a
// comparable final luminance after tone mapping.
constexpr float kCompositeGain = 1.75F;
// Global bloom multiplier. Kept in one place because the two backends express
// bloom differently (downsampled Gaussian pyramid vs. multi-radius taps).
constexpr float kBloomGain = 3.60F;

struct Rgb {
    float b = 0.0F;
    float g = 0.0F;
    float r = 0.0F;

    cv::Vec3f vec() const { return {b, g, r}; }
};

struct RoleStyle {
    Rgb color;
    // Peak emission weight at the sprite centre, before the composite gain.
    float energy = 0.0F;
    float radiusScale = 1.0F;
    float trailSeconds = 0.0F;
    // Trail curvature: high values read as orbiting ribbon/vortex tails.
    float trailCurve = 0.0F;
    // Ambient layers are drawn straight into the frame and never feed bloom.
    bool emissive = true;
};

inline RoleStyle roleStyle(ParticleVisualRole role, float brightness, float charge) {
    RoleStyle style;
    switch (role) {
        case ParticleVisualRole::AmbientDust:
            style = {{0.95F, 0.86F, 0.78F}, brightness * 0.88F, 1.00F, 0.0F, 0.0F, false};
            break;
        case ParticleVisualRole::AmbientMist:
            style = {{0.66F, 0.58F, 0.52F}, brightness * 0.46F, 1.00F, 0.0F, 0.0F, false};
            break;
        case ParticleVisualRole::AmbientBokeh:
            style = {{0.58F, 0.78F, 1.00F}, brightness * 0.46F, 1.00F, 0.0F, 0.0F, false};
            break;
        case ParticleVisualRole::EnergyCore:
            style = {{0.38F, 0.72F, 1.00F}, brightness * (0.58F + 0.28F * charge),
                     0.72F, 0.030F, 0.30F, true};
            break;
        case ParticleVisualRole::EnergyShell:
            style = {{0.95F, 0.74F, 0.44F}, brightness * 0.58F, 1.00F, 0.040F, 0.62F, true};
            break;
        case ParticleVisualRole::EnergyRibbon:
            style = {{0.88F, 0.62F, 0.55F}, brightness * 0.64F, 0.84F, 0.072F, 1.30F, true};
            break;
        case ParticleVisualRole::EnergyAura:
            style = {{0.62F, 0.46F, 0.36F}, brightness * 0.34F, 1.30F, 0.046F, 0.95F, true};
            break;
        case ParticleVisualRole::InkPlume:
            style = {{0.72F, 0.55F, 0.42F}, brightness * 0.42F, 1.18F, 0.058F, 0.90F, true};
            break;
        case ParticleVisualRole::Ember:
            style = {{0.22F, 0.48F, 1.00F}, brightness * 0.76F, 0.80F, 0.095F, 0.40F, true};
            break;
    }
    return style;
}

struct GlowLayer {
    float radiusScale = 1.0F;
    float energy = 0.0F;
    Rgb color;
};

// Nebula heartbeat at the gather centre: incandescent core, cool shell and a
// wide haze that bleeds into bloom. Radii are multiples of the orb core radius.
constexpr GlowLayer kGatherGlow[] = {
    {0.62F, 0.40F, {0.40F, 0.78F, 1.00F}},
    {1.90F, 0.24F, {0.92F, 0.66F, 0.34F}},
    {4.00F, 0.070F, {0.50F, 0.38F, 0.26F}},
};
constexpr std::size_t kGatherGlowCount = sizeof(kGatherGlow) / sizeof(kGatherGlow[0]);

// Ambient layers are size-capped identically on both backends so dust, mist and
// bokeh keep the same three-depth balance regardless of renderer.
constexpr float kAmbientBokehRadiusPx = 14.0F;
constexpr float kAmbientRadiusPx = 8.0F;

// Short burst flash at the release point.
constexpr GlowLayer kImpactGlow[] = {
    {1.00F, 0.95F, {0.62F, 0.88F, 1.00F}},
    {2.60F, 0.30F, {0.82F, 0.58F, 0.34F}},
};
constexpr std::size_t kImpactGlowCount = sizeof(kImpactGlow) / sizeof(kImpactGlow[0]);

// Shockwave is a soft double band: a cool bright rim plus a wide, dim halo.
constexpr Rgb kShockwaveCoreColor{0.96F, 0.82F, 0.72F};
constexpr Rgb kShockwaveHaloColor{0.80F, 0.62F, 0.52F};
constexpr float kShockwaveCoreEnergy = 0.55F;
constexpr float kShockwaveHaloEnergy = 0.26F;

}  // namespace aether::particles::look
