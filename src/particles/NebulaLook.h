#pragma once

#include "particles/ParticleTypes.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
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
        case ParticleVisualRole::AmbientStar:
            // White-blue and clearly the brightest ambient layer: the flare drawn
            // around it by both backends needs a cool base to read as a star.
            style = {{1.00F, 0.96F, 0.90F}, brightness * 1.25F, 1.00F, 0.0F, 0.0F, false};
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
        case ParticleVisualRole::EnergyRing:
            // Charging band: colder and brighter than the shell so it reads as a
            // drawn ring instead of thicker haze.
            style = {{0.74F, 0.96F, 1.00F}, brightness * 0.86F, 0.72F, 0.050F, 1.60F, true};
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

constexpr float kGatherShellInnerRatio = 0.60F;

// State feedback shared by both backends. Both values are idle at 0 so the
// default live scene is bit-identical to before this feedback existed.
struct Feedback {
    float freezeTone = 0.0F;
    float handFade = 0.0F;
};

inline Rgb mixRgb(const Rgb& from, const Rgb& to, float amount) {
    const float t = std::clamp(amount, 0.0F, 1.0F);
    return {from.b + (to.b - from.b) * t, from.g + (to.g - from.g) * t,
            from.r + (to.r - from.r) * t};
}

// Frozen time cools the whole field toward ice and slightly grows/settles each
// sprite; a lost hand dims the field without touching layout. Applied after the
// role table so freezing keeps hue relationships intact.
inline void applyFeedback(RoleStyle& style, const Feedback& feedback) {
    if (feedback.freezeTone <= 0.0F && feedback.handFade <= 0.0F) {
        return;
    }
    constexpr Rgb kFrozenTint{0.86F, 0.74F, 0.62F};
    if (feedback.freezeTone > 0.0F) {
        const float tone = std::clamp(feedback.freezeTone, 0.0F, 1.0F);
        style.color = mixRgb(style.color, kFrozenTint, 0.45F * tone);
        style.energy *= 1.0F - 0.18F * tone;
        style.radiusScale *= 1.0F + 0.06F * tone;
        style.trailSeconds *= 1.0F - 0.55F * tone;
    }
    if (feedback.handFade > 0.0F) {
        style.energy *= 1.0F - 0.42F * std::clamp(feedback.handFade, 0.0F, 1.0F);
    }
}

struct GlowLayer {
    float radiusScale = 1.0F;
    float energy = 0.0F;
    Rgb color;
    // Fraction of the support radius left empty; used by the cold shell.
    float innerRatio = 0.0F;
};

// Nebula heartbeat at the gather centre: incandescent core, hollow cool shell
// and a wide haze that bleeds into bloom. The hollow shell cannot add cold
// light on top of the warm core.
constexpr GlowLayer kGatherGlow[] = {
    {0.86F, 0.30F, {0.34F, 0.70F, 1.00F}, 0.0F},
    {1.90F, 0.24F, {0.92F, 0.66F, 0.34F}, kGatherShellInnerRatio},
    {4.00F, 0.040F, {0.50F, 0.38F, 0.26F}, 0.0F},
};
constexpr std::size_t kGatherGlowCount = sizeof(kGatherGlow) / sizeof(kGatherGlow[0]);

// Ambient layers are size-capped identically on both backends so dust, mist and
// bokeh keep the same three-depth balance regardless of renderer.
constexpr float kAmbientBokehRadiusPx = 14.0F;
constexpr float kAmbientRadiusPx = 8.0F;
// radiusPx is the outer support radius, never a half-width or a Gaussian sigma.
// CPU and GPU both clamp to this minimum before rasterisation.
constexpr float kMinSpriteRadiusPx = 1.0F;
// Largest soft light the software sprite table can rasterise. Both backends
// clamp glow radii to it so a wide burst halo keeps the same footprint.
constexpr float kMaxSpriteRadiusPx = 128.0F;

// Same radial kernel on both backends. A hollow layer remaps its remaining
// radial interval to the solid kernel and eases in from the shared inner edge.
inline float spriteWeight(float normalizedRadius, float innerRatio) {
    if (normalizedRadius < 0.0F || normalizedRadius >= 1.0F) return 0.0F;
    float radial = normalizedRadius;
    float fadeIn = 1.0F;
    if (innerRatio > 0.0F) {
        if (normalizedRadius <= innerRatio || innerRatio >= 1.0F) return 0.0F;
        radial = (normalizedRadius - innerRatio) / (1.0F - innerRatio);
        const float t = std::min(1.0F, radial / 0.18F);
        fadeIn = t * t * (3.0F - 2.0F * t);
    }
    const float r2 = radial * radial;
    return std::exp(-4.15F * r2) * (1.0F - r2) * (1.0F - r2) * fadeIn;
}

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

// Circle-gesture ring: violet-cyan so it is instantly distinguishable from the
// warm release burst. Presets never dim it below the floor below.
constexpr Rgb kCircleRingCoreColor{0.96F, 0.66F, 0.68F};
constexpr Rgb kCircleRingHaloColor{0.84F, 0.42F, 0.58F};
constexpr float kCircleRingEnergy = 0.86F;
constexpr float kCircleRingGainFloor = 1.05F;

}  // namespace aether::particles::look
