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
        // Three depth layers of stars, separated in brightness, size and colour
        // temperature: far cool-blue dust, neutral-white mid stars, and sparse
        // large near stars in a warm-violet tint with a cross flare and halo.
        case ParticleVisualRole::AmbientDust:
            style = {{1.00F, 0.88F, 0.66F}, brightness * 0.55F, 1.00F, 0.0F, 0.0F, false};
            break;
        case ParticleVisualRole::AmbientMist:
            style = {{0.96F, 0.96F, 0.96F}, brightness * 0.85F, 1.00F, 0.0F, 0.0F, false};
            break;
        case ParticleVisualRole::AmbientBokeh:
            style = {{0.82F, 0.86F, 1.00F}, brightness * 1.15F, 1.00F, 0.0F, 0.0F, false};
            break;
        case ParticleVisualRole::AmbientStar:
            // Brightest near-layer star: the cross flare drawn around it by both
            // backends needs a warm-white base to read against the cool far sky.
            style = {{0.88F, 0.92F, 1.00F}, brightness * 1.35F, 1.00F, 0.0F, 0.0F, false};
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

// Pure-black sky depth cue. In the star-sky mode the camera display frame is
// literally black, so a faint analytic deep-space field (tilted galactic band,
// two offset nebula lobes, broad central haze and a frame-fixed vignette) gives
// the star field a volume to sit in instead of a flat void. Values are linear
// display units, capped near 0.10 so the backdrop still reads as black and is
// applied only where the camera sample is exactly black. Both backends mirror
// the same constants and formula.
constexpr float kSkyParallax = 0.18F;
constexpr float kSkyBandCos = 0.9396926F;
constexpr float kSkyBandSin = -0.3420201F;
constexpr float kSkyBandAcrossFalloff = 3.20F;
constexpr float kSkyBandAlongFalloff = 0.42F;
constexpr Rgb kSkyBandColor{0.020F, 0.013F, 0.028F};
constexpr float kSkyVignetteStart = 0.55F;
constexpr float kSkyVignetteEnd = 1.50F;
constexpr float kSkyVignetteDepth = 0.80F;

struct SkyLobe {
    float centerX = 0.0F;
    float centerY = 0.0F;
    float radiusX = 1.0F;
    float radiusY = 1.0F;
    Rgb color;
};

constexpr SkyLobe kSkyLobes[] = {
    {-0.72F, -0.34F, 0.95F, 0.68F, {0.052F, 0.028F, 0.040F}},
    {0.62F, 0.22F, 0.80F, 0.58F, {0.018F, 0.022F, 0.042F}},
    {0.04F, -0.06F, 1.30F, 1.00F, {0.010F, 0.008F, 0.014F}},
};
constexpr std::size_t kSkyLobeCount = sizeof(kSkyLobes) / sizeof(kSkyLobes[0]);

// Wide, low-contrast violet-to-cyan dust veil that sits behind the far star
// layer. Blue stays the dominant channel across the whole gradient, and only
// R and G trade places, so the two hues never neutralise into flat grey. The
// envelope is broad and gentle, and the frame vignette still fades it to black
// at the edges so stars remain readable on top.
constexpr float kDustAcrossFalloff = 0.55F;
constexpr float kDustAlongFalloff = 0.10F;
constexpr float kDustGradientHalf = 1.55F;
constexpr Rgb kDustViolet{0.033F, 0.006F, 0.026F};  // BGR: blue-led violet
constexpr Rgb kDustCyan{0.028F, 0.028F, 0.004F};    // BGR: blue-led cyan

inline float skySmoothStep(float edge0, float edge1, float value) {
    const float t = std::clamp((value - edge0) / (edge1 - edge0), 0.0F, 1.0F);
    return t * t * (3.0F - 2.0F * t);
}

inline float skyVignetteFromRadius2(float radiusSquared) {
    const float radius = std::sqrt(radiusSquared);
    return 1.0F - kSkyVignetteDepth *
                      skySmoothStep(kSkyVignetteStart, kSkyVignetteEnd, radius);
}

inline float skyVignette(float x0, float y0) {
    return skyVignetteFromRadius2(x0 * x0 + y0 * y0);
}

// Violet-to-cyan dust veil in the rotated band frame (bu, bv). Blue stays the
// dominant channel across the gradient; only R and G exchange weight, so the
// band never collapses into neutral grey.
inline Rgb skyDustRgb(float bu, float bv) {
    const float envelope = std::exp(-kDustAcrossFalloff * bv * bv) *
                           std::exp(-kDustAlongFalloff * bu * bu);
    const float dustMix = skySmoothStep(-kDustGradientHalf, kDustGradientHalf, bu);
    const Rgb hue = mixRgb(kDustViolet, kDustCyan, dustMix);
    return {hue.b * envelope, hue.g * envelope, hue.r * envelope};
}

// u, v in [0, 1] with v increasing downward; aspect = width / height.
// shiftX / shiftY are in the same aspect-corrected centred units as x0 / y0.
inline Rgb skyDepthRgb(float u, float v, float aspect, float shiftX, float shiftY) {
    const float x0 = (u * 2.0F - 1.0F) * aspect;
    const float y0 = v * 2.0F - 1.0F;
    const float sx = x0 - shiftX;
    const float sy = y0 - shiftY;
    const float bu = kSkyBandCos * sx - kSkyBandSin * sy;
    const float bv = kSkyBandSin * sx + kSkyBandCos * sy;
    const float band = std::exp(-kSkyBandAcrossFalloff * bv * bv) *
                       std::exp(-kSkyBandAlongFalloff * bu * bu);
    Rgb sky{kSkyBandColor.b * band, kSkyBandColor.g * band, kSkyBandColor.r * band};
    for (const SkyLobe& lobe : kSkyLobes) {
        const float dx = (sx - lobe.centerX) / lobe.radiusX;
        const float dy = (sy - lobe.centerY) / lobe.radiusY;
        const float weight = std::exp(-(dx * dx + dy * dy));
        sky.b += lobe.color.b * weight;
        sky.g += lobe.color.g * weight;
        sky.r += lobe.color.r * weight;
    }
    const Rgb dust = skyDustRgb(bu, bv);
    sky.b += dust.b;
    sky.g += dust.g;
    sky.r += dust.r;
    const float vignette = skyVignette(x0, y0);
    sky.b *= vignette;
    sky.g *= vignette;
    sky.r *= vignette;
    return sky;
}

// Atmospheric perspective for ambient particles only: distant layers recede
// into cooler, dimmer starlight while near layers keep their hue and presence.
// Interactive energy particles never pass through this curve.
inline void applyAmbientDepth(Rgb& color, float& energy, float rotatedZ) {
    const float near = std::clamp((rotatedZ + 0.95F) / 1.90F, 0.0F, 1.0F);
    constexpr Rgb kFarCool{1.00F, 0.88F, 0.64F};
    color = mixRgb(kFarCool, color, 0.66F + 0.34F * near);
    energy *= 0.86F + 0.24F * near;
}

// Depth cue for interactive (gathered / launched / exploding) particles: near
// particles grow and brighten, far particles shrink and dim. Centred so that
// rotatedZ = 0 (the palm / burst plane) is neutral, keeping the gathered core
// warm and unblown. Applied by both backends to non-ambient states only.
constexpr float kEnergyDepthHalfRange = 0.90F;
constexpr float kEnergyNearSize = 1.22F;
constexpr float kEnergyFarSize = 0.78F;
constexpr float kEnergyNearBright = 1.30F;
constexpr float kEnergyFarBright = 0.72F;

inline void applyEnergyDepth(float rotatedZ, float& radiusScale, float& energyScale) {
    const float near = std::clamp((rotatedZ + kEnergyDepthHalfRange) /
                                      (2.0F * kEnergyDepthHalfRange),
                                  0.0F, 1.0F);
    radiusScale *= kEnergyFarSize + (kEnergyNearSize - kEnergyFarSize) * near;
    energyScale *= kEnergyFarBright + (kEnergyNearBright - kEnergyFarBright) * near;
}

// Damped parallax shared by both backends. The offset is expressed as a
// fraction of the viewport: each star layer multiplies it by its depth weight
// so near stars drift faster than far ones, opposite to the hand/view motion.
// A first-order low-pass with asymmetric rise/return time constants gives a
// smooth, monotonic settle with no jitter or overshoot when the hand stops.
struct ParallaxState {
    float x = 0.0F;
    float y = 0.0F;
    cv::Vec3f lastPalm{0.0F, 0.0F, 0.0F};
    bool hasPalm = false;
};

constexpr float kParallaxMaxOffset = 0.014F;      // ~18 px at 1280 wide
constexpr float kParallaxFarWeight = 0.20F;
constexpr float kParallaxMidWeight = 0.52F;
constexpr float kParallaxNearWeight = 1.00F;
constexpr float kParallaxHandGain = 0.55F;        // world/s -> normalized
constexpr float kParallaxViewGain = 0.55F;        // yaw/pitch -> normalized
constexpr float kParallaxFreezeViewGain = 1.00F;  // freeze orbit follows more
constexpr float kParallaxFollowTau = 0.18F;       // smooth drift onset
constexpr float kParallaxReturnTau = 0.55F;       // slow settle when still

inline float parallaxLayerWeight(ParticleVisualRole role) {
    switch (role) {
        case ParticleVisualRole::AmbientDust:
            return kParallaxFarWeight;
        case ParticleVisualRole::AmbientMist:
            return kParallaxMidWeight;
        case ParticleVisualRole::AmbientBokeh:
        case ParticleVisualRole::AmbientStar:
            return kParallaxNearWeight;
        default:
            return 0.0F;
    }
}

// handVelX/Y are world velocities; viewYaw/viewPitch are camera orbit angles
// in radians. frozen boosts the view term so pinch-drag orbit reads more
// clearly. A single first-order low-pass with asymmetric rise/return constants
// gives a smooth, monotonic settle with no jitter or overshoot when the hand
// stops. One caller per frame (ParticleWorld::advance) keeps both backends
// sampling the exact same state.
inline void updateParallax(ParallaxState& state, float dt,
                           float handVelX, float handVelY,
                           float viewYaw, float viewPitch, bool frozen) {
    const float clampedDt = std::clamp(dt, 0.0F, 0.10F);
    const float viewGain = frozen ? kParallaxFreezeViewGain : kParallaxViewGain;
    // Reverse drift: layers move opposite to the hand/view motion.
    float targetX = -(handVelX * kParallaxHandGain + viewYaw * viewGain);
    float targetY = -(handVelY * kParallaxHandGain + viewPitch * viewGain);
    const float magnitude = std::sqrt(targetX * targetX + targetY * targetY);
    if (magnitude > 1.0F) {
        targetX /= magnitude;
        targetY /= magnitude;
    }
    const float targetMag = std::min(1.0F, magnitude);
    const float stateMag = std::sqrt(state.x * state.x + state.y * state.y);
    // Return uses the slower time constant once the target magnitude recedes,
    // so releasing the hand eases back gently instead of snapping.
    const float tau = targetMag >= stateMag ? kParallaxFollowTau : kParallaxReturnTau;
    const float alpha = 1.0F - std::exp(-clampedDt / tau);
    state.x += (targetX - state.x) * alpha;
    state.y += (targetY - state.y) * alpha;
}

// Slow breathing for ambient stars: every star uses its own random twinklePhase
// at a small amplitude so the sky feels alive without strobing. Far and mid
// layers shimmer slowly; near stars breathe even more gently and add a very slow
// positional sway. All rates are in radians/second of scene time.
constexpr float kTwinkleAmplitude = 0.10F;
constexpr float kTwinkleFarRate = 0.55F;
constexpr float kTwinkleMidRate = 0.42F;
constexpr float kTwinkleNearRate = 0.30F;
constexpr float kNearDriftRate = 0.22F;
constexpr float kNearDriftAmplitude = 0.035F;

inline float ambientTwinkleRate(ParticleVisualRole role) {
    switch (role) {
        case ParticleVisualRole::AmbientDust:
            return kTwinkleFarRate;
        case ParticleVisualRole::AmbientMist:
            return kTwinkleMidRate;
        case ParticleVisualRole::AmbientBokeh:
        case ParticleVisualRole::AmbientStar:
            return kTwinkleNearRate;
        default:
            return kTwinkleMidRate;
    }
}

inline float ambientBreath(float sceneTimeSec, float twinklePhase,
                           ParticleVisualRole role) {
    return 1.0F + kTwinkleAmplitude *
                      std::sin(sceneTimeSec * ambientTwinkleRate(role) + twinklePhase);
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

// Ambient layers are size-capped identically on both backends so far, mid and
// near stars keep the same three-depth balance regardless of renderer.
constexpr float kAmbientBokehRadiusPx = 14.0F;
constexpr float kAmbientRadiusPx = 8.0F;
constexpr float kFarAmbientRadiusPx = 2.6F;
constexpr float kMidAmbientRadiusPx = 5.0F;

inline float ambientRadiusLimit(ParticleVisualRole role, float bokehLimit) {
    switch (role) {
        case ParticleVisualRole::AmbientDust:
            return kFarAmbientRadiusPx;
        case ParticleVisualRole::AmbientMist:
            return kMidAmbientRadiusPx;
        case ParticleVisualRole::AmbientBokeh:
            return bokehLimit;
        default:
            return kAmbientRadiusPx;
    }
}

// Cross flare and soft halo shared by both backends for the sparse near stars.
// Three dots per ray shrink outward so the sparkle reads as a cross, not dots.
constexpr float kNearStarRayDistance[3] = {1.25F, 1.95F, 2.70F};
constexpr float kNearStarRayRadius[3] = {0.30F, 0.20F, 0.12F};
constexpr float kNearStarRayEnergy[3] = {0.34F, 0.18F, 0.09F};
constexpr float kNearStarHaloRadiusScale = 1.90F;
constexpr float kNearStarHaloEnergy = 0.07F;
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

// Expanding shockwaves have a shallow 3D shell: the bright core rim leads
// slightly toward the camera while the wide halo trails behind. The split grows
// with the wave radius so the burst reads as pushing outward in depth instead
// of a flat circle. Kept small to preserve CPU/GPU parity and ring count.
constexpr float kShockwaveDepthSpread = 0.14F;
inline float shockwaveShellOffset(float progress, float worldRadius) {
    return kShockwaveDepthSpread * worldRadius * progress;
}

}  // namespace aether::particles::look
