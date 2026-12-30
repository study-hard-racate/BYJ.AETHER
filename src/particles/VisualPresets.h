#pragma once

#include "particles/VisualSettings.h"

#include <string_view>

namespace aether::particles {

// One-tap looks built from the existing VisualTuning fields. Interaction feel
// (fling), occlusion, grading switches, presentation and renderer backend are
// deliberately left untouched: a look must never change how gestures behave.
enum class VisualPreset {
    Nebula = 0,
    Ink = 1,
    Minimal = 2,
};

inline const char* visualPresetKey(VisualPreset preset) {
    switch (preset) {
        case VisualPreset::Ink: return "ink";
        case VisualPreset::Minimal: return "minimal";
        case VisualPreset::Nebula: default: return "nebula";
    }
}

inline VisualPreset visualPresetFromKey(const char* key) {
    if (key == nullptr) {
        return VisualPreset::Nebula;
    }
    const std::string_view value(key);
    if (value == "ink") {
        return VisualPreset::Ink;
    }
    if (value == "minimal") {
        return VisualPreset::Minimal;
    }
    return VisualPreset::Nebula;
}

// Nebula restores the shipped defaults exactly, so choosing it can never make
// the reference image worse than stage 4/5/6.
//
// Presets only shape the ambience (density, sprite size, trails, grading). The
// effect strength that carries the gestures (bloom, core glow, impact gain) keeps
// a floor in every preset: a light look must not make the bridge or the star ring
// disappear, which is exactly what users reported for 极简.
inline VisualTuning applyVisualPreset(VisualPreset preset, VisualTuning tuning) {
    const VisualTuning defaults;
    switch (preset) {
        case VisualPreset::Ink:
            tuning.densityScale = 0.70F;
            tuning.orbSizeScale = 0.88F;
            tuning.particleSizeScale = 0.95F;
            tuning.bloomStrength = 0.50F;
            tuning.trailStrength = 1.15F;
            tuning.cinematicStrength = 0.88F;
            tuning.coreGlow = 0.92F;
            tuning.impactStrength = 0.95F;
            tuning.nearBokehRadiusPx = 18.0F;
            break;
        case VisualPreset::Minimal:
            tuning.densityScale = 0.60F;
            tuning.orbSizeScale = 0.88F;
            tuning.particleSizeScale = 0.76F;
            tuning.bloomStrength = 0.42F;
            tuning.trailStrength = 0.60F;
            tuning.cinematicStrength = 0.28F;
            tuning.coreGlow = 0.92F;
            tuning.impactStrength = 0.95F;
            tuning.nearBokehRadiusPx = 10.0F;
            break;
        case VisualPreset::Nebula:
        default:
            tuning.densityScale = defaults.densityScale;
            tuning.orbSizeScale = defaults.orbSizeScale;
            tuning.particleSizeScale = defaults.particleSizeScale;
            tuning.bloomStrength = defaults.bloomStrength;
            tuning.trailStrength = defaults.trailStrength;
            tuning.cinematicStrength = defaults.cinematicStrength;
            tuning.coreGlow = defaults.coreGlow;
            tuning.impactStrength = defaults.impactStrength;
            tuning.nearBokehRadiusPx = defaults.nearBokehRadiusPx;
            break;
    }
    return sanitizeVisualTuning(tuning);
}

}  // namespace aether::particles
