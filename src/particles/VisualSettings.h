#pragma once

#include <algorithm>
#include <cmath>

namespace aether::particles {

enum class RendererBackendChoice {
    Auto,
    Gpu,
    Cpu,
};

// Shared by the control panel, the simulation and the software renderer.
// The defaults were tuned against the built-in 1280x720 camera image so the
// camera stays readable while the energy orb remains the visual focus.
struct VisualTuning {
    float densityScale = 0.82F;       // 1.0 = 5000 simulated particles
    float orbSizeScale = 0.94F;       // gathered / launched orb radius
    float particleSizeScale = 0.82F;  // projected sprite radius
    float flingSensitivity = 1.00F;   // release / throw gesture sensitivity
    float bloomStrength = 0.62F;      // software bloom amount
    float trailStrength = 0.90F;      // softened velocity trail amount
    // Nebula energy pass. Both backends read the same values.
    float coreGlow = 1.00F;           // gathered core / shell halo gain
    float impactStrength = 1.00F;     // shockwave band and burst flash gain
    // Near-bokeh support-radius ceiling before particleSizeScale is applied.
    // 14 px preserves the stage-4 default image exactly.
    float nearBokehRadiusPx = 14.00F;
    bool occlusionEnabled = true;
    // Display-copy grading. These values never feed back into gesture
    // detection or the raw camera buffer used by inference.
    bool videoEnhancementEnabled = true;
    float videoEnhancementStrength = 0.85F;
    float cinematicStrength = 0.55F;
    // Presentation default; H still recalls the tuning panel explicitly.
    bool immersivePresentation = true;
    // Pure star sky: the camera image is replaced by black so the scene is only
    // stars and particles. Detection still runs on the real frame.
    bool pureBlackBackground = true;
    RendererBackendChoice rendererBackend = RendererBackendChoice::Auto;
};

// Panel, config reload and IPC all funnel user-supplied floats into the render
// loop. A NaN or infinite value there poisons every derived radius and radius
// clamp for the rest of the session, so sanitize once at the boundary.
inline float sanitizeTuningValue(float value, float fallback, float low, float high) {
    if (!std::isfinite(value)) {
        return fallback;
    }
    return std::clamp(value, low, high);
}

inline VisualTuning sanitizeVisualTuning(VisualTuning tuning) {
    const VisualTuning defaults;
    tuning.densityScale = sanitizeTuningValue(tuning.densityScale,
                                              defaults.densityScale, 0.05F, 2.00F);
    tuning.orbSizeScale = sanitizeTuningValue(tuning.orbSizeScale,
                                              defaults.orbSizeScale, 0.30F, 1.80F);
    tuning.particleSizeScale = sanitizeTuningValue(tuning.particleSizeScale,
                                                   defaults.particleSizeScale, 0.20F, 3.00F);
    tuning.flingSensitivity = sanitizeTuningValue(tuning.flingSensitivity,
                                                  defaults.flingSensitivity, 0.20F, 2.50F);
    tuning.bloomStrength = sanitizeTuningValue(tuning.bloomStrength,
                                               defaults.bloomStrength, 0.0F, 1.60F);
    tuning.trailStrength = sanitizeTuningValue(tuning.trailStrength,
                                               defaults.trailStrength, 0.0F, 1.80F);
    tuning.coreGlow = sanitizeTuningValue(tuning.coreGlow, defaults.coreGlow, 0.0F, 2.00F);
    tuning.impactStrength = sanitizeTuningValue(tuning.impactStrength,
                                                defaults.impactStrength, 0.0F, 1.80F);
    tuning.nearBokehRadiusPx = sanitizeTuningValue(tuning.nearBokehRadiusPx,
                                                   defaults.nearBokehRadiusPx, 8.0F, 24.0F);
    tuning.videoEnhancementStrength =
        sanitizeTuningValue(tuning.videoEnhancementStrength,
                            defaults.videoEnhancementStrength, 0.0F, 1.60F);
    tuning.cinematicStrength = sanitizeTuningValue(tuning.cinematicStrength,
                                                   defaults.cinematicStrength, 0.0F, 1.20F);
    switch (tuning.rendererBackend) {
        case RendererBackendChoice::Auto:
        case RendererBackendChoice::Gpu:
        case RendererBackendChoice::Cpu:
            break;
        default:
            tuning.rendererBackend = defaults.rendererBackend;
            break;
    }
    return tuning;
}

}  // namespace aether::particles
