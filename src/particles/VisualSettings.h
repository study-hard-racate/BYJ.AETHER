#pragma once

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
    bool occlusionEnabled = true;
    // Display-copy grading. These values never feed back into gesture
    // detection or the raw camera buffer used by inference.
    bool videoEnhancementEnabled = true;
    float videoEnhancementStrength = 0.85F;
    float cinematicStrength = 0.55F;
    // Presentation default; H still recalls the tuning panel explicitly.
    bool immersivePresentation = true;
    RendererBackendChoice rendererBackend = RendererBackendChoice::Auto;
};

}  // namespace aether::particles
