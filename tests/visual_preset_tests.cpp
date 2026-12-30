#include "particles/VisualPresets.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace aether::particles;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testNebulaMatchesShippingDefaults() {
    VisualTuning tweaked;
    tweaked.densityScale = 1.42F;
    tweaked.orbSizeScale = 1.31F;
    tweaked.particleSizeScale = 1.40F;
    tweaked.bloomStrength = 1.35F;
    tweaked.trailStrength = 0.24F;
    tweaked.cinematicStrength = 1.05F;
    tweaked.coreGlow = 1.88F;
    tweaked.impactStrength = 1.62F;
    tweaked.nearBokehRadiusPx = 23.0F;

    const VisualTuning nebula = applyVisualPreset(VisualPreset::Nebula, tweaked);
    const VisualTuning defaults;
    require(nebula.densityScale == defaults.densityScale &&
                nebula.orbSizeScale == defaults.orbSizeScale &&
                nebula.particleSizeScale == defaults.particleSizeScale &&
                nebula.bloomStrength == defaults.bloomStrength &&
                nebula.trailStrength == defaults.trailStrength &&
                nebula.cinematicStrength == defaults.cinematicStrength &&
                nebula.coreGlow == defaults.coreGlow &&
                nebula.impactStrength == defaults.impactStrength &&
                nebula.nearBokehRadiusPx == defaults.nearBokehRadiusPx,
            "nebula preset no longer restores the shipped default look");
}

void testPresetRangesAreSliderReachable() {
    // Every visual field must stay inside the tuning panel ranges, otherwise a
    // preset would select a value the sliders cannot show.
    const auto check = [](VisualPreset preset, const char* name) {
        const VisualTuning tuning = applyVisualPreset(preset, VisualTuning{});
        const bool inRange =
            tuning.densityScale >= 0.45F && tuning.densityScale <= 1.50F &&
            tuning.orbSizeScale >= 0.55F && tuning.orbSizeScale <= 1.50F &&
            tuning.particleSizeScale >= 0.55F && tuning.particleSizeScale <= 1.45F &&
            tuning.bloomStrength >= 0.0F && tuning.bloomStrength <= 1.50F &&
            tuning.trailStrength >= 0.20F && tuning.trailStrength <= 1.50F &&
            tuning.cinematicStrength >= 0.0F && tuning.cinematicStrength <= 1.10F &&
            tuning.coreGlow >= 0.0F && tuning.coreGlow <= 2.00F &&
            tuning.impactStrength >= 0.0F && tuning.impactStrength <= 1.80F &&
            tuning.nearBokehRadiusPx >= 8.0F && tuning.nearBokehRadiusPx <= 24.0F;
        require(inRange, std::string("preset is outside the slider ranges: ") + name);
    };
    check(VisualPreset::Nebula, "nebula");
    check(VisualPreset::Ink, "ink");
    check(VisualPreset::Minimal, "minimal");
}

void testPresetKeepsBehaviourSwitches() {
    VisualTuning base;
    base.flingSensitivity = 1.73F;
    base.occlusionEnabled = false;
    base.videoEnhancementEnabled = false;
    base.videoEnhancementStrength = 0.33F;
    base.immersivePresentation = false;
    base.rendererBackend = RendererBackendChoice::Cpu;

    for (VisualPreset preset :
         {VisualPreset::Nebula, VisualPreset::Ink, VisualPreset::Minimal}) {
        const VisualTuning tuned = applyVisualPreset(preset, base);
        require(tuned.flingSensitivity == base.flingSensitivity,
                "a preset changed the fling sensitivity");
        require(tuned.occlusionEnabled == base.occlusionEnabled &&
                    tuned.videoEnhancementEnabled == base.videoEnhancementEnabled &&
                    tuned.videoEnhancementStrength == base.videoEnhancementStrength,
                "a preset changed display or occlusion switches");
        require(tuned.immersivePresentation == base.immersivePresentation &&
                    tuned.rendererBackend == base.rendererBackend,
                "a preset changed presentation or the renderer backend");
    }
}

void testPresetsAreDistinct() {
    const VisualTuning nebula = applyVisualPreset(VisualPreset::Nebula, VisualTuning{});
    const VisualTuning ink = applyVisualPreset(VisualPreset::Ink, VisualTuning{});
    const VisualTuning minimal = applyVisualPreset(VisualPreset::Minimal, VisualTuning{});
    require(ink.bloomStrength < nebula.bloomStrength &&
                ink.cinematicStrength > nebula.cinematicStrength,
            "ink preset does not read as a softer, deeper look");
    require(minimal.densityScale < ink.densityScale &&
                minimal.bloomStrength < ink.bloomStrength &&
                minimal.particleSizeScale < ink.particleSizeScale,
            "minimal preset is not the lightest of the three looks");
    // Effect strength is not part of the look: every preset has to keep the
    // bridge and the star ring readable on the black sky.
    for (const VisualPreset preset :
         {VisualPreset::Nebula, VisualPreset::Ink, VisualPreset::Minimal}) {
        const VisualTuning tuned = applyVisualPreset(preset, VisualTuning{});
        require(tuned.bloomStrength >= 0.40F && tuned.impactStrength >= 0.90F &&
                    tuned.coreGlow >= 0.90F,
                "a preset dimmed the gesture effects below the readable floor");
    }
}

void testPresetKeyRoundTrip() {
    require(visualPresetFromKey("nebula") == VisualPreset::Nebula &&
                visualPresetFromKey("ink") == VisualPreset::Ink &&
                visualPresetFromKey("minimal") == VisualPreset::Minimal,
            "preset keys do not map back to their presets");
    require(visualPresetFromKey("unknown") == VisualPreset::Nebula &&
                visualPresetFromKey(nullptr) == VisualPreset::Nebula,
            "unknown preset key did not fall back to nebula");
    for (VisualPreset preset :
         {VisualPreset::Nebula, VisualPreset::Ink, VisualPreset::Minimal}) {
        require(visualPresetFromKey(visualPresetKey(preset)) == preset,
                "preset key is not stable across a save/load round trip");
    }
}

}  // namespace

int main() {
    try {
        testNebulaMatchesShippingDefaults();
        testPresetRangesAreSliderReachable();
        testPresetKeepsBehaviourSwitches();
        testPresetsAreDistinct();
        testPresetKeyRoundTrip();
        std::cout << "Visual preset tests passed: nebula equals the shipping defaults, all "
                     "presets stay inside slider ranges, behaviour switches are preserved and "
                     "preset keys round trip.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Visual preset test failed: " << exception.what() << '\n';
        return 1;
    }
}
