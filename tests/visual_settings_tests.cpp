#include "app/MainWindow.h"

#include "particles/VisualPresets.h"

#include <QCoreApplication>
#include <QSettings>
#include <QTemporaryDir>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    QTemporaryDir settingsDirectory;
    try {
        require(settingsDirectory.isValid(), "could not create isolated settings directory");
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, settingsDirectory.path());

        aether::particles::VisualTuning expected;
        expected.coreGlow = 1.37F;
        expected.impactStrength = 0.73F;
        expected.nearBokehRadiusPx = 22.0F;
        expected.bloomStrength = 0.81F;
        expected.trailStrength = 1.12F;
        aether::app::MainWindow::saveVisualTuning(expected);

        const auto actual = aether::app::MainWindow::loadVisualTuning();
        require(std::abs(actual.coreGlow - expected.coreGlow) < 0.001F,
                "coreGlow did not survive QSettings reload");
        require(std::abs(actual.impactStrength - expected.impactStrength) < 0.001F,
                "impactStrength did not survive QSettings reload");
        require(std::abs(actual.nearBokehRadiusPx - expected.nearBokehRadiusPx) < 0.001F,
                "nearBokehRadiusPx did not survive QSettings reload");
        require(std::abs(actual.bloomStrength - expected.bloomStrength) < 0.001F &&
                    std::abs(actual.trailStrength - expected.trailStrength) < 0.001F,
                "existing visual settings regressed during QSettings reload");

        // Simulate a config written before the advanced panel existed. Only the
        // new keys are absent; unrelated saved values must remain intact.
        {
            QSettings legacySettings(QSettings::IniFormat, QSettings::UserScope,
                                     QStringLiteral("AETHER"), QStringLiteral("AETHER"));
            legacySettings.remove(QStringLiteral("visual/coreGlow"));
            legacySettings.remove(QStringLiteral("visual/impactStrength"));
            legacySettings.remove(QStringLiteral("visual/nearBokehRadiusPx"));
            legacySettings.sync();
        }
        const auto legacy = aether::app::MainWindow::loadVisualTuning();
        const aether::particles::VisualTuning defaults;
        require(legacy.coreGlow == defaults.coreGlow &&
                    legacy.impactStrength == defaults.impactStrength &&
                    legacy.nearBokehRadiusPx == defaults.nearBokehRadiusPx,
                "missing advanced keys did not fall back to defaults");
        require(std::abs(legacy.bloomStrength - expected.bloomStrength) < 0.001F &&
                    std::abs(legacy.trailStrength - expected.trailStrength) < 0.001F,
                "legacy compatibility discarded existing settings");

        aether::particles::VisualTuning nonFinite;
        nonFinite.coreGlow = std::numeric_limits<float>::quiet_NaN();
        nonFinite.impactStrength = std::numeric_limits<float>::infinity();
        nonFinite.nearBokehRadiusPx = std::numeric_limits<float>::quiet_NaN();
        const auto sanitized = aether::particles::sanitizeVisualTuning(nonFinite);
        require(sanitized.coreGlow == defaults.coreGlow &&
                    sanitized.impactStrength == defaults.impactStrength &&
                    sanitized.nearBokehRadiusPx == defaults.nearBokehRadiusPx,
                "NaN/infinite advanced values were not replaced by defaults");
        const auto clamped = aether::particles::sanitizeVisualTuning([&] {
            auto value = defaults;
            value.nearBokehRadiusPx = 100.0F;
            return value;
        }());
        require(clamped.nearBokehRadiusPx == 24.0F,
                "near-bokeh radius was not clamped to the slider maximum");

        // Preset name persistence shares the same ini file as the sliders.
        aether::app::MainWindow::saveVisualPreset(aether::particles::VisualPreset::Minimal);
        require(aether::app::MainWindow::loadVisualPreset() ==
                    aether::particles::VisualPreset::Minimal,
                "selected preset name did not survive QSettings reload");
        {
            QSettings legacySettings(QSettings::IniFormat, QSettings::UserScope,
                                     QStringLiteral("AETHER"), QStringLiteral("AETHER"));
            legacySettings.remove(QStringLiteral("visual/preset"));
            legacySettings.sync();
        }
        require(aether::app::MainWindow::loadVisualPreset() ==
                    aether::particles::VisualPreset::Nebula,
                "a config without a preset key did not fall back to the nebula look");
        require(aether::app::MainWindow::loadOneHandMode() == false,
                "one-hand mode must default to off for a fresh config");
        aether::app::MainWindow::saveOneHandMode(true);
        require(aether::app::MainWindow::loadOneHandMode() == true,
                "one-hand mode preference did not survive QSettings reload");
        aether::app::MainWindow::saveOneHandMode(false);
        require(aether::app::MainWindow::loadOneHandMode() == false,
                "one-hand mode preference did not reset");

        // Pure black star sky: on by default, persists in both directions, and a
        // preset switch must never flip the backdrop.
        {
            QSettings pristine(QSettings::IniFormat, QSettings::UserScope,
                               QStringLiteral("AETHER"), QStringLiteral("AETHER"));
            pristine.remove(QStringLiteral("visual/pureBlackBackground"));
            pristine.sync();
        }
        require(defaults.pureBlackBackground,
                "the pure black star sky must be the shipped default");
        require(aether::app::MainWindow::loadVisualTuning().pureBlackBackground,
                "a config without the key must fall back to the pure black sky");
        auto cameraBackdrop = aether::app::MainWindow::loadVisualTuning();
        cameraBackdrop.pureBlackBackground = false;
        aether::app::MainWindow::saveVisualTuning(cameraBackdrop);
        require(!aether::app::MainWindow::loadVisualTuning().pureBlackBackground,
                "turning the camera backdrop back on did not persist");
        cameraBackdrop.pureBlackBackground = true;
        aether::app::MainWindow::saveVisualTuning(cameraBackdrop);
        require(aether::app::MainWindow::loadVisualTuning().pureBlackBackground,
                "turning the pure black sky back on did not persist");
        auto presetTuning = aether::particles::applyVisualPreset(
            aether::particles::VisualPreset::Minimal, cameraBackdrop);
        require(presetTuning.pureBlackBackground,
                "a visual preset silently switched the backdrop away from pure black");

        std::cout << "Visual settings tests passed: advanced save/reload, legacy defaults, "
                     "NaN fallback, range clamping, preset persistence, one-hand mode and "
                     "the pure black star sky default/switch.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Visual settings test failed: " << exception.what() << '\n';
        return 1;
    }
}
