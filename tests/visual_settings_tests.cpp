#include "app/MainWindow.h"

#include <QCoreApplication>
#include <QSettings>
#include <QTemporaryDir>

#include <cmath>
#include <iostream>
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
        expected.bloomStrength = 0.81F;
        expected.trailStrength = 1.12F;
        aether::app::MainWindow::saveVisualTuning(expected);

        const auto actual = aether::app::MainWindow::loadVisualTuning();
        require(std::abs(actual.coreGlow - expected.coreGlow) < 0.001F,
                "coreGlow did not survive QSettings reload");
        require(std::abs(actual.impactStrength - expected.impactStrength) < 0.001F,
                "impactStrength did not survive QSettings reload");
        require(std::abs(actual.bloomStrength - expected.bloomStrength) < 0.001F &&
                    std::abs(actual.trailStrength - expected.trailStrength) < 0.001F,
                "existing visual settings regressed during QSettings reload");
        std::cout << "Visual settings tests passed: new and existing values survive QSettings reload.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Visual settings test failed: " << exception.what() << '\n';
        return 1;
    }
}
