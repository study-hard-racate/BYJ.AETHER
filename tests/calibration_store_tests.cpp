#include "app/CalibrationStore.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QStandardPaths>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

aether::gesture::CalibrationSample makeSample(float offset) {
    aether::gesture::CalibrationSample sample;
    sample.meanTipToPalmRatio = 0.8F + offset;
    sample.thumbTipToPalmRatio = 0.7F + offset;
    sample.indexTipToPalmRatio = 0.9F + offset;
    sample.pinchDistanceRatio = 0.4F + offset;
    sample.fingerStraightness = {0.91F, 0.92F, 0.93F, 0.94F};
    sample.extendedFingerCount = 2;
    sample.curledFingerCount = 1;
    sample.otherExtendedFingerCount = 1;
    return sample;
}

void testRoundTripAndClear() {
    aether::gesture::CalibrationDataset original;
    for (int i = 0; i < 9; ++i) {
        original.fistSamples.push_back(makeSample(0.01F * static_cast<float>(i)));
        original.openSamples.push_back(makeSample(0.02F * static_cast<float>(i)));
        original.pinchSamples.push_back(makeSample(-0.01F * static_cast<float>(i)));
    }
    QString error;
    require(aether::app::saveCalibrationDataset(original, &error),
            "could not save calibration profile: " + error.toStdString());
    require(QFile::exists(aether::app::calibrationFilePath()),
            "calibration file was not created");

    aether::gesture::CalibrationDataset loaded;
    require(aether::app::loadCalibrationDataset(loaded, &error),
            "could not load calibration profile: " + error.toStdString());
    require(loaded.count(aether::gesture::HandPosture::Fist) == 9 &&
                loaded.count(aether::gesture::HandPosture::Open) == 9 &&
                loaded.count(aether::gesture::HandPosture::Pinch) == 9,
            "round-trip changed gesture sample counts");
    require(std::abs(loaded.fistSamples[8].meanTipToPalmRatio -
                     original.fistSamples[8].meanTipToPalmRatio) < 1.0e-5F &&
                std::abs(loaded.pinchSamples[7].pinchDistanceRatio -
                         original.pinchSamples[7].pinchDistanceRatio) < 1.0e-5F &&
                loaded.openSamples[6].extendedFingerCount == 2,
            "round-trip changed personal feature samples");

    require(aether::app::clearCalibrationDataset(&error),
            "could not clear calibration profile: " + error.toStdString());
    require(!QFile::exists(aether::app::calibrationFilePath()),
            "clear left the calibration file behind");
    require(!aether::app::loadCalibrationDataset(loaded, &error) && error.isEmpty(),
            "missing calibration file should be a quiet fallback to defaults");
}

}  // namespace

int main(int argc, char** argv) {
    QStandardPaths::setTestModeEnabled(true);
    QCoreApplication application(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("AETHER_Test"));
    QCoreApplication::setApplicationName(QStringLiteral("CalibrationStoreTest"));
    try {
        testRoundTripAndClear();
        const QString directory = QFileInfo(aether::app::calibrationFilePath()).absolutePath();
        QDir(directory).removeRecursively();
        std::cout << "Calibration store tests passed: local JSON round-trip, feature fidelity "
                     "and reset to defaults.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Calibration store test failed: " << exception.what() << '\n';
        return 1;
    }
}
