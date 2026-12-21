#pragma once

#include "gesture/GestureCalibration.h"

#include <QString>

namespace aether::app {

QString calibrationFilePath();
bool loadCalibrationDataset(gesture::CalibrationDataset& dataset, QString* error = nullptr);
bool saveCalibrationDataset(const gesture::CalibrationDataset& dataset, QString* error = nullptr);
bool clearCalibrationDataset(QString* error = nullptr);

}  // namespace aether::app
