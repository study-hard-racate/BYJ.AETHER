#include "app/CalibrationStore.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QStandardPaths>

#include <cmath>

namespace aether::app {
namespace {

constexpr int kStoreVersion = 1;

QJsonObject sampleToJson(const gesture::CalibrationSample& sample) {
    QJsonObject object;
    object.insert(QStringLiteral("meanTip"), sample.meanTipToPalmRatio);
    object.insert(QStringLiteral("thumbTip"), sample.thumbTipToPalmRatio);
    object.insert(QStringLiteral("indexTip"), sample.indexTipToPalmRatio);
    object.insert(QStringLiteral("pinchDistance"), sample.pinchDistanceRatio);
    QJsonArray straightness;
    for (float value : sample.fingerStraightness) {
        straightness.append(value);
    }
    object.insert(QStringLiteral("straightness"), straightness);
    object.insert(QStringLiteral("extended"), sample.extendedFingerCount);
    object.insert(QStringLiteral("curled"), sample.curledFingerCount);
    object.insert(QStringLiteral("otherExtended"), sample.otherExtendedFingerCount);
    return object;
}

bool finiteNumber(const QJsonValue& value, double* output = nullptr) {
    if (!value.isDouble()) {
        return false;
    }
    const double number = value.toDouble();
    if (!std::isfinite(number)) {
        return false;
    }
    if (output != nullptr) {
        *output = number;
    }
    return true;
}

bool sampleFromJson(const QJsonValue& value, gesture::CalibrationSample& sample) {
    if (!value.isObject()) {
        return false;
    }
    const QJsonObject object = value.toObject();
    double mean = 0.0;
    double thumb = 0.0;
    double index = 0.0;
    double pinch = 0.0;
    if (!finiteNumber(object.value(QStringLiteral("meanTip")), &mean) ||
        !finiteNumber(object.value(QStringLiteral("thumbTip")), &thumb) ||
        !finiteNumber(object.value(QStringLiteral("indexTip")), &index) ||
        !finiteNumber(object.value(QStringLiteral("pinchDistance")), &pinch)) {
        return false;
    }
    const QJsonArray straightness = object.value(QStringLiteral("straightness")).toArray();
    if (straightness.size() != 4) {
        return false;
    }
    sample.meanTipToPalmRatio = static_cast<float>(mean);
    sample.thumbTipToPalmRatio = static_cast<float>(thumb);
    sample.indexTipToPalmRatio = static_cast<float>(index);
    sample.pinchDistanceRatio = static_cast<float>(pinch);
    for (int i = 0; i < 4; ++i) {
        double number = 0.0;
        if (!finiteNumber(straightness.at(i), &number)) {
            return false;
        }
        sample.fingerStraightness[static_cast<std::size_t>(i)] = static_cast<float>(number);
    }
    sample.extendedFingerCount = object.value(QStringLiteral("extended")).toInt(-1);
    sample.curledFingerCount = object.value(QStringLiteral("curled")).toInt(-1);
    sample.otherExtendedFingerCount =
        object.value(QStringLiteral("otherExtended")).toInt(-1);
    return sample.extendedFingerCount >= 0 && sample.extendedFingerCount <= 4 &&
           sample.curledFingerCount >= 0 && sample.curledFingerCount <= 4 &&
           sample.otherExtendedFingerCount >= 0 && sample.otherExtendedFingerCount <= 4;
}

bool readSamples(const QJsonObject& gestures, const QString& key,
                 std::vector<gesture::CalibrationSample>& output) {
    const QJsonValue value = gestures.value(key);
    if (!value.isArray()) {
        return false;
    }
    const QJsonArray array = value.toArray();
    if (array.size() > 200) {
        return false;
    }
    std::vector<gesture::CalibrationSample> parsed;
    parsed.reserve(static_cast<std::size_t>(array.size()));
    for (const QJsonValue& item : array) {
        gesture::CalibrationSample sample;
        if (!sampleFromJson(item, sample)) {
            return false;
        }
        parsed.push_back(sample);
    }
    output = std::move(parsed);
    return true;
}

}  // namespace

QString calibrationFilePath() {
    const QString directory = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    return QDir(directory).filePath(QStringLiteral("gesture_calibration.json"));
}

bool loadCalibrationDataset(gesture::CalibrationDataset& dataset, QString* error) {
    const QString path = calibrationFilePath();
    QFile file(path);
    if (!file.exists()) {
        if (error != nullptr) {
            error->clear();
        }
        return false;
    }
    if (!file.open(QIODevice::ReadOnly)) {
        if (error != nullptr) {
            *error = QStringLiteral("无法读取校准档案：%1").arg(file.errorString());
        }
        return false;
    }
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        if (error != nullptr) {
            *error = QStringLiteral("校准档案格式无效：%1").arg(parseError.errorString());
        }
        return false;
    }
    const QJsonObject root = document.object();
    if (root.value(QStringLiteral("version")).toInt() != kStoreVersion) {
        if (error != nullptr) {
            *error = QStringLiteral("校准档案版本不兼容");
        }
        return false;
    }
    const QJsonObject gestures = root.value(QStringLiteral("gestures")).toObject();
    gesture::CalibrationDataset parsed;
    if (!readSamples(gestures, QStringLiteral("fist"), parsed.fistSamples) ||
        !readSamples(gestures, QStringLiteral("open"), parsed.openSamples) ||
        !readSamples(gestures, QStringLiteral("pinch"), parsed.pinchSamples)) {
        if (error != nullptr) {
            *error = QStringLiteral("校准档案中的样本不完整");
        }
        return false;
    }
    dataset = std::move(parsed);
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

bool saveCalibrationDataset(const gesture::CalibrationDataset& dataset, QString* error) {
    QJsonObject gestures;
    auto write = [&](const QString& key, const std::vector<gesture::CalibrationSample>& samples) {
        QJsonArray array;
        for (const gesture::CalibrationSample& sample : samples) {
            array.append(sampleToJson(sample));
        }
        gestures.insert(key, array);
    };
    write(QStringLiteral("fist"), dataset.fistSamples);
    write(QStringLiteral("open"), dataset.openSamples);
    write(QStringLiteral("pinch"), dataset.pinchSamples);

    QJsonObject root;
    root.insert(QStringLiteral("version"), kStoreVersion);
    root.insert(QStringLiteral("gestures"), gestures);

    const QString path = calibrationFilePath();
    if (!QDir().mkpath(QFileInfo(path).absolutePath())) {
        if (error != nullptr) {
            *error = QStringLiteral("无法创建校准档案目录");
        }
        return false;
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        if (error != nullptr) {
            *error = file.errorString();
        }
        return false;
    }
    const QByteArray payload = QJsonDocument(root).toJson(QJsonDocument::Indented);
    if (file.write(payload) != payload.size() || !file.commit()) {
        if (error != nullptr) {
            *error = file.errorString();
        }
        return false;
    }
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

bool clearCalibrationDataset(QString* error) {
    const QString path = calibrationFilePath();
    if (!QFile::exists(path) || QFile::remove(path)) {
        if (error != nullptr) {
            error->clear();
        }
        return true;
    }
    if (error != nullptr) {
        *error = QStringLiteral("无法删除校准档案：%1").arg(path);
    }
    return false;
}

}  // namespace aether::app
