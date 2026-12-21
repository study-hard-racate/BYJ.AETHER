#include "vision/HandPoseEstimator.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace aether {
namespace {

constexpr float kPi = 3.14159265358979323846F;

cv::Point2f minPoint(const std::vector<cv::Point2f>& points) {
    float x = std::numeric_limits<float>::max();
    float y = std::numeric_limits<float>::max();
    for (const cv::Point2f& point : points) {
        x = std::min(x, point.x);
        y = std::min(y, point.y);
    }
    return {x, y};
}

cv::Point2f maxPoint(const std::vector<cv::Point2f>& points) {
    float x = std::numeric_limits<float>::lowest();
    float y = std::numeric_limits<float>::lowest();
    for (const cv::Point2f& point : points) {
        x = std::max(x, point.x);
        y = std::max(y, point.y);
    }
    return {x, y};
}

}  // namespace

HandPoseEstimator::HandPoseEstimator(const std::string& modelPath,
                                     float confidenceThreshold)
    : modelPath_(modelPath), confidenceThreshold_(confidenceThreshold) {
    net_ = cv::dnn::readNet(modelPath_);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    if (net_.getUnconnectedOutLayersNames().size() != 4) {
        throw std::runtime_error("Hand pose model must expose four output tensors");
    }
}

HandPoseEstimator::CropResult HandPoseEstimator::cropAndPadFromPalm(
    const cv::Mat& image, const cv::Point2f& inputTopLeft,
    const cv::Point2f& inputBottomRight, bool forRotation) {
    cv::Point2f topLeft = inputTopLeft;
    cv::Point2f bottomRight = inputBottomRight;
    cv::Point2f size = bottomRight - topLeft;

    const cv::Point2f shift = forRotation ? cv::Point2f(0.0F, 0.0F)
                                          : cv::Point2f(0.0F, -0.4F);
    topLeft += cv::Point2f(shift.x * size.x, shift.y * size.y);
    bottomRight += cv::Point2f(shift.x * size.x, shift.y * size.y);

    const cv::Point2f center = (topLeft + bottomRight) * 0.5F;
    size = bottomRight - topLeft;
    const float enlarge = forRotation ? 4.0F : 3.0F;
    const cv::Point2f halfSize = size * (enlarge * 0.5F);
    topLeft = center - halfSize;
    bottomRight = center + halfSize;

    int x1 = static_cast<int>(topLeft.x);
    int y1 = static_cast<int>(topLeft.y);
    int x2 = static_cast<int>(bottomRight.x);
    int y2 = static_cast<int>(bottomRight.y);
    x1 = std::clamp(x1, 0, image.cols);
    x2 = std::clamp(x2, 0, image.cols);
    y1 = std::clamp(y1, 0, image.rows);
    y2 = std::clamp(y2, 0, image.rows);
    if (x2 - x1 < 2 || y2 - y1 < 2) {
        return {};
    }

    cv::Mat crop = image(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
    const int sideLength = forRotation
                               ? static_cast<int>(std::sqrt(
                                     static_cast<double>(crop.rows) * crop.rows +
                                     static_cast<double>(crop.cols) * crop.cols))
                               : std::max(crop.rows, crop.cols);
    const int padH = sideLength - crop.rows;
    const int padW = sideLength - crop.cols;
    const int left = padW / 2;
    const int top = padH / 2;
    const int right = padW - left;
    const int bottom = padH - top;
    cv::copyMakeBorder(crop, crop, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    CropResult result;
    result.image = crop;
    result.topLeft = cv::Point2f(static_cast<float>(x1), static_cast<float>(y1));
    result.bottomRight = cv::Point2f(static_cast<float>(x2), static_cast<float>(y2));
    result.bias = cv::Point2f(static_cast<float>(x1 - left), static_cast<float>(y1 - top));
    result.ok = true;
    return result;
}

bool HandPoseEstimator::estimate(const cv::Mat& bgrImage, const PalmDetection& palm,
                                 int palmIndex, HandLandmarks& output) {
    if (bgrImage.empty()) {
        return false;
    }

    cv::Point2f cropTopLeft(palm.box.x, palm.box.y);
    cv::Point2f cropBottomRight(palm.box.x + palm.box.width,
                                palm.box.y + palm.box.height);
    CropResult firstCrop = cropAndPadFromPalm(bgrImage, cropTopLeft, cropBottomRight, true);
    if (!firstCrop.ok) {
        return false;
    }

    cv::Mat rgbCrop;
    cv::cvtColor(firstCrop.image, rgbCrop, cv::COLOR_BGR2RGB);
    cv::Point2f padBias = firstCrop.bias;

    const cv::Point2f rotatedBoxTopLeft = firstCrop.topLeft - padBias;
    const cv::Point2f rotatedBoxBottomRight = firstCrop.bottomRight - padBias;

    std::array<cv::Point2f, kPalmLandmarkCount> localLandmarks{};
    for (int i = 0; i < kPalmLandmarkCount; ++i) {
        localLandmarks[i] = palm.landmarks[i] - padBias;
    }

    const cv::Point2f palmBase = localLandmarks[0];
    const cv::Point2f middleFingerBase = localLandmarks[2];
    double radians = static_cast<double>(kPi) * 0.5 -
                     std::atan2(-(middleFingerBase.y - palmBase.y),
                                middleFingerBase.x - palmBase.x);
    radians -= 2.0 * static_cast<double>(kPi) *
               std::floor((radians + static_cast<double>(kPi)) /
                          (2.0 * static_cast<double>(kPi)));
    const double angle = radians * 180.0 / static_cast<double>(kPi);

    const cv::Point2f bboxCenter = (rotatedBoxTopLeft + rotatedBoxBottomRight) * 0.5F;
    const cv::Mat rotationMatrix = cv::getRotationMatrix2D(bboxCenter, angle, 1.0);
    const cv::Mat coordinateRotation = cv::getRotationMatrix2D(cv::Point2f(0.0F, 0.0F),
                                                               angle, 1.0);
    const double rotation00 = rotationMatrix.at<double>(0, 0);
    const double rotation01 = rotationMatrix.at<double>(0, 1);
    const double rotation02 = rotationMatrix.at<double>(0, 2);
    const double rotation10 = rotationMatrix.at<double>(1, 0);
    const double rotation11 = rotationMatrix.at<double>(1, 1);
    const double rotation12 = rotationMatrix.at<double>(1, 2);

    cv::Mat rotatedRgb;
    cv::warpAffine(rgbCrop, rotatedRgb, rotationMatrix, rgbCrop.size());

    std::vector<cv::Point2f> rotatedLandmarks;
    rotatedLandmarks.reserve(kPalmLandmarkCount);
    for (const cv::Point2f& point : localLandmarks) {
        rotatedLandmarks.emplace_back(
            static_cast<float>(rotation00 * point.x + rotation01 * point.y + rotation02),
            static_cast<float>(rotation10 * point.x + rotation11 * point.y + rotation12));
    }

    const cv::Point2f landmarkMin = minPoint(rotatedLandmarks);
    const cv::Point2f landmarkMax = maxPoint(rotatedLandmarks);
    CropResult secondCrop = cropAndPadFromPalm(rotatedRgb, landmarkMin, landmarkMax, false);
    if (!secondCrop.ok) {
        return false;
    }

    cv::Mat resized;
    cv::resize(secondCrop.image, resized, inputSize_, 0.0, 0.0, cv::INTER_AREA);

    cv::dnn::Image2BlobParams blobParams;
    blobParams.datalayout = cv::dnn::DNN_LAYOUT_NHWC;
    blobParams.ddepth = CV_32F;
    blobParams.mean = cv::Scalar::all(0.0);
    blobParams.scalefactor = cv::Scalar::all(1.0 / 255.0);
    blobParams.size = inputSize_;
    blobParams.swapRB = false;
    blobParams.paddingmode = cv::dnn::DNN_PMODE_NULL;
    cv::Mat blob = cv::dnn::blobFromImageWithParams(resized, blobParams);

    net_.setInput(blob);
    std::vector<cv::Mat> rawOutputs;
    const std::vector<cv::String> outputNames{
        "Identity", "Identity_1", "Identity_2", "Identity_3"};
    net_.forward(rawOutputs, outputNames);
    if (rawOutputs.size() != 4 || rawOutputs[0].total() != 63 ||
        rawOutputs[1].total() != 1 || rawOutputs[2].total() != 1 ||
        rawOutputs[3].total() != 63) {
        throw std::runtime_error("Unexpected hand pose model output shape");
    }

    const float confidence = rawOutputs[1].ptr<float>()[0];
    if (confidence < confidenceThreshold_) {
        return false;
    }
    const float handedness = rawOutputs[2].ptr<float>()[0];
    const float* screenValues = rawOutputs[0].ptr<float>();
    const float* worldValues = rawOutputs[3].ptr<float>();

    const cv::Point2f rotatedPalmSize = secondCrop.bottomRight - secondCrop.topLeft;
    const float scaleFactor = std::max(rotatedPalmSize.x / inputSize_.width,
                                       rotatedPalmSize.y / inputSize_.height);

    const double a00 = coordinateRotation.at<double>(0, 0);
    const double a01 = coordinateRotation.at<double>(0, 1);
    const double a10 = coordinateRotation.at<double>(1, 0);
    const double a11 = coordinateRotation.at<double>(1, 1);

    const cv::Point2f rotatedCenter = (secondCrop.topLeft + secondCrop.bottomRight) * 0.5F;
    const double deltaX = rotatedCenter.x - rotation02;
    const double deltaY = rotatedCenter.y - rotation12;
    const double originalCenterX = a00 * deltaX + a10 * deltaY;
    const double originalCenterY = a01 * deltaX + a11 * deltaY;

    std::array<cv::Point3f, kHandLandmarkCount> landmarks{};
    std::array<cv::Point3f, kHandLandmarkCount> worldLandmarks{};
    std::vector<cv::Point2f> screen2d;
    screen2d.reserve(kHandLandmarkCount);

    for (int i = 0; i < kHandLandmarkCount; ++i) {
        const float rawX = (screenValues[i * 3] - inputSize_.width * 0.5F) * scaleFactor;
        const float rawY = (screenValues[i * 3 + 1] - inputSize_.height * 0.5F) * scaleFactor;
        const float rawZ = screenValues[i * 3 + 2] * scaleFactor;

        const double rotatedX = a00 * rawX + a10 * rawY;
        const double rotatedY = a01 * rawX + a11 * rawY;
        landmarks[i] = cv::Point3f(
            static_cast<float>(rotatedX + originalCenterX + padBias.x),
            static_cast<float>(rotatedY + originalCenterY + padBias.y),
            rawZ);
        screen2d.emplace_back(landmarks[i].x, landmarks[i].y);

        const double worldX = worldValues[i * 3];
        const double worldY = worldValues[i * 3 + 1];
        const double rotatedWorldX = a00 * worldX + a10 * worldY;
        const double rotatedWorldY = a01 * worldX + a11 * worldY;
        worldLandmarks[i] = cv::Point3f(static_cast<float>(rotatedWorldX),
                                        static_cast<float>(rotatedWorldY),
                                        worldValues[i * 3 + 2]);
    }

    cv::Point2f boxTopLeft = minPoint(screen2d);
    cv::Point2f boxBottomRight = maxPoint(screen2d);
    cv::Point2f boxSize = boxBottomRight - boxTopLeft;
    boxTopLeft += cv::Point2f(0.0F, -0.1F * boxSize.y);
    boxBottomRight += cv::Point2f(0.0F, -0.1F * boxSize.y);
    const cv::Point2f handCenter = (boxTopLeft + boxBottomRight) * 0.5F;
    boxSize = boxBottomRight - boxTopLeft;
    const cv::Point2f handHalfSize = boxSize * (1.65F * 0.5F);

    output.box = cv::Rect2f(handCenter.x - handHalfSize.x,
                            handCenter.y - handHalfSize.y,
                            handHalfSize.x * 2.0F, handHalfSize.y * 2.0F);
    output.screen = landmarks;
    output.world = worldLandmarks;
    output.handedness = handedness;
    output.confidence = confidence;
    output.palmIndex = palmIndex;
    return true;
}

}  // namespace aether
