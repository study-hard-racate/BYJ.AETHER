#include "vision/PalmDetector.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aether {
namespace {

#include "PalmAnchors.inc"

struct PalmCrop {
    cv::Mat processed;
    cv::Point2i topLeftBias;
};

PalmCrop preprocess(const cv::Mat& image, const cv::Size& inputSize) {
    cv::Point2i padBias(0, 0);
    const float ratio = std::min(static_cast<float>(inputSize.width) / image.cols,
                                 static_cast<float>(inputSize.height) / image.rows);

    cv::Mat resized;
    if (image.rows != inputSize.height || image.cols != inputSize.width) {
        const cv::Size ratioSize(static_cast<int>(image.cols * ratio),
                                 static_cast<int>(image.rows * ratio));
        cv::resize(image, resized, ratioSize);

        const int padH = inputSize.height - ratioSize.height;
        const int padW = inputSize.width - ratioSize.width;
        padBias = cv::Point2i(padW / 2, padH / 2);
        cv::copyMakeBorder(resized, resized, padBias.y, padH - padBias.y,
                           padBias.x, padW - padBias.x, cv::BORDER_CONSTANT,
                           cv::Scalar(0, 0, 0));
    } else {
        resized = image.clone();
    }

    cv::dnn::Image2BlobParams params;
    params.datalayout = cv::dnn::DNN_LAYOUT_NHWC;
    params.ddepth = CV_32F;
    params.mean = cv::Scalar::all(0);
    params.scalefactor = cv::Scalar::all(1.0 / 255.0);
    params.size = inputSize;
    params.swapRB = true;
    params.paddingmode = cv::dnn::DNN_PMODE_NULL;

    PalmCrop result;
    result.processed = cv::dnn::blobFromImageWithParams(resized, params);
    result.topLeftBias = cv::Point2i(static_cast<int>(padBias.x / ratio),
                                     static_cast<int>(padBias.y / ratio));
    return result;
}

}  // namespace

PalmDetector::PalmDetector(const std::string& modelPath, float scoreThreshold,
                           float nmsThreshold)
    : modelPath_(modelPath),
      scoreThreshold_(scoreThreshold),
      nmsThreshold_(nmsThreshold),
      anchors_(loadPalmAnchors()) {
    net_ = cv::dnn::readNet(modelPath_);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    const auto outputNames = net_.getUnconnectedOutLayersNames();
    if (outputNames.size() != 2) {
        throw std::runtime_error("Palm model must expose two output tensors");
    }
}

std::vector<PalmDetection> PalmDetector::detect(const cv::Mat& bgrImage,
                                                int maxHands) {
    if (bgrImage.empty()) {
        return {};
    }

    const PalmCrop crop = preprocess(bgrImage, inputSize_);
    net_.setInput(crop.processed);

    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    const cv::Mat* boxBlob = nullptr;
    const cv::Mat* scoreBlob = nullptr;
    for (const cv::Mat& output : outputs) {
        if (output.total() == anchors_.size() * 18U) {
            boxBlob = &output;
        } else if (output.total() == anchors_.size()) {
            scoreBlob = &output;
        }
    }
    if (boxBlob == nullptr || scoreBlob == nullptr) {
        throw std::runtime_error("Unexpected palm model output shape");
    }

    const cv::Mat scores = scoreBlob->reshape(1, static_cast<int>(anchors_.size()));
    const cv::Mat boxes = boxBlob->reshape(1, static_cast<int>(anchors_.size()));
    const float scale = static_cast<float>(std::max(bgrImage.cols, bgrImage.rows));

    std::vector<float> candidateScores;
    std::vector<cv::Rect2f> candidateBoxes;
    std::vector<std::array<cv::Point2f, kPalmLandmarkCount>> candidateLandmarks;

    for (std::size_t i = 0; i < anchors_.size(); ++i) {
        const float logit = scores.at<float>(static_cast<int>(i), 0);
        const float score = 1.0F / (1.0F + std::exp(-logit));
        if (score <= scoreThreshold_) {
            continue;
        }

        const float* row = boxes.ptr<float>(static_cast<int>(i));
        const cv::Point2f cxyDelta(row[0] / inputSize_.width,
                                   row[1] / inputSize_.height);
        const cv::Point2f whDelta(row[2] / inputSize_.width,
                                  row[3] / inputSize_.height);
        const cv::Point2f anchor = anchors_[i];

        const cv::Point2f xy1(
            (cxyDelta.x - whDelta.x * 0.5F + anchor.x) * scale - crop.topLeftBias.x,
            (cxyDelta.y - whDelta.y * 0.5F + anchor.y) * scale - crop.topLeftBias.y);
        const cv::Point2f xy2(
            (cxyDelta.x + whDelta.x * 0.5F + anchor.x) * scale - crop.topLeftBias.x,
            (cxyDelta.y + whDelta.y * 0.5F + anchor.y) * scale - crop.topLeftBias.y);

        std::array<cv::Point2f, kPalmLandmarkCount> landmarks{};
        for (int j = 0; j < kPalmLandmarkCount; ++j) {
            const float dx = row[4 + j * 2] / inputSize_.width + anchor.x;
            const float dy = row[4 + j * 2 + 1] / inputSize_.height + anchor.y;
            landmarks[j] = cv::Point2f(dx * scale - crop.topLeftBias.x,
                                       dy * scale - crop.topLeftBias.y);
        }

        candidateScores.push_back(score);
        candidateBoxes.emplace_back(xy1, xy2);
        candidateLandmarks.push_back(landmarks);
    }

    if (candidateScores.empty()) {
        return {};
    }

    std::vector<cv::Rect> integerBoxes;
    integerBoxes.reserve(candidateBoxes.size());
    for (const cv::Rect2f& box : candidateBoxes) {
        integerBoxes.emplace_back(static_cast<int>(std::lround(box.x)),
                                  static_cast<int>(std::lround(box.y)),
                                  std::max(1, static_cast<int>(std::lround(box.width))),
                                  std::max(1, static_cast<int>(std::lround(box.height))));
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(integerBoxes, candidateScores, scoreThreshold_, nmsThreshold_, keep);

    std::vector<PalmDetection> detections;
    detections.reserve(keep.size());
    for (int index : keep) {
        PalmDetection detection;
        detection.box = candidateBoxes[static_cast<std::size_t>(index)];
        detection.landmarks = candidateLandmarks[static_cast<std::size_t>(index)];
        detection.score = candidateScores[static_cast<std::size_t>(index)];
        detections.push_back(detection);
    }

    std::sort(detections.begin(), detections.end(),
              [](const PalmDetection& lhs, const PalmDetection& rhs) {
                  return lhs.score > rhs.score;
              });

    // Suppress a lower-score box that mostly sits inside an accepted palm box.
    // Partially overlapping hands remain separate.
    std::vector<PalmDetection> uniqueDetections;
    uniqueDetections.reserve(detections.size());
    for (const PalmDetection& candidate : detections) {
        bool duplicate = false;
        for (const PalmDetection& accepted : uniqueDetections) {
            const cv::Rect2f intersection = candidate.box & accepted.box;
            const float smallerArea = std::min(candidate.box.area(), accepted.box.area());
            if (smallerArea > 0.0F && intersection.area() / smallerArea >= 0.70F) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            uniqueDetections.push_back(candidate);
        }
    }
    detections = std::move(uniqueDetections);

    if (maxHands >= 0 && detections.size() > static_cast<std::size_t>(maxHands)) {
        detections.resize(static_cast<std::size_t>(maxHands));
    }
    return detections;
}

}  // namespace aether
