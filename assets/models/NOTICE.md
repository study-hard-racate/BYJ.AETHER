# Model Notice

The following FP32 ONNX models are downloaded from OpenCV Zoo and are distributed under the Apache 2.0 license:

- `palm_detection_mediapipe_2023feb.onnx`
  - Source: `opencv/opencv_zoo/models/palm_detection_mediapipe`
  - Source model: MediaPipe Handpose palm detector
- `handpose_estimation_mediapipe_2023feb.onnx`
  - Source: `opencv/opencv_zoo/models/handpose_estimation_mediapipe`
  - Source model: MediaPipe Handpose

The palm anchor table and preprocessing/postprocessing logic in `src/vision` are adapted from the Apache-2.0 OpenCV Zoo demos.

The following person-segmentation model is a locally patched OpenCV-compatible conversion and is distributed under the Apache 2.0 license:

- `selfie_segmentation_landscape.onnx`
  - Original model: MediaPipe Selfie Segmentation (landscape input `256x144`), Google MediaPipe, Apache-2.0.
  - ONNX conversion source: `keijiro/SelfieBarracuda`, `Packages/jp.keijiro.mediapipe.selfie/ONNX/selfie_segmentation_landscape.onnx` (also Apache-2.0).
  - Local modification: changed the three legacy ONNX `Upsample` mode attributes from `linear` to `bilinear` so OpenCV 4.10 DNN can import the graph. Network weights are unchanged.
  - Patched file SHA-256: `566ABA7E5DD91FDD5EACFF4AA9C14256F558D372AA2B683C6C021A7961A55BFF`.
  - Input/output used by AETHER: RGB `1x144x256x3` in `[0,1]`, person probability `1x144x256x1` in `[0,1]`.
