#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/ParticleWorld.h"
#include "particles/SoftwareRenderer.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace aether::particles;
namespace gesture = aether::gesture;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double totalAbsoluteDifference(const cv::Mat& lhs, const cv::Mat& rhs) {
    cv::Mat difference;
    cv::absdiff(lhs, rhs, difference);
    const cv::Scalar channels = cv::sum(difference);
    return channels[0] + channels[1] + channels[2];
}

double maxAbsoluteDifference(const cv::Mat& lhs, const cv::Mat& rhs) {
    cv::Mat difference;
    cv::absdiff(lhs, rhs, difference);
    double maximum = 0.0;
    cv::minMaxIdx(difference.reshape(1), nullptr, &maximum);
    return maximum;
}

struct CloseProbe {
    std::uint32_t seed = 0;
    ProjectedPoint projected{};
};

// Scans 1-particle worlds for a particle that sits within half a metre of the
// camera plane: depth is far below the normal scene range, so the radius
// clamp, matte and clip paths all engage. The camera distance is chosen per
// probe so the depth window in front of / behind the person plane is wide
// enough to hit deterministically.
CloseProbe findCloseProbe(
    float cameraDistance,
    const std::function<bool(float rotatedZ, const ProjectedPoint&)>& accept) {
    Camera3D closeCamera;
    closeCamera.distance = cameraDistance;
    for (std::uint32_t seed = 1; seed < 20000; ++seed) {
        ParticleWorld candidate(1, seed);
        candidate.setCamera(closeCamera);
        const Particle& particle = candidate.particles().front();
        const float rotatedZ =
            candidate.camera().worldToCameraRotated(particle.position)[2];
        const ProjectedPoint projected = candidate.camera().project(
            particle.position, 320, 180);
        if (projected.visible && accept(rotatedZ, projected)) {
            return {seed, projected};
        }
    }
    throw std::runtime_error("could not find a deterministic extreme-close probe seed");
}

// The new bloom resize kernels must reproduce cv::resize exactly enough that
// the optimized chain keeps the stage-5 image; 1e-4 covers float rounding of
// either accumulation order while catching real border/mapping mistakes.
void testBloomResizeKernelsMatchOpenCv() {
    cv::RNG rng(0x5EED2026ULL);
    for (const cv::Size size : {cv::Size(320, 180), cv::Size(128, 96), cv::Size(64, 48)}) {
        cv::Mat source(size, CV_32FC3);
        rng.fill(source, cv::RNG::UNIFORM, 0.0, 8.0);
        cv::Mat reference;
        cv::resize(source, reference, size / 4, 0.0, 0.0, cv::INTER_AREA);
        cv::Mat downsampled;
        boxDownsample4x(source, downsampled);
        require(maxAbsoluteDifference(downsampled, reference) <= 1.0e-4,
                "boxDownsample4x diverged from cv::resize INTER_AREA");

        cv::Mat upsampleReference;
        cv::resize(downsampled, upsampleReference, size, 0.0, 0.0, cv::INTER_LINEAR);
        cv::Mat upsampled;
        bilinearUpsample4x(downsampled, upsampled);
        require(maxAbsoluteDifference(upsampled, upsampleReference) <= 1.0e-4,
                "bilinearUpsample4x diverged from cv::resize INTER_LINEAR");
    }
}

// A particle a few centimetres from the camera must still respect the person
// matte when it sits on the far side of the person plane, and must stay
// visible when it sits in front of it even under a fully opaque matte.
void testExtremeCloseOcclusion() {
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(28, 22, 18));
    SoftwareRenderer renderer;
    VisualTuning tuning;
    tuning.densityScale = 1.0F;
    tuning.particleSizeScale = 1.35F;
    tuning.bloomStrength = 0.0F;
    tuning.occlusionEnabled = true;
    Camera3D behindCamera;
    behindCamera.distance = 0.09F;
    Camera3D frontCamera;
    frontCamera.distance = 0.50F;

    // Behind the person plane (rotated z < 0) but extremely close: full matte
    // must hide it completely.
    const CloseProbe behind = findCloseProbe(0.09F, [](float rotatedZ, const ProjectedPoint& p) {
        return rotatedZ < 0.0F && p.depth > 0.08F && p.depth <= 0.50F &&
               p.screen.x > 12.0F && p.screen.x < 308.0F &&
               p.screen.y > 12.0F && p.screen.y < 168.0F;
    });
    ParticleWorld behindWorld(1, behind.seed);
    behindWorld.setCamera(behindCamera);
    require(behindWorld.camera().worldToCameraRotated(
                behindWorld.particles().front().position)[2] < 0.0F,
            "extreme-close probe seed is not on the far side of the person plane");

    const cv::Mat emptyMask;
    cv::Mat unmasked = base.clone();
    renderer.render(unmasked, behindWorld, tuning, emptyMask);
    require(totalAbsoluteDifference(base, unmasked) > 10.0,
            "extreme-close particle was clipped away entirely despite being visible");

    const cv::Mat fullMask(180, 320, CV_32FC1, cv::Scalar(1.0));
    cv::Mat masked = base.clone();
    renderer.render(masked, behindWorld, tuning, fullMask);
    require(totalAbsoluteDifference(base, masked) == 0.0,
            "an extreme-close particle behind the person leaked through the matte");

    // In front of the person plane: the matte must not hide near particles.
    const CloseProbe front = findCloseProbe(0.50F, [](float rotatedZ, const ProjectedPoint& p) {
        return rotatedZ > 0.0F && p.depth > 0.08F && p.depth <= 0.50F &&
               p.screen.x > 12.0F && p.screen.x < 308.0F &&
               p.screen.y > 12.0F && p.screen.y < 168.0F;
    });
    ParticleWorld frontWorld(1, front.seed);
    frontWorld.setCamera(frontCamera);
    require(frontWorld.camera().worldToCameraRotated(
                frontWorld.particles().front().position)[2] > 0.0F,
            "extreme-close front probe seed is not in front of the person plane");
    cv::Mat frontMasked = base.clone();
    renderer.render(frontMasked, frontWorld, tuning, fullMask);
    cv::Mat frontUnmasked = base.clone();
    renderer.render(frontUnmasked, frontWorld, tuning, emptyMask);
    require(totalAbsoluteDifference(frontMasked, frontUnmasked) == 0.0,
            "the matte changed an extreme-close particle in front of the person");
    require(totalAbsoluteDifference(base, frontUnmasked) > 10.0,
            "extreme-close front particle was not rendered");

    cv::Mat repeat = base.clone();
    renderer.render(repeat, behindWorld, tuning, emptyMask);
    require(totalAbsoluteDifference(repeat, unmasked) == 0.0,
            "extreme-close rendering is not deterministic across repeated frames");
}

// A fully offscreen particle inside the projection margin must be clipped to a
// no-op: the frame stays bit-identical and no sprite work leaks into view.
void testExtremeCloseOffscreenClipping() {
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(28, 22, 18));
    SoftwareRenderer renderer;
    VisualTuning tuning;
    tuning.densityScale = 1.0F;
    tuning.particleSizeScale = 1.35F;
    tuning.bloomStrength = 0.0F;
    tuning.occlusionEnabled = false;
    Camera3D closeCamera;
    closeCamera.distance = 0.50F;

    // Beyond the right/left frame edge but still "visible" to the projector
    // (within its 128 px margin): the sprite must clip to nothing.
    const CloseProbe offscreen = findCloseProbe(0.50F, [](float rotatedZ, const ProjectedPoint& p) {
        const bool beyondRight = p.screen.x > 342.0F && p.screen.x < 446.0F;
        const bool beyondLeft = p.screen.x < -22.0F && p.screen.x > -126.0F;
        return rotatedZ > 0.0F && p.depth > 0.08F && p.depth <= 0.50F &&
               (beyondRight || beyondLeft);
    });
    ParticleWorld world(1, offscreen.seed);
    world.setCamera(closeCamera);
    cv::Mat clipped = base.clone();
    renderer.render(clipped, world, tuning, cv::Mat{});
    require(totalAbsoluteDifference(base, clipped) == 0.0,
            "a fully offscreen extreme-close particle wrote pixels into the frame");

    cv::Mat repeat = base.clone();
    renderer.render(repeat, world, tuning, cv::Mat{});
    require(totalAbsoluteDifference(repeat, clipped) == 0.0,
            "offscreen clipping is not deterministic across repeated frames");
}

// A shockwave released right next to the camera produces an ROI larger than
// the frame: the clamped region must render the ring without artifacts and
// the person matte must still attenuate the far-side burst.
void testExtremeCloseShockwaveRoi() {
    SoftwareRenderer renderer;
    VisualTuning tuning;
    tuning.occlusionEnabled = true;
    Camera3D closeCamera;
    closeCamera.distance = 0.30F;
    const cv::Mat emptyMask;
    const cv::Mat fullMask(180, 320, CV_32FC1, cv::Scalar(1.0));

    ParticleWorld world(2400, 0xA37E2026U);
    world.setCamera(closeCamera);
    world.setPalmTargetWorld({0.0F, 0.0F, -0.10F}, true);
    gesture::GestureSnapshot snapshot;
    gesture::GestureEvent gather;
    gather.type = gesture::GestureEventType::RightGatherStarted;
    world.handleGestureEvents({gather}, snapshot);
    for (int i = 0; i < 75; ++i) {
        world.stepFixed();
    }
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(10, 12, 14));
    cv::Mat gathered = base.clone();
    renderer.render(gathered, world, tuning, emptyMask);

    gesture::GestureEvent release;
    release.type = gesture::GestureEventType::RightReleaseExplode;
    world.handleGestureEvents({release}, snapshot);
    for (int i = 0; i < 4; ++i) {
        world.stepFixed();
    }
    require(!world.shockwaves().empty() && world.shockwaves().front().active,
            "extreme-close release did not spawn an active shockwave");

    cv::Mat burst = base.clone();
    renderer.render(burst, world, tuning, emptyMask);
    require(totalAbsoluteDifference(burst, gathered) > 300.0,
            "the extreme-close shockwave frame did not measurably change on release");

    cv::Mat burstMasked = base.clone();
    renderer.render(burstMasked, world, tuning, fullMask);
    const cv::Scalar maskedBrightness = cv::sum(burstMasked);
    const cv::Scalar burstBrightness = cv::sum(burst);
    require(maskedBrightness[0] + maskedBrightness[1] + maskedBrightness[2] <
                burstBrightness[0] + burstBrightness[1] + burstBrightness[2],
            "the person matte did not attenuate the far-side extreme-close burst");

    cv::Mat repeat = base.clone();
    renderer.render(repeat, world, tuning, emptyMask);
    require(totalAbsoluteDifference(repeat, burst) == 0.0,
            "extreme-close shockwave ROI rendering is not deterministic");
}

}  // namespace

int main() {
    try {
        testBloomResizeKernelsMatchOpenCv();
        testExtremeCloseOcclusion();
        testExtremeCloseOffscreenClipping();
        testExtremeCloseShockwaveRoi();
        std::cout << "Close-range ROI tests passed: bloom resize kernels match OpenCV, "
                     "extreme-close occlusion, offscreen sprite clipping and "
                     "whole-frame shockwave ROI are deterministic.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Close-range ROI test failed: " << exception.what() << '\n';
        return 1;
    }
}
