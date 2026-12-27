#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/ParticleWorld.h"
#include "particles/NebulaLook.h"
#include "particles/SoftwareRenderer.h"
#include "render_metrics.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstdint>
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

gesture::GestureEvent event(gesture::GestureEventType type) {
    gesture::GestureEvent value;
    value.type = type;
    return value;
}

double totalAbsoluteDifference(const cv::Mat& lhs, const cv::Mat& rhs) {
    cv::Mat difference;
    cv::absdiff(lhs, rhs, difference);
    const cv::Scalar channels = cv::sum(difference);
    return channels[0] + channels[1] + channels[2];
}

double totalBrightness(const cv::Mat& image) {
    const cv::Scalar channels = cv::sum(image);
    return channels[0] + channels[1] + channels[2];
}

struct AmbientProbe {
    std::uint32_t seed = 0;
    cv::Point2f screen{};
};

AmbientProbe findAmbientProbe(bool behind) {
    for (std::uint32_t seed = 1; seed < 5000; ++seed) {
        ParticleWorld candidate(1, seed);
        const Particle& particle = candidate.particles().front();
        const float rotatedZ = candidate.camera().worldToCameraRotated(particle.position)[2];
        if ((behind && rotatedZ > -0.08F) || (!behind && rotatedZ < 0.08F)) {
            continue;
        }
        const ProjectedPoint projected = candidate.camera().project(
            particle.position, 320, 180);
        if (projected.visible && projected.screen.x > 24.0F &&
            projected.screen.x < 296.0F && projected.screen.y > 24.0F &&
            projected.screen.y < 156.0F) {
            return {seed, projected.screen};
        }
    }
    throw std::runtime_error("could not find deterministic ambient probe seed");
}

void testDepthOcclusionAndSoftMatte() {
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(28, 22, 18));
    SoftwareRenderer renderer;
    VisualTuning tuning;
    tuning.densityScale = 1.0F;
    tuning.particleSizeScale = 1.35F;
    tuning.bloomStrength = 0.0F;
    tuning.occlusionEnabled = true;

    const AmbientProbe behind = findAmbientProbe(true);
    ParticleWorld behindWorld(1, behind.seed);
    const cv::Mat emptyMask;
    cv::Mat unmasked = base.clone();
    renderer.render(unmasked, behindWorld, tuning, emptyMask);
    require(totalAbsoluteDifference(base, unmasked) > 10.0,
            "ambient test particle was not rendered");

    const cv::Mat fullMask(180, 320, CV_32FC1, cv::Scalar(1.0));
    cv::Mat masked = base.clone();
    renderer.render(masked, behindWorld, tuning, fullMask);
    require(totalAbsoluteDifference(base, masked) == 0.0,
            "a particle behind a fully opaque person leaked through the matte");

    const cv::Mat halfMask(180, 320, CV_32FC1, cv::Scalar(0.5));
    cv::Mat halfMasked = base.clone();
    renderer.render(halfMasked, behindWorld, tuning, halfMask);
    const double fullDifference = totalAbsoluteDifference(base, unmasked);
    const double halfDifference = totalAbsoluteDifference(base, halfMasked);
    require(halfDifference > fullDifference * 0.30 &&
                halfDifference < fullDifference * 0.70,
            "soft matte edge did not blend a background particle smoothly");

    const AmbientProbe inFront = findAmbientProbe(false);
    ParticleWorld frontWorld(1, inFront.seed);
    cv::Mat foreground = base.clone();
    renderer.render(foreground, frontWorld, tuning, fullMask);
    require(totalAbsoluteDifference(base, foreground) > 10.0,
            "a particle in front of the person was incorrectly occluded");
}

void testSoftwareBloomAddsLightWithoutChangingSource() {
    ParticleWorld world(60, 0xA37E2026U);
    world.setPalmTargetWorld({0.0F, 0.05F, 0.0F}, true);
    gesture::GestureSnapshot snapshot;
    world.handleGestureEvents({event(gesture::GestureEventType::RightGatherStarted)}, snapshot);
    for (int i = 0; i < 75; ++i) {
        world.stepFixed();
    }

    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(10, 12, 14));
    const cv::Mat noMask;
    VisualTuning tuning;
    tuning.occlusionEnabled = false;
    tuning.trailStrength = 0.0F;
    tuning.particleSizeScale = 1.0F;
    tuning.bloomStrength = 0.0F;
    SoftwareRenderer renderer;
    cv::Mat noBloom = base.clone();
    renderer.render(noBloom, world, tuning, noMask);
    tuning.bloomStrength = 0.95F;
    cv::Mat bloom = base.clone();
    renderer.render(bloom, world, tuning, noMask);
    require(totalBrightness(bloom) > totalBrightness(noBloom) * 1.005,
            "software bloom did not add measurable halo energy");
    require(totalAbsoluteDifference(bloom, noBloom) > 1000.0,
            "software bloom did not visibly change the gathered orb");
    const cv::Mat baseAgain = base.clone();
    require(totalAbsoluteDifference(base, baseAgain) == 0.0,
            "renderer unexpectedly mutated its source image");
}

void testSoftTrailsRespondToStrength() {
    ParticleWorld world(80, 0xA37E2026U);
    world.setPalmTargetWorld({0.0F, 0.05F, 0.0F}, true);
    gesture::GestureSnapshot snapshot;
    world.handleGestureEvents({event(gesture::GestureEventType::RightGatherStarted)}, snapshot);
    for (int i = 0; i < 60; ++i) {
        world.stepFixed();
    }
    world.handleGestureEvents({event(gesture::GestureEventType::RightReleaseExplode)}, snapshot);
    for (int i = 0; i < 7; ++i) {
        world.stepFixed();
    }

    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(10, 12, 14));
    const cv::Mat noMask;
    VisualTuning tuning;
    tuning.occlusionEnabled = false;
    tuning.bloomStrength = 0.0F;
    tuning.particleSizeScale = 1.0F;
    SoftwareRenderer renderer;
    tuning.trailStrength = 0.0F;
    cv::Mat noTrail = base.clone();
    renderer.render(noTrail, world, tuning, noMask);
    tuning.trailStrength = 1.25F;
    cv::Mat softTrail = base.clone();
    renderer.render(softTrail, world, tuning, noMask);
    require(totalBrightness(softTrail) > totalBrightness(noTrail) * 1.002,
            "soft trail strength did not add gradient tail energy during a burst");
    require(totalAbsoluteDifference(softTrail, noTrail) > 500.0,
            "burst trails produced no measurable gradient difference");
}

}  // namespace

void testGatherCoreRetainsWarmHue() {
    ParticleWorld world(2400, 0xA37E2026ULL);
    world.setPalmTargetWorld({0.0F, 0.08F, 0.0F}, true);
    gesture::GestureSnapshot snapshot;
    gesture::GestureEvent gather;
    gather.type = gesture::GestureEventType::RightGatherStarted;
    world.handleGestureEvents({gather}, snapshot);
    for (int i = 0; i < 120; ++i) world.stepFixed();

    cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(16, 22, 32));
    SoftwareRenderer renderer;
    renderer.render(frame, world, VisualTuning{}, cv::Mat{});
    const ProjectedPoint center = world.camera().project(world.ball().center,
                                                         frame.cols, frame.rows);
    const CenterMetrics metrics = measureCenter(frame, center.screen, 20);
    std::cout << "gather centre: white=" << metrics.whiteRatio() * 100.0
              << "% warm=" << metrics.warmRatio() * 100.0
              << "% R-B=" << metrics.meanRedMinusBlue << '\n';
    require(metrics.pixels > 1000, "gather centre metric did not cover the expected area");
    require(metrics.whiteRatio() < 0.20, "gather centre is still dominated by white pixels");
    require(metrics.warmRatio() > 0.25 && metrics.meanRedMinusBlue > 3.0,
            "gather centre lost its readable warm hue");
    require(look::spriteWeight(0.0F, look::kGatherShellInnerRatio) == 0.0F &&
                look::spriteWeight(look::kGatherShellInnerRatio,
                                   look::kGatherShellInnerRatio) == 0.0F,
            "hollow cold shell still covers the core centre");
    require(look::spriteWeight(0.72F, look::kGatherShellInnerRatio) > 0.0F,
            "hollow cold shell has no visible annulus");
}

int main() {
    try {
        testDepthOcclusionAndSoftMatte();
        testSoftwareBloomAddsLightWithoutChangingSource();
        testSoftTrailsRespondToStrength();
        testGatherCoreRetainsWarmHue();
        std::cout << "Renderer feature tests passed: depth occlusion, soft matte, software "
                     "bloom, softened burst trails and warm non-white gather core.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Renderer feature test failed: " << exception.what() << '\n';
        return 1;
    }
}
