#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/D3D11Renderer.h"
#include "particles/ParticleWorld.h"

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
    if (!condition) throw std::runtime_error(message);
}

gesture::GestureEvent event(gesture::GestureEventType type) {
    gesture::GestureEvent value;
    value.type = type;
    return value;
}

double difference(const cv::Mat& lhs, const cv::Mat& rhs) {
    cv::Mat delta;
    cv::absdiff(lhs, rhs, delta);
    const cv::Scalar sum = cv::sum(delta);
    return sum[0] + sum[1] + sum[2];
}

double brightness(const cv::Mat& image) {
    const cv::Scalar sum = cv::sum(image);
    return sum[0] + sum[1] + sum[2];
}

struct AmbientProbe {
    std::uint32_t seed = 0;
};

AmbientProbe findAmbientProbe(bool behind) {
    for (std::uint32_t seed = 1; seed < 5000; ++seed) {
        ParticleWorld candidate(1, seed);
        const Particle& particle = candidate.particles().front();
        const float rotatedZ = candidate.camera().worldToCameraRotated(particle.position)[2];
        if ((behind && rotatedZ > -0.08F) || (!behind && rotatedZ < 0.08F)) continue;
        const ProjectedPoint projected = candidate.camera().project(particle.position, 320, 180);
        if (projected.visible && projected.screen.x > 24 && projected.screen.x < 296 &&
            projected.screen.y > 24 && projected.screen.y < 156) return {seed};
    }
    throw std::runtime_error("could not find a deterministic ambient GPU probe");
}

void testOcclusionAndDepth(D3D11Renderer& renderer) {
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(28, 22, 18));
    VisualTuning tuning;
    tuning.occlusionEnabled = true;
    tuning.particleSizeScale = 1.35F;
    tuning.bloomStrength = 0.0F;
    ParticleWorld behind(1, findAmbientProbe(true).seed);
    const cv::Mat noMask;
    cv::Mat visible = base.clone();
    require(renderer.render(visible, behind, tuning, noMask), "GPU ambient frame failed");
    require(difference(base, visible) > 2.0, "GPU did not draw the ambient particle");

    const cv::Mat opaque(180, 320, CV_32FC1, cv::Scalar(1.0));
    cv::Mat hidden = base.clone();
    require(renderer.render(hidden, behind, tuning, opaque), "GPU masked frame failed");
    require(difference(base, hidden) < 3.0,
            "a background particle or its halo leaked through a full person matte on GPU");
    const cv::Mat half(180, 320, CV_32FC1, cv::Scalar(0.5));
    cv::Mat blended = base.clone();
    require(renderer.render(blended, behind, tuning, half), "GPU soft-mask frame failed");
    const double fullDifference = difference(base, visible);
    const double halfDifference = difference(base, blended);
    require(halfDifference > fullDifference * 0.22 && halfDifference < fullDifference * 0.78,
            "GPU soft matte did not blend background visibility smoothly");

    ParticleWorld front(1, findAmbientProbe(false).seed);
    cv::Mat foreground = base.clone();
    require(renderer.render(foreground, front, tuning, opaque), "GPU foreground frame failed");
    require(difference(base, foreground) > 2.0,
            "GPU incorrectly occluded a particle in front of the person");
}

void testBloomAndGrade(D3D11Renderer& renderer) {
    ParticleWorld world(60, 0xA37E2026U);
    world.setPalmTargetWorld({0.0F, 0.05F, 0.0F}, true);
    gesture::GestureSnapshot snapshot;
    world.handleGestureEvents({event(gesture::GestureEventType::RightGatherStarted)}, snapshot);
    for (int i = 0; i < 75; ++i) world.stepFixed();
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(10, 12, 14));
    const cv::Mat noMask;
    VisualTuning tuning;
    tuning.occlusionEnabled = false;
    tuning.bloomStrength = 0.0F;
    cv::Mat noBloom = base.clone();
    require(renderer.render(noBloom, world, tuning, noMask), "GPU no-bloom render failed");
    tuning.bloomStrength = 0.95F;
    cv::Mat bloom = base.clone();
    require(renderer.render(bloom, world, tuning, noMask), "GPU bloom render failed");
    require(difference(noBloom, bloom) > 500.0,
            "GPU emissive halo had no measurable effect");
    require(brightness(bloom) >= brightness(noBloom),
            "GPU Bloom reduced final energy instead of adding soft glow");

    D3D11Renderer::VideoGrade grade;
    grade.exposureEv = 0.35F;
    grade.enhancementStrength = 0.85F;
    const cv::Mat dark(180, 320, CV_8UC3, cv::Scalar(50, 62, 76));
    cv::Mat raw = dark.clone();
    cv::Mat graded = dark.clone();
    ParticleWorld empty(1, 1U);
    VisualTuning noParticles;
    noParticles.densityScale = 0.2F;
    noParticles.bloomStrength = 0.0F;
    // A fully opaque matte and zero-density-sized world still keep the camera
    // path observable; the exposure formula lifts the whole raw camera copy.
    require(renderer.render(raw, empty, noParticles, noMask), "GPU raw camera render failed");
    require(renderer.render(graded, empty, noParticles, noMask, grade), "GPU graded render failed");
    require(brightness(graded) > brightness(raw) * 1.12,
            "GPU video grade did not lift an underexposed camera frame");
}

}  // namespace

int main() {
    D3D11Renderer renderer;
    std::string error;
    if (!renderer.initialize(&error)) {
        std::cout << "D3D11 backend test skipped: " << error << '\n';
        return 0;
    }
    try {
        testOcclusionAndDepth(renderer);
        testBloomAndGrade(renderer);
        std::cout << "D3D11 backend tests passed on " << renderer.adapterName()
                  << ": soft occlusion, depth, emissive halo and GPU video grade.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "D3D11 backend test failed: " << exception.what() << '\n';
        return 1;
    }
}
