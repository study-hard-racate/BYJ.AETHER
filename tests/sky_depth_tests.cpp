#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/D3D11Renderer.h"
#include "particles/NebulaLook.h"
#include "particles/ParticleWorld.h"
#include "particles/SoftwareRenderer.h"
#include "render_metrics.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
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

double meanBrightness(const cv::Mat& image) {
    const cv::Scalar sum = cv::sum(image);
    return (sum[0] + sum[1] + sum[2]) / (3.0 * image.total());
}

double regionBrightness(const cv::Mat& image, int x0, int y0, int x1, int y1) {
    return meanBrightness(image(cv::Rect(x0, y0, x1 - x0, y1 - y0)));
}

double maxChannel(const look::Rgb& rgb) {
    return std::max({rgb.b, rgb.g, rgb.r});
}

void testSkyFieldProperties() {
    const float aspect = 1280.0F / 720.0F;
    double peak = 0.0;
    double sum = 0.0;
    int samples = 0;
    for (int y = 0; y < 72; ++y) {
        for (int x = 0; x < 128; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / 128.0F;
            const float v = (static_cast<float>(y) + 0.5F) / 72.0F;
            const look::Rgb rgb = look::skyDepthRgb(u, v, aspect, 0.0F, 0.0F);
            peak = std::max(peak, static_cast<double>(maxChannel(rgb)));
            sum += rgb.b + rgb.g + rgb.r;
            samples += 3;
        }
    }
    const double mean = sum / samples;
    std::cout << "sky field peak=" << peak << " mean=" << mean << '\n';
    require(peak > 0.025 && peak < 0.11,
            "deep-space sky field must be visible but stay near black");
    require(mean > 0.004 && mean < 0.05,
            "deep-space sky field average brightness out of range");

    const look::Rgb corner = look::skyDepthRgb(0.01F, 0.01F, aspect, 0.0F, 0.0F);
    const look::Rgb center = look::skyDepthRgb(0.30F, 0.35F, aspect, 0.0F, 0.0F);
    require(maxChannel(corner) < maxChannel(center) * 0.55,
            "vignette did not darken the frame corners relative to the nebula core");

    const float shift = look::kSkyParallax * 0.2094395F;
    double parallaxDelta = 0.0;
    for (int y = 0; y < 36; ++y) {
        for (int x = 0; x < 64; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / 64.0F;
            const float v = (static_cast<float>(y) + 0.5F) / 36.0F;
            const look::Rgb a = look::skyDepthRgb(u, v, aspect, 0.0F, 0.0F);
            const look::Rgb b = look::skyDepthRgb(u, v, aspect, shift, 0.0F);
            parallaxDelta += std::abs(a.b - b.b) + std::abs(a.g - b.g) + std::abs(a.r - b.r);
        }
    }
    parallaxDelta /= (36.0 * 64.0 * 3.0);
    std::cout << "sky parallax mean channel delta=" << parallaxDelta << '\n';
    require(parallaxDelta > 0.00005 && parallaxDelta < 0.015,
            "camera parallax must be subtle and bounded for the distant sky field");

    look::Rgb farColor{0.80F, 0.70F, 0.60F};
    float farEnergy = 1.0F;
    look::Rgb nearColor = farColor;
    float nearEnergy = 1.0F;
    look::applyAmbientDepth(farColor, farEnergy, -0.95F);
    look::applyAmbientDepth(nearColor, nearEnergy, 0.95F);
    require(farEnergy < nearEnergy,
            "atmospheric perspective did not dim distant ambient particles");
    require(farColor.b / std::max(0.001F, farColor.r) >
                nearColor.b / std::max(0.001F, nearColor.r),
            "atmospheric perspective did not cool distant ambient particles");
}

void testPureBlackBackdropIsolation() {
    SoftwareRenderer renderer;
    VisualTuning tuning;
    tuning.pureBlackBackground = true;
    tuning.bloomStrength = 0.0F;
    ParticleWorld world(1, 1U);
    // The single particle sits far from the centre probe region.
    const cv::Mat base(180, 320, CV_8UC3, cv::Scalar(28, 22, 18));
    const cv::Mat fullMask(180, 320, CV_32FC1, cv::Scalar(1.0));
    cv::Mat masked = base.clone();
    renderer.render(masked, world, tuning, fullMask);
    require(cv::norm(base, masked, cv::NORM_INF) == 0.0,
            "non-black camera frames must remain bit-identical under pure-black sky mode");

    const cv::Mat black(180, 320, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat skyOnly = black.clone();
    renderer.render(skyOnly, world, tuning, cv::Mat{});
    require(meanBrightness(skyOnly) > 0.5,
            "pure-black sky did not add a measurable deep-space field");
    require(regionBrightness(skyOnly, 0, 0, 32, 32) <
                regionBrightness(skyOnly, 60, 40, 140, 100),
            "pure-black sky lacks a centre-to-corner depth gradient");

    Camera3D yawCamera;
    yawCamera.yawRad = 0.2094395F;
    world.setCamera(yawCamera);
    cv::Mat shifted = black.clone();
    renderer.render(shifted, world, tuning, cv::Mat{});
    cv::Mat diff;
    cv::absdiff(skyOnly, shifted, diff);
    require(meanBrightness(diff) > 0.05 && meanBrightness(diff) < 6.0,
            "camera yaw did not produce a bounded distant-sky parallax shift");
}

void testBackendParityOnPureBlackSky(D3D11Renderer& gpu) {
    SoftwareRenderer cpu;
    VisualTuning tuning;
    tuning.bloomStrength = 0.0F;
    ParticleWorld world(600, 0xA37E2026U);
    world.advance(0.5);
    const cv::Mat black(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat cpuFrame = black.clone();
    cv::Mat gpuFrame = black.clone();
    cpu.render(cpuFrame, world, tuning, cv::Mat{});
    require(gpu.render(gpuFrame, world, tuning, cv::Mat{}, D3D11Renderer::VideoGrade{}),
            "GPU pure-black star sky render failed");
    const double cpuMean = meanBrightness(cpuFrame);
    const double gpuMean = meanBrightness(gpuFrame);
    const double mae = blurredMeanAbsoluteDifference(cpuFrame, gpuFrame);
    std::cout << "pure-black sky: mean CPU/GPU=" << cpuMean << "/" << gpuMean
              << " blurred MAE=" << mae << '\n';
    require(cpuMean > 0.5 && gpuMean > 0.5,
            "pure-black deep-space field missing on one backend");
    require(std::abs(cpuMean - gpuMean) < 2.0 && mae < 4.0,
            "CPU and GPU deep-space sky fields diverged");
}

void testThreeDepthLayers() {
    // Layer ratios: far is the densest, mid is moderate, near is sparse.
    ParticleWorld world(4000, 0xA37E2026U);
    int far = 0;
    int mid = 0;
    int near = 0;
    double farZ = 0.0;
    double midZ = 0.0;
    double nearZ = 0.0;
    for (const Particle& particle : world.particles()) {
        const float z = particle.ambientHome[2];
        switch (particle.visualRole) {
            case ParticleVisualRole::AmbientDust:
                ++far;
                farZ += z;
                break;
            case ParticleVisualRole::AmbientMist:
                ++mid;
                midZ += z;
                break;
            case ParticleVisualRole::AmbientBokeh:
            case ParticleVisualRole::AmbientStar:
                ++near;
                nearZ += z;
                break;
            default:
                break;
        }
    }
    std::cout << "star layers: far=" << far << " mid=" << mid << " near=" << near << '\n';
    require(far > mid && mid > near && near > 0,
            "far/mid/near star counts must decrease with depth");
    require(near < 4000 * 0.06, "near star layer is too crowded");
    require(farZ / far < midZ / mid && midZ / mid < nearZ / near,
            "far/mid/near depth bands are not separated");

    // Brightness, size and colour temperature are separated across layers.
    const look::RoleStyle farStyle = look::roleStyle(ParticleVisualRole::AmbientDust, 0.5F, 0.0F);
    const look::RoleStyle midStyle = look::roleStyle(ParticleVisualRole::AmbientMist, 0.5F, 0.0F);
    const look::RoleStyle nearStyle = look::roleStyle(ParticleVisualRole::AmbientBokeh, 0.5F, 0.0F);
    require(farStyle.energy < midStyle.energy && midStyle.energy < nearStyle.energy,
            "star layer brightness must increase from far to near");
    const float bokehLimit = look::kAmbientBokehRadiusPx;
    require(look::ambientRadiusLimit(ParticleVisualRole::AmbientDust, bokehLimit) <
                look::ambientRadiusLimit(ParticleVisualRole::AmbientMist, bokehLimit) &&
            look::ambientRadiusLimit(ParticleVisualRole::AmbientMist, bokehLimit) <
                look::ambientRadiusLimit(ParticleVisualRole::AmbientBokeh, bokehLimit),
            "star layer radius caps must increase from far to near");
    require(farStyle.color.b > farStyle.color.r + 0.20F,
            "far star layer must be cool blue");
    require(std::abs(midStyle.color.b - midStyle.color.r) < 0.05F,
            "mid star layer must be neutral white");
    require(nearStyle.color.r > nearStyle.color.g + 0.08F,
            "near star layer must be slightly warm");
    require(look::kNearStarHaloEnergy > 0.0F && look::kNearStarHaloEnergy < 0.20F,
            "near star halo must be soft, not dominant");
}

// A single near star must show a cross flare and halo on both backends.
void testNearStarFlareOnBackend(const char* label, cv::Mat& frame,
                                const ParticleWorld& near,
                                const std::function<void(cv::Mat&)>& render) {
    frame.setTo(cv::Scalar::all(0));
    render(frame);
    const Camera3D camera = near.camera();
    const ProjectedPoint center =
        camera.project(near.particles().front().position, frame.cols, frame.rows);
    require(center.visible, "near-star probe is off screen");
    const int cx = static_cast<int>(std::lround(center.screen.x));
    const int cy = static_cast<int>(std::lround(center.screen.y));
    const float radiusPx = near.particles().front().sizeWorld * camera.focalLength(frame.rows) /
                           center.depth;
    // Probe the first ray dot, where the cross spike is strongest, against the
    // diagonal at the same radius (halo + sky field only).
    const int rayOffset = static_cast<int>(std::lround(
        radiusPx * look::kNearStarRayDistance[0]));
    const int haloOffset = static_cast<int>(std::lround(radiusPx * 0.80F));
    const auto pixel = [&](int x, int y) {
        const cv::Vec3b& bgr = frame.at<cv::Vec3b>(y, x);
        return static_cast<double>(bgr[0]) + bgr[1] + bgr[2];
    };
    const auto neighborhoodMax = [&](int x, int y) {
        double best = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                best = std::max(best, pixel(x + dx, y + dy));
            }
        }
        return best;
    };
    const double axis = std::max({neighborhoodMax(cx - rayOffset, cy),
                                  neighborhoodMax(cx + rayOffset, cy),
                                  neighborhoodMax(cx, cy - rayOffset),
                                  neighborhoodMax(cx, cy + rayOffset)});
    const double diagonal = neighborhoodMax(cx + rayOffset, cy + rayOffset);
    const double halo = neighborhoodMax(cx + haloOffset, cy + haloOffset);
    std::cout << label << " near star: ray=" << axis << " diagonal=" << diagonal
              << " halo=" << halo << '\n';
    require(axis > diagonal * 1.8 && axis > 40.0,
            "near star cross flare is missing or not axis-aligned");
    require(halo > diagonal, "near star soft halo is missing");
}

void testNearStarFlare(D3D11Renderer* gpu) {
    SoftwareRenderer cpu;
    VisualTuning tuning;
    tuning.bloomStrength = 0.0F;
    cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
    // Recreate the one-particle world inside the callback so the probe matches.
    int seed = 0;
    for (std::uint32_t candidate = 1; candidate < 8000; ++candidate) {
        ParticleWorld probe(1, candidate);
        if (probe.particles().front().visualRole == ParticleVisualRole::AmbientBokeh &&
            probe.particles().front().ambientHome[2] > 0.35F) {
            seed = static_cast<int>(candidate);
            break;
        }
    }
    require(seed > 0, "could not find a deterministic near-star probe seed");
    ParticleWorld near(1, static_cast<std::uint32_t>(seed));
    testNearStarFlareOnBackend("CPU", frame, near, [&](cv::Mat& image) {
        cpu.render(image, near, tuning, cv::Mat{});
    });
    if (gpu != nullptr) {
        testNearStarFlareOnBackend("GPU", frame, near, [&](cv::Mat& image) {
            require(gpu->render(image, near, tuning, cv::Mat{}, D3D11Renderer::VideoGrade{}),
                    "GPU near-star render failed");
        });
    }
}

void testEnergyParticleDepth() {
    // Neutral at the palm / burst plane so the gathered warm core is preserved.
    float neutralSize = 1.0F;
    float neutralBright = 1.0F;
    look::applyEnergyDepth(0.0F, neutralSize, neutralBright);
    require(std::abs(neutralSize - 1.0F) < 0.02F &&
                std::abs(neutralBright - 1.0F) < 0.04F,
            "energy depth must be neutral at the burst plane");

    float nearSize = 1.0F;
    float nearBright = 1.0F;
    float farSize = 1.0F;
    float farBright = 1.0F;
    look::applyEnergyDepth(0.90F, nearSize, nearBright);
    look::applyEnergyDepth(-0.90F, farSize, farBright);
    require(nearSize > neutralSize && neutralSize > farSize,
            "near energy particles must be larger than far ones");
    require(nearBright > neutralBright && neutralBright > farBright,
            "near energy particles must be brighter than far ones");
    require(farSize > 0.6F && nearSize < 1.4F && farBright > 0.6F && nearBright < 1.4F,
            "energy depth gain is too aggressive");

    // Shockwave shell split grows with expansion but stays shallow.
    require(look::shockwaveShellOffset(0.0F, 0.9F) == 0.0F,
            "shockwave depth split must start at zero");
    const float mid = look::shockwaveShellOffset(0.5F, 0.9F);
    const float late = look::shockwaveShellOffset(1.0F, 0.9F);
    require(mid > 0.0F && late > mid && late < 0.20F,
            "shockwave depth split must grow gently with expansion");
}

void testEnergyDepthBackendParity(D3D11Renderer& gpu) {
    ParticleWorld world(600, 0xA37E2026U);
    world.setPalmTargetWorld({0.0F, 0.08F, 0.0F}, true);
    gesture::GestureSnapshot snapshot;
    gesture::GestureEvent gather;
    gather.type = gesture::GestureEventType::RightGatherStarted;
    world.handleGestureEvents({gather}, snapshot);
    for (int i = 0; i < 90; ++i) world.stepFixed();
    gesture::GestureEvent release;
    release.type = gesture::GestureEventType::RightReleaseExplode;
    world.handleGestureEvents({release}, snapshot);
    for (int i = 0; i < 4; ++i) world.stepFixed();

    VisualTuning tuning;
    const cv::Mat black(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat cpuFrame = black.clone();
    cv::Mat gpuFrame = black.clone();
    SoftwareRenderer cpu;
    cpu.render(cpuFrame, world, tuning, cv::Mat{});
    require(gpu.render(gpuFrame, world, tuning, cv::Mat{}, D3D11Renderer::VideoGrade{}),
            "GPU depth-cued burst render failed");
    const double mae = blurredMeanAbsoluteDifference(cpuFrame, gpuFrame);
    std::cout << "energy burst CPU/GPU blurred MAE=" << mae
              << " rings=" << gpu.lastStats().rings << '\n';
    require(mae < 18.0, "energy particle depth diverged between backends");
    require(gpu.lastStats().rings == 2,
            "shockwave depth layering changed the core+halo ring count");
}

void testDustVeilGradient() {
    // Two ends of the band: violet on one side, cyan on the other.
    const look::Rgb violet = look::skyDustRgb(-1.4F, 0.0F);
    const look::Rgb cyan = look::skyDustRgb(1.4F, 0.0F);
    require(violet.r > violet.g + 0.010F,
            "violet end of the dust veil is not red-dominant over green");
    require(cyan.g > cyan.r + 0.010F,
            "cyan end of the dust veil is not green-dominant over red");
    // Blue is the shared base so the gradient never neutralises into grey.
    const auto saturation = [](const look::Rgb& rgb) {
        const float hi = std::max({rgb.b, rgb.g, rgb.r});
        const float lo = std::min({rgb.b, rgb.g, rgb.r});
        return hi - lo;
    };
    for (float bu = -1.6F; bu <= 1.6F; bu += 0.2F) {
        const look::Rgb rgb = look::skyDustRgb(bu, 0.0F);
        require(rgb.b >= std::max(rgb.r, rgb.g) - 0.002F,
                "dust veil lost its blue base along the gradient");
        require(saturation(rgb) > 0.003F,
                "dust veil collapsed into neutral grey");
    }
    // Low contrast: even at the band centre the veil stays near black, and the
    // complete sky field (band + lobes + veil) keeps its black-sky ceiling.
    require(std::max({violet.b, violet.g, violet.r}) < 0.05F &&
                std::max({cyan.b, cyan.g, cyan.r}) < 0.05F,
            "dust veil is too bright for a low-contrast backdrop");
    const float aspect = 1280.0F / 720.0F;
    double peak = 0.0;
    int covered = 0;
    const int samples = 64 * 36;
    for (int y = 0; y < 36; ++y) {
        for (int x = 0; x < 64; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / 64.0F;
            const float v = (static_cast<float>(y) + 0.5F) / 36.0F;
            const look::Rgb rgb = look::skyDepthRgb(u, v, aspect, 0.0F, 0.0F);
            peak = std::max(peak, static_cast<double>(maxChannel(rgb)));
            const float bu = look::kSkyBandCos * ((u * 2.0F - 1.0F) * aspect) -
                             look::kSkyBandSin * (v * 2.0F - 1.0F);
            const float bv = look::kSkyBandSin * ((u * 2.0F - 1.0F) * aspect) +
                             look::kSkyBandCos * (v * 2.0F - 1.0F);
            if (maxChannel(look::skyDustRgb(bu, bv)) > 0.004F) ++covered;
        }
    }
    require(peak < 0.14, "combined sky field is too bright for a pure-black sky");
    require(covered > samples * 0.40, "dust veil does not cover a broad area");
}

void testBreathingAndNearDrift() {
    require(look::kTwinkleAmplitude > 0.02F && look::kTwinkleAmplitude < 0.16F,
            "star breathing amplitude must be small");
    require(look::kTwinkleFarRate < 0.8F && look::kTwinkleNearRate < 0.8F,
            "star breathing must be slow");
    require(look::kNearDriftRate < 0.4F,
            "near-star drift must be extremely slow");

    // Breathing stays within a narrow band around base brightness for every layer.
    for (ParticleVisualRole role : {ParticleVisualRole::AmbientDust,
                                    ParticleVisualRole::AmbientMist,
                                    ParticleVisualRole::AmbientBokeh,
                                    ParticleVisualRole::AmbientStar}) {
        for (float t = 0.0F; t < 40.0F; t += 0.25F) {
            for (float phase : {0.0F, 1.7F, 3.9F, 5.6F}) {
                const float breath = look::ambientBreath(t, phase, role);
                require(breath > 1.0F - look::kTwinkleAmplitude - 1.0e-5F &&
                            breath < 1.0F + look::kTwinkleAmplitude + 1.0e-5F,
                        "star breathing exceeded its small amplitude");
            }
        }
    }
    // Random phase decorrelates neighbours at the same scene time.
    const float a = look::ambientBreath(3.0F, 0.4F, ParticleVisualRole::AmbientDust);
    const float b = look::ambientBreath(3.0F, 3.6F, ParticleVisualRole::AmbientDust);
    require(std::abs(a - b) > 0.05F,
            "random twinkle phases did not decorrelate star brightness");

    // Near stars drift very slowly compared to their brightness cycle; over a
    // short interval the position change stays tiny and monotonic in rate.
    ParticleWorld world(1200, 0xA37E2026U);
    std::size_t probeIndex = world.particles().size();
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        const ParticleVisualRole role = world.particles()[i].visualRole;
        if (role == ParticleVisualRole::AmbientBokeh ||
            role == ParticleVisualRole::AmbientStar) {
            probeIndex = i;
            break;
        }
    }
    require(probeIndex < world.particles().size(), "no near stars in the probe world");
    // Settle one frame so the initial ambientHome depth assignment is behind us.
    world.stepFixed();
    const cv::Vec3f before = world.particles()[probeIndex].position;
    for (int i = 0; i < 60; ++i) world.stepFixed();
    const cv::Vec3f after = world.particles()[probeIndex].position;
    const float nearMoved = cv::norm(after - before);
    std::cout << "near star 1s drift=" << nearMoved << '\n';
    require(nearMoved > 1.0e-4F && nearMoved < 0.20F,
            "near-star drift is either absent or too fast");

    // Rendered over time: breathing must change individual star intensities
    // while keeping the overall sky mean steady (no strobing / pumping).
    SoftwareRenderer renderer;
    VisualTuning tuning;
    tuning.bloomStrength = 0.0F;
    const cv::Mat black(360, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat early = black.clone();
    renderer.render(early, world, tuning, cv::Mat{});
    for (int i = 0; i < 120; ++i) world.stepFixed();
    cv::Mat later = black.clone();
    renderer.render(later, world, tuning, cv::Mat{});
    cv::Mat frameDiff;
    cv::absdiff(early, later, frameDiff);
    const double meanDelta = std::abs(meanBrightness(early) - meanBrightness(later));
    std::cout << "breathing pixel diff=" << meanBrightness(frameDiff)
              << " mean shift=" << meanDelta << '\n';
    require(meanBrightness(frameDiff) > 0.05,
            "star breathing produced no visible change over time");
    require(meanDelta < 0.50, "star breathing pumped the overall sky brightness");
}

void testParallaxDampingAndWeights() {
    require(look::kParallaxFarWeight < look::kParallaxMidWeight &&
                look::kParallaxMidWeight < look::kParallaxNearWeight,
            "parallax layer weights must increase from far to near");
    require(look::kParallaxFreezeViewGain > look::kParallaxViewGain,
            "freeze orbit must follow the view more strongly");
    require(look::kParallaxReturnTau > look::kParallaxFollowTau,
            "parallax must settle back more slowly than it follows");

    // Reverse drift: positive hand velocity / view yaw yields negative offset.
    look::ParallaxState state;
    for (int i = 0; i < 20; ++i) {
        look::updateParallax(state, 1.0F / 60.0F, 1.0F, 0.5F, 0.0F, 0.0F, false);
    }
    require(state.x < 0.0F && state.y < 0.0F,
            "hand motion must drive a reverse parallax drift");
    require(std::abs(state.x) <= 1.0F && std::abs(state.y) <= 1.0F,
            "parallax offset must stay bounded and restrained");

    // Once the hand stops, the offset decays monotonically back to zero without
    // overshoot or oscillation.
    float previous = std::abs(state.x);
    for (int i = 0; i < 60; ++i) {
        look::updateParallax(state, 1.0F / 60.0F, 0.0F, 0.0F, 0.0F, 0.0F, false);
        require(std::abs(state.x) <= previous + 1.0e-6F,
                "parallax return jittered or overshot");
        previous = std::abs(state.x);
    }
    require(previous < 0.08F, "parallax did not settle back toward centre");

    // Freeze orbit steers the view term more strongly than the live mode.
    look::ParallaxState live;
    look::ParallaxState frozen;
    for (int i = 0; i < 20; ++i) {
        look::updateParallax(live, 1.0F / 60.0F, 0.0F, 0.0F, 0.18F, 0.0F, false);
        look::updateParallax(frozen, 1.0F / 60.0F, 0.0F, 0.0F, 0.18F, 0.0F, true);
    }
    require(std::abs(frozen.x) > std::abs(live.x) * 1.3F,
            "freeze pinch-drag view did not amplify parallax");
}

void testParticleWorldParallaxIntegration() {
    ParticleWorld world(400, 0xA37E2026U);
    // Two frames with a moving palm must produce a nonzero offset.
    world.setPalmTargetWorld({0.0F, 0.0F, 0.0F}, true);
    world.advance(1.0 / 60.0);
    for (int i = 0; i < 8; ++i) {
        world.setPalmTargetWorld({0.08F * (i + 1), 0.0F, 0.0F}, true);
        world.advance(1.0 / 60.0);
    }
    const float moving = world.parallax().x;
    require(moving < -0.02F, "palm motion did not drive particle-world parallax");
    // Palm holds still: offset eases back toward zero without a jump.
    for (int i = 0; i < 60; ++i) {
        world.setPalmTargetWorld({0.64F, 0.0F, 0.0F}, true);
        world.advance(1.0 / 60.0);
    }
    require(std::abs(world.parallax().x) < std::abs(moving) * 0.5F,
            "still palm did not let parallax settle back");

    // Frozen orbit: camera yaw steers parallax even while particles are held.
    world.setFrozen(true);
    Camera3D camera = world.camera();
    camera.yawRad = 0.18F;
    world.setCamera(camera);
    for (int i = 0; i < 20; ++i) world.advance(1.0 / 60.0);
    require(world.parallax().x < -0.05F,
            "frozen view orbit did not drive parallax while frozen");
}

void testParallaxRenderingAndBackendParity(D3D11Renderer* gpu,
                                           const std::string& outputDir) {
    ParticleWorld world(600, 0xA37E2026U);
    world.advance(0.5);
    VisualTuning tuning;
    tuning.bloomStrength = 0.0F;
    const cv::Mat black(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));

    SoftwareRenderer cpu;
    cv::Mat neutral = black.clone();
    cpu.render(neutral, world, tuning, cv::Mat{});

    Camera3D camera = world.camera();
    camera.yawRad = 0.18F;
    world.setCamera(camera);
    world.setFrozen(true);
    for (int i = 0; i < 24; ++i) world.advance(1.0 / 60.0);
    require(std::abs(world.parallax().x) > 0.05F,
            "render probe did not produce a visible parallax offset");

    cv::Mat cpuShifted = black.clone();
    cpu.render(cpuShifted, world, tuning, cv::Mat{});
    cv::Mat diff;
    cv::absdiff(neutral, cpuShifted, diff);
    require(meanBrightness(diff) > 0.10,
            "parallax did not measurably shift the star layers");
    if (!outputDir.empty()) {
        cv::imwrite(outputDir + "/parallax_neutral.jpg", neutral);
        cv::imwrite(outputDir + "/parallax_shifted.jpg", cpuShifted);
    }

    if (gpu != nullptr) {
        cv::Mat gpuShifted = black.clone();
        require(gpu->render(gpuShifted, world, tuning, cv::Mat{}, D3D11Renderer::VideoGrade{}),
                "GPU parallax render failed");
        const double mae = blurredMeanAbsoluteDifference(cpuShifted, gpuShifted);
        std::cout << "parallax CPU/GPU blurred MAE=" << mae << '\n';
        require(mae < 4.0, "CPU and GPU parallax frames diverged");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string outputDir = argc > 1 ? std::string(argv[1]) : std::string();
    try {
        testSkyFieldProperties();
        testPureBlackBackdropIsolation();
        testThreeDepthLayers();
        testDustVeilGradient();
        testEnergyParticleDepth();
        testBreathingAndNearDrift();
        testParallaxDampingAndWeights();
        testParticleWorldParallaxIntegration();
        D3D11Renderer gpu;
        std::string error;
        if (gpu.initialize(&error)) {
            testBackendParityOnPureBlackSky(gpu);
            testNearStarFlare(&gpu);
            testParallaxRenderingAndBackendParity(&gpu, outputDir);
            testEnergyDepthBackendParity(gpu);
            std::cout << "Sky depth tests passed on " << gpu.adapterName() << '\n';
        } else {
            testNearStarFlare(nullptr);
            testParallaxRenderingAndBackendParity(nullptr, outputDir);
            std::cout << "D3D11 unavailable, CPU sky depth checks passed: " << error << '\n';
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Sky depth test failed: " << exception.what() << '\n';
        return 1;
    }
}
