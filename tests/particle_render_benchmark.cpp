#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/ParticleWorld.h"
#include "particles/SoftwareRenderer.h"
#include "particles/VisualSettings.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
namespace gesture = aether::gesture;
using namespace aether::particles;

gesture::GestureEvent makeEvent(gesture::GestureEventType type) {
    gesture::GestureEvent event;
    event.type = type;
    return event;
}

struct Result {
    double meanMs = 0.0;
    double p95Ms = 0.0;
    double fps = 0.0;
};

Result measure(const std::string& name, int frames, cv::Mat& image,
               ParticleWorld& world, const SoftwareRenderer& renderer,
               const VisualTuning& tuning, const cv::Mat& personMask,
               const std::string& snapshotPath = {}, int snapshotFrame = -1) {
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(frames));
    image.setTo(cv::Scalar(32, 22, 16));
    renderer.render(image, world, tuning, personMask);
    for (int i = 0; i < frames; ++i) {
        image.setTo(cv::Scalar(32, 22, 16));
        world.advance(1.0 / 30.0);
        const auto start = Clock::now();
        renderer.render(image, world, tuning, personMask);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        times.push_back(ms);
        if (!snapshotPath.empty() && (i == snapshotFrame || (snapshotFrame < 0 && i == frames - 1))) {
            cv::imwrite(snapshotPath, image);
        }
    }
    std::sort(times.begin(), times.end());
    double sum = 0.0;
    for (double value : times) {
        sum += value;
    }
    Result result;
    result.meanMs = sum / static_cast<double>(times.size());
    result.p95Ms = times[static_cast<std::size_t>(std::ceil(0.95 * (times.size() - 1)))];
    result.fps = 1000.0 / result.meanMs;
    std::cout << std::left << std::setw(22) << name << std::right
              << " mean=" << std::fixed << std::setprecision(2) << std::setw(7) << result.meanMs
              << " ms p95=" << std::setw(7) << result.p95Ms
              << " ms  ~" << std::setw(6) << result.fps << " fps\n";
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path outputDir;
    float densityScale = 0.82F;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--density" && i + 1 < argc) {
            densityScale = std::clamp(std::stof(argv[++i]), 0.20F, 1.50F);
        } else if (outputDir.empty()) {
            outputDir = argument;
        }
    }
    if (!outputDir.empty()) {
        std::filesystem::create_directories(outputDir);
    }
    ParticleWorld world(8000, 0xA37E2026U);
    VisualTuning tuning;
    tuning.densityScale = densityScale;
    world.setDensityScale(tuning.densityScale);
    world.setOrbSizeScale(tuning.orbSizeScale);
    world.setFlingSensitivity(tuning.flingSensitivity);
    Camera3D camera;
    world.setCamera(camera);
    SoftwareRenderer renderer;
    cv::Mat image(720, 1280, CV_8UC3, cv::Scalar(32, 22, 16));
    // A valid all-zero matte exercises the same front/back HDR layers and
    // two-layer bloom path as a real camera frame without needing a camera.
    cv::Mat personMask = cv::Mat::zeros(image.size(), CV_32FC1);
    gesture::GestureSnapshot snapshot;

    world.setPalmTargetWorld({0.0F, 0.08F, 0.0F}, true);
    world.advance(1.0);
    measure("ambient", 120, image, world, renderer, tuning, personMask,
            outputDir.empty() ? std::string{} : (outputDir / "01_ambient.jpg").string());

    world.handleGestureEvents({makeEvent(gesture::GestureEventType::RightGatherStarted)}, snapshot);
    measure("gather", 120, image, world, renderer, tuning, personMask,
            outputDir.empty() ? std::string{} : (outputDir / "02_gather.jpg").string(), 60);

    world.handleGestureEvents({makeEvent(gesture::GestureEventType::RightReleaseExplode)}, snapshot);
    measure("explode", 150, image, world, renderer, tuning, personMask,
            outputDir.empty() ? std::string{} : (outputDir / "03_explode.jpg").string(), 6);

    for (int i = 0; i < 150; ++i) {
        world.advance(1.0 / 30.0);
    }
    world.handleGestureEvents({makeEvent(gesture::GestureEventType::RightGatherStarted)}, snapshot);
    for (int i = 0; i < 45; ++i) {
        world.advance(1.0 / 30.0);
    }
    gesture::GestureEvent launch = makeEvent(gesture::GestureEventType::RightReleaseLaunch);
    launch.motion.valid = true;
    launch.motion.directionPxPerSec = {500.0F, -260.0F};
    launch.motion.averageSpeedPalmWidthsPerSec = 4.1F;
    world.handleGestureEvents({launch}, snapshot);
    measure("launch + burst", 120, image, world, renderer, tuning, personMask,
            outputDir.empty() ? std::string{} : (outputDir / "04_launch_burst.jpg").string(), 25);
    return 0;
}
