#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/D3D11Renderer.h"
#include "particles/ParticleWorld.h"
#include "particles/SoftwareRenderer.h"
#include "render_metrics.h"
#include "particles/VisualSettings.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
namespace gesture = aether::gesture;
using namespace aether::particles;

gesture::GestureEvent event(gesture::GestureEventType type) {
    gesture::GestureEvent value;
    value.type = type;
    return value;
}

// advance() clamps to a few fixed steps, so the benchmark explicitly steps the
// simulation: this keeps CPU and GPU reference frames in the same scene state.
void advanceSeconds(ParticleWorld& world, double seconds) {
    const int steps = static_cast<int>(std::lround(seconds * 60.0));
    for (int i = 0; i < steps; ++i) world.stepFixed();
}

struct Result {
    double cpuMs = 0.0;
    double gpuMs = 0.0;
    double readbackMs = 0.0;
};

Result measure(const char* name, D3D11Renderer& gpu, SoftwareRenderer& cpu,
               ParticleWorld& world, const VisualTuning& tuning, const cv::Mat& mask,
               const std::filesystem::path& output) {
    cv::Mat gpuFrame(720, 1280, CV_8UC3, cv::Scalar(36, 26, 20));
    cv::Mat cpuFrame = gpuFrame.clone();
    if (!gpu.render(gpuFrame, world, tuning, mask)) {
        throw std::runtime_error("GPU frame render failed");
    }
    const cv::Mat referenceGpu = gpuFrame.clone();
    const auto cpuStart = Clock::now();
    cpu.render(cpuFrame, world, tuning, mask);
    const double cpuMs = std::chrono::duration<double, std::milli>(Clock::now() - cpuStart).count();
    // Both reference frames are produced without advancing the world in between:
    // the pair is a same-step CPU/GPU comparison, unlike a live capture.
    cv::Point2f center(static_cast<float>(cpuFrame.cols) * 0.5F,
                       static_cast<float>(cpuFrame.rows) * 0.5F);
    if (world.ball().phase != BallPhase::Inactive) {
        center = world.camera().project(world.ball().center, cpuFrame.cols, cpuFrame.rows).screen;
    }
    const CenterMetrics cpuCenter = measureCenter(cpuFrame, center, 20);
    const CenterMetrics gpuCenter = measureCenter(referenceGpu, center, 20);
    std::cout << name << " centre_cpu white=" << cpuCenter.whiteRatio() * 100.0
              << "% warm=" << cpuCenter.warmRatio() * 100.0
              << "% R-B=" << cpuCenter.meanRedMinusBlue << " ; centre_gpu white="
              << gpuCenter.whiteRatio() * 100.0 << "% warm=" << gpuCenter.warmRatio() * 100.0
              << "% R-B=" << gpuCenter.meanRedMinusBlue
              << " ; same_frame_blurred_mae=" << blurredMeanAbsoluteDifference(cpuFrame, referenceGpu)
              << '\n';
    if (!output.empty()) {
        std::string filename = output.filename().string();
        const std::size_t marker = filename.find("_gpu_");
        if (marker != std::string::npos) filename.replace(marker, 5, "_cpu_");
        cv::imwrite((output.parent_path() / filename).string(), cpuFrame);
    }
    std::vector<double> gpuTimes;
    std::vector<double> readbackTimes;
    for (int i = 0; i < 90; ++i) {
        cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(36, 26, 20));
        const auto start = Clock::now();
        if (!gpu.render(frame, world, tuning, mask)) {
            throw std::runtime_error("GPU benchmark render failed");
        }
        const double total = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        gpuTimes.push_back(total);
        readbackTimes.push_back(gpu.lastStats().readbackMs);
        if (i == 89) gpuFrame = frame;
        world.advance(1.0 / 30.0);
    }
    std::sort(gpuTimes.begin(), gpuTimes.end());
    std::sort(readbackTimes.begin(), readbackTimes.end());
    double sum = 0.0;
    for (double value : gpuTimes) sum += value;
    const Result result{sum / gpuTimes.size(), gpuTimes[gpuTimes.size() * 95 / 100],
                        readbackTimes[readbackTimes.size() * 95 / 100]};
    std::cout << std::left << std::setw(16) << name << std::fixed << std::setprecision(2)
              << " CPU=" << std::setw(6) << cpuMs << " ms  GPU mean=" << std::setw(6)
              << result.cpuMs << " ms  p95=" << std::setw(6) << result.gpuMs
              << " ms  readback p95=" << std::setw(6) << result.readbackMs << " ms\n";
    if (!output.empty()) cv::imwrite(output.string(), referenceGpu);
    const cv::Scalar cpuMean = cv::mean(cpuFrame);
    const cv::Scalar gpuMean = cv::mean(referenceGpu);
    const auto& finalStats = gpu.lastStats();
    std::cout << "  mean CPU=" << (cpuMean[0] + cpuMean[1] + cpuMean[2])
              << " GPU=" << (gpuMean[0] + gpuMean[1] + gpuMean[2])
              << " instances=" << finalStats.foregroundSprites + finalStats.backgroundSprites
              << " ribbons=" << finalStats.ribbons << '\n';
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::filesystem::path outputDir = argc > 1 ? argv[1] : std::filesystem::path{};
        if (!outputDir.empty()) std::filesystem::create_directories(outputDir);
        D3D11Renderer gpu;
        std::string error;
        if (!gpu.initialize(&error)) {
            std::cerr << "D3D11 initialization failed: " << error << '\n';
            return 2;
        }
        std::cout << "D3D11 adapter: " << gpu.adapterName() << '\n';
        SoftwareRenderer cpu;
        ParticleWorld world(8000, 0xA37E2026U);
        VisualTuning tuning;
        const bool advancedDemo = argc > 2 && std::string(argv[2]) == "--advanced-demo";
        if (advancedDemo) {
            // Deterministic non-default values used by the advanced-slider
            // acceptance captures; the world state stays identical to default.
            tuning.coreGlow = 1.45F;
            tuning.impactStrength = 0.65F;
            tuning.nearBokehRadiusPx = 22.0F;
            std::cout << "Advanced demo: coreGlow=1.45 impactStrength=0.65 "
                         "nearBokehRadiusPx=22\n";
        }
        world.setDensityScale(tuning.densityScale);
        world.setOrbSizeScale(tuning.orbSizeScale);
        world.setFlingSensitivity(tuning.flingSensitivity);
        Camera3D camera;
        world.setCamera(camera);
        world.setPalmTargetWorld({0.0F, 0.08F, 0.0F}, true);
        cv::Mat mask(720, 1280, CV_32FC1, cv::Scalar(0.0));
        gesture::GestureSnapshot snapshot;
        advanceSeconds(world, 1.0);
        measure("ambient", gpu, cpu, world, tuning, mask,
                outputDir.empty() ? std::filesystem::path{} : outputDir / "01_gpu_ambient.jpg");
        world.handleGestureEvents({event(gesture::GestureEventType::RightGatherStarted)}, snapshot);
        advanceSeconds(world, 1.6);
        measure("gather", gpu, cpu, world, tuning, mask,
                outputDir.empty() ? std::filesystem::path{} : outputDir / "02_gpu_gather.jpg");
        world.handleGestureEvents({event(gesture::GestureEventType::RightReleaseExplode)}, snapshot);
        advanceSeconds(world, 0.22);
        measure("explode", gpu, cpu, world, tuning, mask,
                outputDir.empty() ? std::filesystem::path{} : outputDir / "03_gpu_explode.jpg");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "GPU benchmark failed: " << exception.what() << '\n';
        return 1;
    }
}
