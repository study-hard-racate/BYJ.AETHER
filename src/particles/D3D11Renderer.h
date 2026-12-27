#pragma once

#include "particles/ParticleWorld.h"
#include "particles/VisualSettings.h"

#include <opencv2/core.hpp>

#include <memory>
#include <string>

namespace aether::particles {

// Windows D3D11 backend. Geometry and simulation remain owned by ParticleWorld;
// this class turns a frame snapshot into an offscreen GPU composition and reads
// the completed BGRA image back into the existing OpenCV/Qt boundary.
class D3D11Renderer {
public:
    struct FrameStats {
        int foregroundSprites = 0;
        int backgroundSprites = 0;
        int ribbons = 0;
        int rings = 0;
        double submitMs = 0.0;
        double readbackMs = 0.0;
    };

    struct VideoGrade {
        float exposureEv = 0.0F;
        float whiteBalanceB = 1.0F;
        float whiteBalanceG = 1.0F;
        float whiteBalanceR = 1.0F;
        float enhancementStrength = 0.0F;
        float cinematicStrength = 0.0F;
    };

    D3D11Renderer();
    ~D3D11Renderer();

    D3D11Renderer(const D3D11Renderer&) = delete;
    D3D11Renderer& operator=(const D3D11Renderer&) = delete;

    bool initialize(std::string* errorMessage = nullptr);
    void shutdown();
    bool ready() const;
    const std::string& adapterName() const;

    // bgrImage must contain the already graded camera frame. On success it is
    // replaced with the final GPU-composited BGRA-readback image.
    bool render(cv::Mat& bgrImage, const ParticleWorld& world,
                const VisualTuning& tuning, const cv::Mat& personAlpha,
                const VideoGrade& videoGrade = {});

    const FrameStats& lastStats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aether::particles
