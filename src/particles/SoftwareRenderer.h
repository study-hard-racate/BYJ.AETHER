#pragma once

#include "particles/NebulaLook.h"
#include "particles/ParticleWorld.h"
#include "particles/VisualSettings.h"

#include <opencv2/core.hpp>

#include <array>
#include <vector>

namespace aether::particles {

class SoftwareRenderer {
public:
    SoftwareRenderer();

    // Compatibility overload used by previews and benchmarks: full software
    // bloom is enabled and no person matte is applied.
    void render(cv::Mat& bgrImage, const ParticleWorld& world) const;

    // Production path: particles are rendered into floating point front/back
    // emission layers. Background emission and its bloom are attenuated by
    // personAlpha, so particles at negative camera depth pass behind the body.
    void render(cv::Mat& bgrImage, const ParticleWorld& world,
                const VisualTuning& tuning, const cv::Mat& personAlpha) const;

    // Opt-in per-segment timing of the software bloom chain. Benchmarks enable
    // it around a fixed scene and read the accumulated averages afterwards;
    // the flag and the counters add no measurable cost when left disabled.
    struct BloomProfile {
        double downsampleMs = 0.0;  // emission -> quarter / eighth / sixteenth
        double blurMs = 0.0;        // three GaussianBlur passes per layer
        double combineMs = 0.0;     // quarter combine, gain scale, full-res upscale
        double compositeMs = 0.0;   // final composite pass (bloom add included)
        int layers = 0;             // addBloom invocations (fg + bg)
        int frames = 0;             // main-path renders counted
    };
    void setBloomProfiling(bool enabled) const { bloomProfiling_ = enabled; }
    void resetBloomProfile() const { bloomProfile_ = BloomProfile{}; }
    const BloomProfile& bloomProfile() const { return bloomProfile_; }

private:
    struct Sprite {
        int diameter = 3;
        std::vector<float> weights;
    };

    const Sprite& selectSprite(float radiusPx, bool hollow = false) const;
    static void addSprite(cv::Mat& emission, float centerX, float centerY,
                          const Sprite& sprite, const cv::Vec3f& color,
                          float energy);
    static void addAmbientSprite(cv::Mat& image, float centerX, float centerY,
                                 const Sprite& sprite, const cv::Vec3f& color,
                                 float strength, const cv::Mat* personAlpha);
    // Four-point flare around a bright star. Shared offsets with the D3D11
    // backend so both render the same sparkle.
    void drawStarFlare(cv::Mat& image, const Particle& particle, const cv::Point2f& screen,
                       float radiusPx, const look::RoleStyle& style, float ambientGain,
                       const cv::Mat* personAlpha) const;
    void addBloom(const cv::Mat& emission, float strength, cv::Mat& glow) const;
    // Bright core, cool shell and wide haze drawn straight into the HDR layers
    // so the gathered nebula has a light source instead of only orbiting dots.
    void drawGatherGlow(cv::Mat& foreground, cv::Mat& background,
                        const ParticleWorld& world, const ParticleWorldStats& worldStats,
                        bool occlusionActive, const VisualTuning& tuning) const;
    // Returns bit 0 when foreground bloom was written and bit 1 for background.
    int drawShockwaves(cv::Mat& foreground, cv::Mat& background,
                       const ParticleWorld& world, const ParticleWorldStats& worldStats,
                       bool occlusionActive, const VisualTuning& tuning) const;
    // Row-band parallel clears and composite: the two full-frame passes that
    // dominate the software frame budget while gathering.
    void clearEmissionBuffers(bool includeBloom) const;
    void prepareSkyField(int width, int height, float shiftX, float shiftY) const;
    void skyPixel(int x, int y, float& sky0, float& sky1, float& sky2) const;
    void applySkyBackdrop(cv::Mat& bgrImage, float shiftX, float shiftY,
                          const cv::Mat* personAlpha, bool pureBlackSky) const;
    void compositeFrame(cv::Mat& bgrImage, bool foregroundBloom,
                        bool backgroundBloom, const cv::Mat* personAlpha,
                        float impactPulse, float skyShiftX, float skyShiftY,
                        bool pureBlackSky) const;

    std::vector<Sprite> sprites_;
    std::vector<Sprite> shellSprites_;
    mutable cv::Mat foregroundBuffer_;
    mutable cv::Mat backgroundBuffer_;
    mutable cv::Mat foregroundBloomBuffer_;
    mutable cv::Mat backgroundBloomBuffer_;
    mutable cv::Mat foregroundGlow_;
    mutable cv::Mat backgroundGlow_;
    mutable cv::Mat ringMask_;
    mutable cv::Mat ringStrokeMask_;
    // Reused across frames: the shockwave only touches a small ROI, so the
    // pixel list never has to be reallocated per burst.
    mutable std::vector<cv::Point> activeRingPixels_;
    mutable cv::Mat bloomQuarter_;
    mutable cv::Mat bloomTight_;
    mutable cv::Mat bloomEighth_;
    mutable cv::Mat bloomWide_;
    mutable cv::Mat bloomWideQuarter_;
    mutable cv::Mat bloomSixteenth_;
    mutable cv::Mat bloomHaze_;
    mutable cv::Mat bloomHazeQuarter_;
    mutable cv::Mat bloomHalfGlow_;
    // Separable tables and exp/vignette LUTs for the pure-black sky field.
    mutable std::vector<float> skyBandBuX_;
    mutable std::vector<float> skyBandBvX_;
    mutable std::vector<float> skyBandBuY_;
    mutable std::vector<float> skyBandBvY_;
    mutable std::vector<float> skyVignetteX2_;
    mutable std::vector<float> skyVignetteY2_;
    mutable std::array<std::vector<float>, look::kSkyLobeCount> skyLobeX_;
    mutable std::array<std::vector<float>, look::kSkyLobeCount> skyLobeY_;
    mutable std::array<float, 1024> skyExpLut_{};
    mutable std::array<float, 1024> skyVignetteLut_{};
    // Full-resolution sky field cached by size and camera parallax: yaw/pitch
    // are idle on most frames, so the analytic field is rebuilt only when the
    // camera actually orbits.
    mutable cv::Mat skyField_;
    mutable float skyCachedShiftX_ = 1.0e9F;
    mutable float skyCachedShiftY_ = 1.0e9F;
    mutable bool bloomProfiling_ = false;
    mutable BloomProfile bloomProfile_;
};

// Exact-4x resize kernels for the two full-resolution bloom hops (frame ->
// quarter source pyramid, quarter -> frame glow). OpenCV's 32f SIMD resize
// specializations only cover 2x2 with 1 or 4 channels, so both hops otherwise
// run its generic scalar filters. Declared at namespace scope for the
// kernel-equivalence test in the close-range ROI suite.
void boxDownsample4x(const cv::Mat& src, cv::Mat& dst);
void bilinearUpsample4x(const cv::Mat& src, cv::Mat& dst);

}  // namespace aether::particles
