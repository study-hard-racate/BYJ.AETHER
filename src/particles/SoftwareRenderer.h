#pragma once

#include "particles/ParticleWorld.h"
#include "particles/VisualSettings.h"

#include <opencv2/core.hpp>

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
    void compositeFrame(cv::Mat& bgrImage, bool foregroundBloom,
                        bool backgroundBloom, const cv::Mat* personAlpha,
                        float impactPulse) const;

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
    mutable cv::Mat bloomCombined_;
    mutable cv::Mat bloomHalfGlow_;
};

}  // namespace aether::particles
