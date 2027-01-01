#include "particles/SoftwareRenderer.h"

#include "particles/NebulaLook.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>

namespace aether::particles {
namespace {

constexpr float kTwoPi = 6.28318530717958647692F;
constexpr float kPi = 3.14159265358979323846F;
constexpr float kMaxEmission = 8.0F;
constexpr float kVignetteLutScale = 1023.0F / 4.5F;

using ProfClock = std::chrono::steady_clock;

double profileMs(ProfClock::time_point start) {
    return std::chrono::duration<double, std::milli>(ProfClock::now() - start).count();
}

float vectorLength(const cv::Vec3f& value) {
    return std::sqrt(value.dot(value));
}

}  // namespace

void boxDownsample4x(const cv::Mat& src, cv::Mat& dst) {
    CV_Assert(src.type() == CV_32FC3 && src.cols % 4 == 0 && src.rows % 4 == 0);
    dst.create(src.rows / 4, src.cols / 4, CV_32FC3);
    constexpr float kInv16 = 1.0F / 16.0F;
    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& range) {
        for (int dy = range.start; dy < range.end; ++dy) {
            const float* rows[4] = {
                src.ptr<float>(dy * 4), src.ptr<float>(dy * 4 + 1),
                src.ptr<float>(dy * 4 + 2), src.ptr<float>(dy * 4 + 3),
            };
            float* dstRow = dst.ptr<float>(dy);
            for (int dx = 0; dx < dst.cols; ++dx) {
                const int x = dx * 12;
                float* out = dstRow + dx * 3;
                for (int c = 0; c < 3; ++c) {
                    // Same row-group accumulation order as OpenCV's area filter,
                    // so the exact-4x hop stays bit-comparable to INTER_AREA.
                    float sum = 0.0F;
                    for (const float* row : rows) {
                        sum += row[x + c] + row[x + 3 + c] + row[x + 6 + c] + row[x + 9 + c];
                    }
                    out[c] = sum * kInv16;
                }
            }
        }
    });
}

void bilinearUpsample4x(const cv::Mat& src, cv::Mat& dst) {
    CV_Assert(src.type() == CV_32FC3);
    dst.create(src.rows * 4, src.cols * 4, CV_32FC3);
    const int srcCols = src.cols;
    const int srcRows = src.rows;
    // Horizontal phase per destination column mod 4 for the exact 4x scale:
    // source column base and the (1 - fx, fx) weights of OpenCV's INTER_LINEAR
    // coordinate mapping ((dst + 0.5) / 4 - 0.5). Border pixels clamp the
    // coordinate (fx = 0) and therefore replicate the edge texel.
    struct Phase {
        int base;
        float w0;
        float w1;
    };
    static constexpr Phase kPhases[4] = {
        {-1, 0.375F, 0.625F},
        {-1, 0.125F, 0.875F},
        { 0, 0.875F, 0.125F},
        { 0, 0.625F, 0.375F},
    };
    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& range) {
        for (int dy = range.start; dy < range.end; ++dy) {
            const Phase& vy = kPhases[dy & 3];
            int sy0 = (dy >> 2) + vy.base;
            float bw0 = vy.w0;
            if (sy0 < 0 || sy0 >= srcRows - 1) {
                sy0 = std::clamp(sy0, 0, srcRows - 1);
                bw0 = 1.0F;
            }
            const int sy1 = std::min(sy0 + 1, srcRows - 1);
            const float bw1 = 1.0F - bw0;
            const float* row0 = src.ptr<float>(sy0);
            const float* row1 = src.ptr<float>(sy1);
            float* dstRow = dst.ptr<float>(dy);
            for (int dx = 0; dx < dst.cols; ++dx) {
                const Phase& hx = kPhases[dx & 3];
                int sx0 = (dx >> 2) + hx.base;
                float aw0 = hx.w0;
                if (sx0 < 0 || sx0 >= srcCols - 1) {
                    sx0 = std::clamp(sx0, 0, srcCols - 1);
                    aw0 = 1.0F;
                }
                const int sx1 = std::min(sx0 + 1, srcCols - 1);
                const float aw1 = 1.0F - aw0;
                const float* p00 = row0 + sx0 * 3;
                const float* p01 = row0 + sx1 * 3;
                const float* p10 = row1 + sx0 * 3;
                const float* p11 = row1 + sx1 * 3;
                float* out = dstRow + dx * 3;
                for (int c = 0; c < 3; ++c) {
                    const float top = p00[c] * aw0 + p01[c] * aw1;
                    const float bottom = p10[c] * aw0 + p11[c] * aw1;
                    out[c] = top * bw0 + bottom * bw1;
                }
            }
        }
    });
}

SoftwareRenderer::SoftwareRenderer() {
    // The table diameter is 2r+1: radiusPx is the outer support radius on both
    // backends. Hollow sprites share the gather shell's exact radial mask.
    for (int diameter : {3, 5, 7, 9, 13, 17, 25, 33, 41, 49, 65, 97, 129, 193, 257}) {
        for (bool hollow : {false, true}) {
            Sprite sprite;
            sprite.diameter = diameter;
            sprite.weights.resize(static_cast<std::size_t>(diameter * diameter));
            const float radius = static_cast<float>(diameter - 1) * 0.5F;
            for (int y = 0; y < diameter; ++y) {
                for (int x = 0; x < diameter; ++x) {
                    const float dx = (static_cast<float>(x) - radius) / std::max(1.0F, radius);
                    const float dy = (static_cast<float>(y) - radius) / std::max(1.0F, radius);
                    const float normalizedRadius = std::sqrt(dx * dx + dy * dy);
                    sprite.weights[static_cast<std::size_t>(y * diameter + x)] =
                        look::spriteWeight(normalizedRadius,
                                           hollow ? look::kGatherShellInnerRatio : 0.0F);
                }
            }
            (hollow ? shellSprites_ : sprites_).push_back(std::move(sprite));
        }
    }
}

const SoftwareRenderer::Sprite& SoftwareRenderer::selectSprite(float radiusPx, bool hollow) const {
    const int desired = std::max(3, static_cast<int>(std::ceil(radiusPx * 2.0F + 1.0F)));
    const std::vector<Sprite>& table = hollow ? shellSprites_ : sprites_;
    for (const Sprite& sprite : table) {
        if (sprite.diameter >= desired) {
            return sprite;
        }
    }
    return table.back();
}

void SoftwareRenderer::addSprite(cv::Mat& emission, float centerX, float centerY,
                                 const Sprite& sprite, const cv::Vec3f& color,
                                 float energy) {
    if (energy <= 0.0005F || emission.empty() || emission.type() != CV_32FC3) {
        return;
    }
    const int radius = sprite.diameter / 2;
    const int left = std::max(0, static_cast<int>(std::floor(centerX)) - radius);
    const int right = std::min(emission.cols - 1, static_cast<int>(std::ceil(centerX)) + radius);
    const int top = std::max(0, static_cast<int>(std::floor(centerY)) - radius);
    const int bottom = std::min(emission.rows - 1, static_cast<int>(std::ceil(centerY)) + radius);
    if (left > right || top > bottom) {
        return;
    }
    const int originX = static_cast<int>(std::lround(centerX)) - radius;
    const int originY = static_cast<int>(std::lround(centerY)) - radius;
    const float channelEnergy[3] = {
        energy * color[0], energy * color[1], energy * color[2],
    };
    for (int y = top; y <= bottom; ++y) {
        const int sy = y - originY;
        if (sy < 0 || sy >= sprite.diameter) {
            continue;
        }
        float* row = emission.ptr<float>(y);
        const float* weightRow = sprite.weights.data() +
                                 static_cast<std::size_t>(sy * sprite.diameter);
        for (int x = left; x <= right; ++x) {
            const int sx = x - originX;
            if (sx < 0 || sx >= sprite.diameter) {
                continue;
            }
            const float weight = weightRow[sx];
            if (weight <= 0.0F) {
                continue;
            }
            float* pixel = row + x * 3;
            pixel[0] = std::min(kMaxEmission, pixel[0] + weight * channelEnergy[0]);
            pixel[1] = std::min(kMaxEmission, pixel[1] + weight * channelEnergy[1]);
            pixel[2] = std::min(kMaxEmission, pixel[2] + weight * channelEnergy[2]);
        }
    }
}

void SoftwareRenderer::addAmbientSprite(cv::Mat& image, float centerX, float centerY,
                                        const Sprite& sprite, const cv::Vec3f& color,
                                        float strength, const cv::Mat* personAlpha) {
    if (strength <= 0.05F || image.empty() || image.type() != CV_8UC3) {
        return;
    }
    const int radius = sprite.diameter / 2;
    const int left = std::max(0, static_cast<int>(std::floor(centerX)) - radius);
    const int right = std::min(image.cols - 1, static_cast<int>(std::ceil(centerX)) + radius);
    const int top = std::max(0, static_cast<int>(std::floor(centerY)) - radius);
    const int bottom = std::min(image.rows - 1, static_cast<int>(std::ceil(centerY)) + radius);
    if (left > right || top > bottom) {
        return;
    }
    const int originX = static_cast<int>(std::lround(centerX)) - radius;
    const int originY = static_cast<int>(std::lround(centerY)) - radius;
    const float c0 = strength * color[0];
    const float c1 = strength * color[1];
    const float c2 = strength * color[2];
    for (int y = top; y <= bottom; ++y) {
        const int sy = y - originY;
        if (sy < 0 || sy >= sprite.diameter) {
            continue;
        }
        const float* weightRow = sprite.weights.data() +
                                 static_cast<std::size_t>(sy * sprite.diameter);
        const float* maskRow = personAlpha != nullptr ? personAlpha->ptr<float>(y) : nullptr;
        unsigned char* row = image.ptr<unsigned char>(y);
        for (int x = left; x <= right; ++x) {
            const int sx = x - originX;
            if (sx < 0 || sx >= sprite.diameter) {
                continue;
            }
            const float weight = weightRow[sx];
            if (weight <= 0.0F) {
                continue;
            }
            const float visibility = maskRow != nullptr
                                         ? std::clamp(1.0F - maskRow[x], 0.0F, 1.0F)
                                         : 1.0F;
            if (visibility <= 0.001F) {
                continue;
            }
            const float w = weight * visibility;
            unsigned char* pixel = row + x * 3;
            pixel[0] = static_cast<unsigned char>(
                std::min(255.0F, static_cast<float>(pixel[0]) + w * c0));
            pixel[1] = static_cast<unsigned char>(
                std::min(255.0F, static_cast<float>(pixel[1]) + w * c1));
            pixel[2] = static_cast<unsigned char>(
                std::min(255.0F, static_cast<float>(pixel[2]) + w * c2));
        }
    }
}

void SoftwareRenderer::drawStarFlare(cv::Mat& image, const Particle& particle,
                                     const cv::Point2f& screen, float radiusPx,
                                     const look::RoleStyle& style, float ambientGain,
                                     const cv::Mat* personAlpha) const {
    if (particle.visualRole != ParticleVisualRole::AmbientBokeh &&
        particle.visualRole != ParticleVisualRole::AmbientStar) {
        return;
    }
    const cv::Vec3f color = style.color.vec();
    // A wide, low-energy halo gives the near star a soft glow without a bloom
    // pass. Mirrored by the D3D11 instance builder.
    const float haloRadius = std::min(
        look::kMaxSpriteRadiusPx,
        std::max(look::kMinSpriteRadiusPx, radiusPx * look::kNearStarHaloRadiusScale));
    addAmbientSprite(image, screen.x, screen.y, selectSprite(haloRadius), color,
                     style.energy * ambientGain * look::kNearStarHaloEnergy, personAlpha);
    // Three dots per ray, shrinking outward, so the sparkle reads as a cross
    // instead of four floating dots. Offsets and energies come from the shared
    // look table so both backends draw the same flare.
    for (int axis = 0; axis < 2; ++axis) {
        for (int side = -1; side <= 1; side += 2) {
            for (int step = 0; step < 3; ++step) {
                const float offset =
                    radiusPx * look::kNearStarRayDistance[step] * static_cast<float>(side);
                const float spikeRadius = std::max(
                    look::kMinSpriteRadiusPx, radiusPx * look::kNearStarRayRadius[step]);
                addAmbientSprite(image,
                                 screen.x + (axis == 0 ? offset : 0.0F),
                                 screen.y + (axis == 1 ? offset : 0.0F),
                                 selectSprite(spikeRadius), color,
                                 style.energy * ambientGain * look::kNearStarRayEnergy[step],
                                 personAlpha);
            }
        }
    }
}

void SoftwareRenderer::addBloom(const cv::Mat& emission, float strength, cv::Mat& glow) const {
    if (emission.empty() || emission.type() != CV_32FC3) {
        glow.release();
        return;
    }
    if (strength <= 0.002F) {
        glow = cv::Mat::zeros(emission.size(), CV_32FC3);
        return;
    }
    const cv::Size quarterSize(std::max(1, (emission.cols + 3) / 4),
                               std::max(1, (emission.rows + 3) / 4));
    const cv::Size eighthSize(std::max(1, (emission.cols + 7) / 8),
                              std::max(1, (emission.rows + 7) / 8));
    const bool profiling = bloomProfiling_;
    const auto downsampleStart = ProfClock::now();
    if (emission.cols % 4 == 0 && emission.rows % 4 == 0) {
        boxDownsample4x(emission, bloomQuarter_);
    } else {
        cv::resize(emission, bloomQuarter_, quarterSize, 0.0, 0.0, cv::INTER_AREA);
    }
    cv::resize(bloomQuarter_, bloomEighth_, eighthSize, 0.0, 0.0, cv::INTER_AREA);
    if (profiling) {
        bloomProfile_.downsampleMs += profileMs(downsampleStart);
    }

    // The caller supplies an emissive-only buffer (never the finished camera
    // image), so ambient smoke and bright windows cannot become Bloom sources.
    const float radiusScale = 0.88F + 0.24F * std::clamp(strength, 0.0F, 1.5F);
    const auto blurStart = ProfClock::now();
    cv::GaussianBlur(bloomQuarter_, bloomTight_, cv::Size(0, 0), 1.55F * radiusScale);
    cv::resize(bloomEighth_, bloomSixteenth_,
               cv::Size(std::max(1, bloomEighth_.cols / 2),
                        std::max(1, bloomEighth_.rows / 2)),
               0.0, 0.0, cv::INTER_AREA);
    cv::GaussianBlur(bloomEighth_, bloomWide_, cv::Size(0, 0), 2.35F * radiusScale);
    cv::GaussianBlur(bloomSixteenth_, bloomHaze_, cv::Size(0, 0), 2.25F * radiusScale);
    if (profiling) {
        bloomProfile_.blurMs += profileMs(blurStart);
    }

    const auto combineStart = ProfClock::now();
    cv::resize(bloomWide_, bloomWideQuarter_, quarterSize, 0.0, 0.0, cv::INTER_LINEAR);
    cv::resize(bloomHaze_, bloomHazeQuarter_, quarterSize, 0.0, 0.0, cv::INTER_LINEAR);
    // Fused quarter combine: (0.36*tight + 0.40*wide + 0.30*haze) * gain in one
    // pass instead of two addWeighted round trips plus a convertTo pass.
    const float bloomGain = strength * look::kBloomGain;
    bloomHalfGlow_.create(quarterSize, CV_32FC3);
    cv::parallel_for_(cv::Range(0, quarterSize.height), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* tight = bloomTight_.ptr<float>(y);
            const float* wide = bloomWideQuarter_.ptr<float>(y);
            const float* haze = bloomHazeQuarter_.ptr<float>(y);
            float* out = bloomHalfGlow_.ptr<float>(y);
            for (int x = 0; x < quarterSize.width * 3; ++x) {
                out[x] = (0.36F * tight[x] + 0.40F * wide[x] + 0.30F * haze[x]) * bloomGain;
            }
        }
    });
    if (bloomHalfGlow_.cols * 4 == emission.cols && bloomHalfGlow_.rows * 4 == emission.rows) {
        bilinearUpsample4x(bloomHalfGlow_, glow);
    } else {
        cv::resize(bloomHalfGlow_, glow, emission.size(), 0.0, 0.0, cv::INTER_LINEAR);
    }
    if (profiling) {
        bloomProfile_.combineMs += profileMs(combineStart);
        ++bloomProfile_.layers;
    }
}

void SoftwareRenderer::drawGatherGlow(cv::Mat& foreground, cv::Mat& background,
                                      const ParticleWorld& world,
                                      const ParticleWorldStats& worldStats,
                                      bool occlusionActive, const VisualTuning& tuning) const {
    const BallGroup& ball = world.ball();
    if (ball.phase == BallPhase::Inactive || foreground.empty()) {
        return;
    }
    const Camera3D& camera = world.camera();
    const ProjectedPoint center = camera.project(ball.center, foreground.cols, foreground.rows);
    if (!center.visible || center.depth <= 0.05F) {
        return;
    }
    const float charge = ball.phase == BallPhase::Gathering ? worldStats.charge : 1.0F;
    const float focal = camera.focalLength(foreground.rows);
    const float coreWorld = 0.098F * std::clamp(tuning.orbSizeScale, 0.50F, 1.80F) *
                            (0.82F + 0.34F * charge);
    const float corePx = coreWorld * focal / center.depth;
    const float glowGain = std::clamp(tuning.coreGlow, 0.0F, 2.0F) *
                           (1.0F + 0.18F * worldStats.impactPulse);
    const bool behind = occlusionActive && camera.worldToCameraRotated(ball.center)[2] < 0.0F;
    cv::Mat& layer = behind ? background : foreground;
    const bool bloomEnabled = tuning.bloomStrength > 0.002F;
    cv::Mat& bloomLayer = behind ? backgroundBloomBuffer_ : foregroundBloomBuffer_;
    for (std::size_t i = 0; i < look::kGatherGlowCount; ++i) {
        const look::GlowLayer& glow = look::kGatherGlow[i];
        const float energy = glow.energy * glowGain * (0.55F + 0.45F * charge);
        const Sprite& sprite = selectSprite(
            std::min(look::kMaxSpriteRadiusPx,
                     std::max(look::kMinSpriteRadiusPx, corePx * glow.radiusScale)),
            glow.innerRatio > 0.0F);
        addSprite(layer, center.screen.x, center.screen.y, sprite, glow.color.vec(), energy);
        if (bloomEnabled) {
            addSprite(bloomLayer, center.screen.x, center.screen.y, sprite, glow.color.vec(),
                      energy * 0.9F);
        }
    }
}

int SoftwareRenderer::drawShockwaves(cv::Mat& foreground, cv::Mat& background,
                                     const ParticleWorld& world,
                                     const ParticleWorldStats& worldStats,
                                     bool occlusionActive, const VisualTuning& tuning) const {
    const Camera3D& camera = world.camera();
    const float focal = camera.focalLength(foreground.rows);
    const float impactGain = std::clamp(tuning.impactStrength, 0.0F, 1.80F);
    const bool bloomEnabled = tuning.bloomStrength > 0.002F;
    int bloomSources = 0;
    for (const Shockwave& shockwave : world.shockwaves()) {
        if (!shockwave.active || shockwave.lifetimeSec <= 0.0F || foreground.empty()) {
            continue;
        }
        const float progress = std::clamp(shockwave.ageSec / shockwave.lifetimeSec, 0.0F, 1.0F);
        const bool circleRing = shockwave.circle;
        // The circle ring decays gently and keeps a thick, bright stroke so the
        // gesture stays visible for its whole two seconds in every preset.
        const float fade = std::pow(1.0F - progress, circleRing ? 1.05F : 1.55F);
        const float radius = shockwave.maxRadius * std::pow(progress, circleRing ? 0.46F : 0.58F);
        const bool behind = occlusionActive &&
                            camera.worldToCameraRotated(shockwave.center)[2] < 0.0F;
        cv::Mat& target = behind ? background : foreground;
        cv::Mat& bloomTarget = behind ? backgroundBloomBuffer_ : foregroundBloomBuffer_;
        const ProjectedPoint center = camera.project(shockwave.center, foreground.cols,
                                                     foreground.rows);
        if (!center.visible || center.depth <= 0.05F) {
            continue;
        }
        bloomSources |= behind ? 2 : 1;
        if (ringMask_.size() != foreground.size() || ringMask_.type() != CV_8UC1) {
            ringMask_.create(foreground.size(), CV_8UC1);
            ringStrokeMask_.create(foreground.size(), CV_8UC1);
        }
        const float strokeWidth[3]{circleRing ? 2.4F : 1.0F, circleRing ? 7.0F : 3.6F,
                                   circleRing ? 15.0F : 8.0F};
        const float strokeAlpha[3]{1.0F, circleRing ? 0.62F : 0.42F,
                                   circleRing ? 0.34F : 0.17F};
        // Thin core stroke leads toward the camera, wide halo trails behind:
        // a shallow expanding shell instead of a flat ring.
        const float shellOffset = circleRing
                                      ? look::shockwaveShellOffset(progress, radius) * 0.40F
                                      : look::shockwaveShellOffset(progress, radius);
        const float strokeBias[3]{1.0F, 0.0F, -1.0F};
        const float frontCenterZ = shockwave.center[2] + shellOffset;
        const ProjectedPoint frontCenter = camera.project(
            {shockwave.center[0], shockwave.center[1], frontCenterZ},
            foreground.cols, foreground.rows);
        const float radiusPx =
            radius * focal / std::max(0.05F, std::min(center.depth, frontCenter.depth));
        // Only the annulus is touched: the mask, the max-blend and the pixel
        // list all live inside this ROI instead of the whole frame.
        const int padding = static_cast<int>(std::ceil(strokeWidth[2] * 0.5F)) + 3;
        const int extent = static_cast<int>(std::ceil(radiusPx)) + padding;
        const cv::Rect roi(std::max(0, static_cast<int>(center.screen.x) - extent),
                           std::max(0, static_cast<int>(center.screen.y) - extent),
                           0, 0);
        const int roiRight = std::min(foreground.cols,
                                      static_cast<int>(center.screen.x) + extent + 1);
        const int roiBottom = std::min(foreground.rows,
                                       static_cast<int>(center.screen.y) + extent + 1);
        const cv::Rect region(roi.x, roi.y, roiRight - roi.x, roiBottom - roi.y);
        if (region.width <= 0 || region.height <= 0) {
            continue;
        }
        cv::Mat maskRoi = ringMask_(region);
        cv::Mat strokeRoi = ringStrokeMask_(region);
        maskRoi.setTo(cv::Scalar::all(0));
        for (int stroke = 0; stroke < 3; ++stroke) {
            std::vector<cv::Point> points;
            points.reserve(49);
            const float strokeRadius = radius * (1.0F + 0.012F * (strokeWidth[stroke] - 1.0F));
            // Strokes at different depths give the expanding wave a front-to-back
            // shell: near strokes project slightly wider, far strokes tighter.
            const float strokeZ = shockwave.center[2] + shellOffset * strokeBias[stroke];
            for (int i = 0; i <= 48; ++i) {
                const float angle = kTwoPi * static_cast<float>(i) / 48.0F;
                const cv::Vec3f worldPoint{
                    shockwave.center[0] + std::cos(angle) * strokeRadius,
                    shockwave.center[1] + std::sin(angle) * strokeRadius,
                    strokeZ,
                };
                const ProjectedPoint projected = camera.project(worldPoint, foreground.cols,
                                                                 foreground.rows);
                if (!projected.visible) {
                    points.clear();
                    break;
                }
                points.emplace_back(static_cast<int>(std::lround(projected.screen.x)) - region.x,
                                    static_cast<int>(std::lround(projected.screen.y)) - region.y);
            }
            if (points.size() < 2) {
                continue;
            }
            strokeRoi.setTo(cv::Scalar::all(0));
            cv::polylines(strokeRoi, points, false,
                          cv::Scalar(std::clamp(255.0F * strokeAlpha[stroke], 0.0F, 255.0F)),
                          std::max(1, static_cast<int>(std::lround(strokeWidth[stroke]))),
                          cv::LINE_AA);
            cv::max(maskRoi, strokeRoi, maskRoi);
        }
        cv::findNonZero(maskRoi, activeRingPixels_);
        const cv::Vec3f coreColor =
            (circleRing ? look::kCircleRingCoreColor : look::kShockwaveCoreColor).vec();
        const cv::Vec3f haloColor =
            (circleRing ? look::kCircleRingHaloColor : look::kShockwaveHaloColor).vec();
        // The circle ring cannot be dimmed by a light preset.
        const float ringGain = circleRing ? std::max(impactGain, look::kCircleRingGainFloor)
                                          : impactGain;
        const float ringEnergy = circleRing ? look::kCircleRingEnergy : look::kShockwaveCoreEnergy;
        for (const cv::Point& point : activeRingPixels_) {
            const float alpha = static_cast<float>(maskRoi.at<unsigned char>(point)) / 255.0F;
            const float soft = std::pow(alpha, 0.75F);
            const cv::Vec3f color = coreColor * soft + haloColor * (1.0F - soft);
            float* pixel = target.ptr<float>(point.y + region.y) + (point.x + region.x) * 3;
            const float energy = soft * fade * ringEnergy * ringGain;
            pixel[0] = std::min(kMaxEmission, pixel[0] + color[0] * energy);
            pixel[1] = std::min(kMaxEmission, pixel[1] + color[1] * energy);
            pixel[2] = std::min(kMaxEmission, pixel[2] + color[2] * energy);
        }
        // Burst flash: the release point itself lights up for a few frames. The
        // circle ring keeps a steady glow at its centre instead of a burst flash.
        const float flashGain = circleRing
                                    ? 0.35F * (1.0F - progress)
                                    : std::clamp(worldStats.impactPulse, 0.0F, 1.0F) *
                                          (0.6F + 0.4F * shockwave.strength) * impactGain;
        if (flashGain > 0.005F) {
            const float flashRadius = shockwave.maxRadius * 0.34F * focal / center.depth;
            for (std::size_t i = 0; i < look::kImpactGlowCount; ++i) {
                const look::GlowLayer& glow = look::kImpactGlow[i];
                const Sprite& sprite = selectSprite(std::min(
                    look::kMaxSpriteRadiusPx,
                    std::max(look::kMinSpriteRadiusPx, flashRadius * glow.radiusScale)));
                addSprite(target, center.screen.x, center.screen.y, sprite, glow.color.vec(),
                          glow.energy * flashGain);
                if (bloomEnabled) {
                    addSprite(bloomTarget, center.screen.x, center.screen.y, sprite,
                              glow.color.vec(), glow.energy * flashGain);
                }
            }
        }
    }
    return bloomSources;
}

void SoftwareRenderer::clearEmissionBuffers(bool includeBloom) const {
    cv::Mat* buffers[4] = {
        &foregroundBuffer_, &backgroundBuffer_,
        includeBloom ? &foregroundBloomBuffer_ : nullptr,
        includeBloom ? &backgroundBloomBuffer_ : nullptr,
    };
    cv::parallel_for_(cv::Range(0, 4), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) {
            if (buffers[i] != nullptr) {
                buffers[i]->setTo(cv::Scalar::all(0.0));
            }
        }
    });
}

void SoftwareRenderer::prepareSkyField(int width, int height,
                                       float shiftX, float shiftY) const {
    if (skyField_.cols == width && skyField_.rows == height && skyField_.type() == CV_32FC3 &&
        skyCachedShiftX_ == shiftX && skyCachedShiftY_ == shiftY) {
        return;
    }
    skyCachedShiftX_ = shiftX;
    skyCachedShiftY_ = shiftY;
    skyField_.create(height, width, CV_32FC3);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    skyBandBuX_.resize(static_cast<std::size_t>(width));
    skyBandBvX_.resize(static_cast<std::size_t>(width));
    skyVignetteX2_.resize(static_cast<std::size_t>(width));
    for (std::size_t i = 0; i < look::kSkyLobeCount; ++i) {
        skyLobeX_[i].resize(static_cast<std::size_t>(width));
    }
    for (int x = 0; x < width; ++x) {
        const float x0 = ((static_cast<float>(x) + 0.5F) / static_cast<float>(width) *
                          2.0F - 1.0F) * aspect;
        const float sx = x0 - shiftX;
        skyBandBuX_[static_cast<std::size_t>(x)] = look::kSkyBandCos * sx;
        skyBandBvX_[static_cast<std::size_t>(x)] = look::kSkyBandSin * sx;
        skyVignetteX2_[static_cast<std::size_t>(x)] = x0 * x0;
        for (std::size_t i = 0; i < look::kSkyLobeCount; ++i) {
            const float dx = (sx - look::kSkyLobes[i].centerX) / look::kSkyLobes[i].radiusX;
            skyLobeX_[i][static_cast<std::size_t>(x)] = std::exp(-dx * dx);
        }
    }
    skyBandBuY_.resize(static_cast<std::size_t>(height));
    skyBandBvY_.resize(static_cast<std::size_t>(height));
    skyVignetteY2_.resize(static_cast<std::size_t>(height));
    for (std::size_t i = 0; i < look::kSkyLobeCount; ++i) {
        skyLobeY_[i].resize(static_cast<std::size_t>(height));
    }
    for (int y = 0; y < height; ++y) {
        const float y0 = (static_cast<float>(y) + 0.5F) / static_cast<float>(height) *
                         2.0F - 1.0F;
        const float sy = y0 - shiftY;
        skyBandBuY_[static_cast<std::size_t>(y)] = -look::kSkyBandSin * sy;
        skyBandBvY_[static_cast<std::size_t>(y)] = look::kSkyBandCos * sy;
        skyVignetteY2_[static_cast<std::size_t>(y)] = y0 * y0;
        for (std::size_t i = 0; i < look::kSkyLobeCount; ++i) {
            const float dy = (sy - look::kSkyLobes[i].centerY) / look::kSkyLobes[i].radiusY;
            skyLobeY_[i][static_cast<std::size_t>(y)] = std::exp(-dy * dy);
        }
    }
    for (std::size_t i = 0; i < skyExpLut_.size(); ++i) {
        skyExpLut_[i] = std::exp(-static_cast<float>(i) / 64.0F);
    }
    constexpr float kMaxRadiusSquared = 4.5F;
    const float lutScale = static_cast<float>(skyVignetteLut_.size() - 1) / kMaxRadiusSquared;
    for (std::size_t i = 0; i < skyVignetteLut_.size(); ++i) {
        skyVignetteLut_[i] =
            look::skyVignetteFromRadius2(static_cast<float>(i) / lutScale);
    }
    cv::parallel_for_(cv::Range(0, height), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            float* row = skyField_.ptr<float>(y);
            for (int x = 0; x < width; ++x) {
                float sky0 = 0.0F;
                float sky1 = 0.0F;
                float sky2 = 0.0F;
                skyPixel(x, y, sky0, sky1, sky2);
                const int offset = x * 3;
                row[offset] = sky0;
                row[offset + 1] = sky1;
                row[offset + 2] = sky2;
            }
        }
    });
}

void SoftwareRenderer::skyPixel(int x, int y,
                                float& sky0, float& sky1, float& sky2) const {
    const std::size_t xi = static_cast<std::size_t>(x);
    const std::size_t yi = static_cast<std::size_t>(y);
    const float bu = skyBandBuX_[xi] + skyBandBuY_[yi];
    const float bv = skyBandBvX_[xi] + skyBandBvY_[yi];
    const int bandIndex = std::clamp(
        static_cast<int>((look::kSkyBandAcrossFalloff * bv * bv +
                          look::kSkyBandAlongFalloff * bu * bu) * 64.0F),
        0, 1023);
    const float band = skyExpLut_[static_cast<std::size_t>(bandIndex)];
    const int vignetteIndex = std::clamp(
        static_cast<int>((skyVignetteX2_[xi] + skyVignetteY2_[yi]) * kVignetteLutScale),
        0, 1023);
    const float vignette = skyVignetteLut_[static_cast<std::size_t>(vignetteIndex)];
    sky0 = look::kSkyBandColor.b * band;
    sky1 = look::kSkyBandColor.g * band;
    sky2 = look::kSkyBandColor.r * band;
    for (std::size_t i = 0; i < look::kSkyLobeCount; ++i) {
        const float weight = skyLobeX_[i][xi] * skyLobeY_[i][yi];
        sky0 += look::kSkyLobes[i].color.b * weight;
        sky1 += look::kSkyLobes[i].color.g * weight;
        sky2 += look::kSkyLobes[i].color.r * weight;
    }
    const int dustIndex = std::clamp(
        static_cast<int>((look::kDustAcrossFalloff * bv * bv +
                          look::kDustAlongFalloff * bu * bu) * 64.0F),
        0, 1023);
    const float dustEnvelope = skyExpLut_[static_cast<std::size_t>(dustIndex)];
    const float dustMix = look::skySmoothStep(-look::kDustGradientHalf,
                                              look::kDustGradientHalf, bu);
    sky0 += (look::kDustViolet.b + (look::kDustCyan.b - look::kDustViolet.b) * dustMix) *
            dustEnvelope;
    sky1 += (look::kDustViolet.g + (look::kDustCyan.g - look::kDustViolet.g) * dustMix) *
            dustEnvelope;
    sky2 += (look::kDustViolet.r + (look::kDustCyan.r - look::kDustViolet.r) * dustMix) *
            dustEnvelope;
    sky0 *= vignette;
    sky1 *= vignette;
    sky2 *= vignette;
}

void SoftwareRenderer::applySkyBackdrop(cv::Mat& bgrImage, float shiftX, float shiftY,
                                        const cv::Mat* personAlpha, bool pureBlackSky) const {
    if (!pureBlackSky || bgrImage.empty() || bgrImage.type() != CV_8UC3) {
        return;
    }
    prepareSkyField(bgrImage.cols, bgrImage.rows, shiftX, shiftY);
    cv::parallel_for_(cv::Range(0, bgrImage.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* maskRow = personAlpha != nullptr ? personAlpha->ptr<float>(y) : nullptr;
            const float* skyRow = skyField_.ptr<float>(y);
            unsigned char* row = bgrImage.ptr<unsigned char>(y);
            for (int x = 0; x < bgrImage.cols; ++x) {
                const int offset = x * 3;
                if ((row[offset] | row[offset + 1] | row[offset + 2]) != 0) {
                    continue;
                }
                const float visibility = maskRow != nullptr ? 1.0F - maskRow[x] : 1.0F;
                if (visibility <= 0.001F) {
                    continue;
                }
                row[offset] = static_cast<unsigned char>(
                    std::min(255.0F, skyRow[offset] * 255.0F * visibility + 0.5F));
                row[offset + 1] = static_cast<unsigned char>(
                    std::min(255.0F, skyRow[offset + 1] * 255.0F * visibility + 0.5F));
                row[offset + 2] = static_cast<unsigned char>(
                    std::min(255.0F, skyRow[offset + 2] * 255.0F * visibility + 0.5F));
            }
        }
    });
}

void SoftwareRenderer::compositeFrame(cv::Mat& bgrImage, bool foregroundBloom,
                                      bool backgroundBloom, const cv::Mat* personAlpha,
                                      float impactPulse, float skyShiftX, float skyShiftY,
                                      bool pureBlackSky) const {
    const float inverse255 = 1.0F / 255.0F;
    const bool skyEnabled = pureBlackSky;
    if (skyEnabled) {
        prepareSkyField(bgrImage.cols, bgrImage.rows, skyShiftX, skyShiftY);
    }
    // A short exposure lift on top of the bloom pulse: both backends apply the
    // same curve so a burst matches across CPU and GPU.
    const float pulseGain = 1.0F + 0.12F * impactPulse;
    const auto toneMap = [](float value) -> float {
        if (value > 0.88F) {
            const float over = (value - 0.88F) / 0.12F;
            value = 0.88F + 0.12F * (over / (1.0F + over));
        }
        return value;
    };
    const bool profiling = bloomProfiling_;
    const auto compositeStart = ProfClock::now();
    cv::parallel_for_(cv::Range(0, bgrImage.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* fgEmission = foregroundBuffer_.ptr<float>(y);
            const float* bgEmission = backgroundBuffer_.ptr<float>(y);
            const float* skyRow = skyEnabled ? skyField_.ptr<float>(y) : nullptr;
            const float* fgBloom = foregroundBloom ? foregroundGlow_.ptr<float>(y) : nullptr;
            const float* bgBloom = backgroundBloom ? backgroundGlow_.ptr<float>(y) : nullptr;
            const float* maskRow = personAlpha != nullptr ? personAlpha->ptr<float>(y) : nullptr;
            unsigned char* cameraAndOutputRow = bgrImage.ptr<unsigned char>(y);
            for (int x = 0; x < bgrImage.cols; ++x) {
                const float backgroundVisibility = maskRow != nullptr ? 1.0F - maskRow[x] : 1.0F;
                const int offset = x * 3;
                float sky0 = 0.0F;
                float sky1 = 0.0F;
                float sky2 = 0.0F;
                if (skyEnabled &&
                    (cameraAndOutputRow[offset] | cameraAndOutputRow[offset + 1] |
                     cameraAndOutputRow[offset + 2]) == 0) {
                    sky0 = skyRow[offset] * backgroundVisibility;
                    sky1 = skyRow[offset + 1] * backgroundVisibility;
                    sky2 = skyRow[offset + 2] * backgroundVisibility;
                }
                const float fg0 = fgEmission[offset] +
                                  (fgBloom != nullptr ? fgBloom[offset] : 0.0F);
                const float fg1 = fgEmission[offset + 1] +
                                  (fgBloom != nullptr ? fgBloom[offset + 1] : 0.0F);
                const float fg2 = fgEmission[offset + 2] +
                                  (fgBloom != nullptr ? fgBloom[offset + 2] : 0.0F);
                const float bg0 = (bgEmission[offset] +
                                   (bgBloom != nullptr ? bgBloom[offset] : 0.0F)) *
                                  backgroundVisibility;
                const float bg1 = (bgEmission[offset + 1] +
                                   (bgBloom != nullptr ? bgBloom[offset + 1] : 0.0F)) *
                                  backgroundVisibility;
                const float bg2 = (bgEmission[offset + 2] +
                                   (bgBloom != nullptr ? bgBloom[offset + 2] : 0.0F)) *
                                  backgroundVisibility;
                const float value0 =
                    static_cast<float>(cameraAndOutputRow[offset]) * inverse255 +
                    sky0 + (fg0 + bg0) * look::kCompositeGain;
                const float value1 =
                    static_cast<float>(cameraAndOutputRow[offset + 1]) * inverse255 +
                    sky1 + (fg1 + bg1) * look::kCompositeGain;
                const float value2 =
                    static_cast<float>(cameraAndOutputRow[offset + 2]) * inverse255 +
                    sky2 + (fg2 + bg2) * look::kCompositeGain;
                // Tone-map the maximum channel and scale RGB uniformly.
                // Independent per-channel shoulders bleach a warm core to white.
                const float peak = std::max({value0, value1, value2});
                const float hueScale = peak > 0.88F ? toneMap(peak) / peak : 1.0F;
                const float gain = hueScale * pulseGain;
                cameraAndOutputRow[offset] = static_cast<unsigned char>(
                    std::clamp(value0 * gain, 0.0F, 1.0F) * 255.0F + 0.5F);
                cameraAndOutputRow[offset + 1] = static_cast<unsigned char>(
                    std::clamp(value1 * gain, 0.0F, 1.0F) * 255.0F + 0.5F);
                cameraAndOutputRow[offset + 2] = static_cast<unsigned char>(
                    std::clamp(value2 * gain, 0.0F, 1.0F) * 255.0F + 0.5F);
            }
        }
    });
    if (profiling) {
        bloomProfile_.compositeMs += profileMs(compositeStart);
    }
}

void SoftwareRenderer::render(cv::Mat& bgrImage, const ParticleWorld& world) const {
    VisualTuning tuning;
    cv::Mat noMask;
    render(bgrImage, world, tuning, noMask);
}

void SoftwareRenderer::render(cv::Mat& bgrImage, const ParticleWorld& world,
                              const VisualTuning& tuning, const cv::Mat& personAlpha) const {
    if (bgrImage.empty() || bgrImage.type() != CV_8UC3) {
        return;
    }
    const Camera3D& camera = world.camera();
    const float focal = camera.focalLength(bgrImage.rows);
    const bool maskValid = personAlpha.type() == CV_32FC1 && personAlpha.size() == bgrImage.size();
    const bool occlusionActive = tuning.occlusionEnabled && maskValid;

    const ParticleWorldStats worldStats = world.stats();
    bool shockwaveActive = false;
    for (const Shockwave& shockwave : world.shockwaves()) {
        shockwaveActive = shockwaveActive || shockwave.active;
    }
    // Ambient-only frames do not need HDR bloom or trails. Rendering directly
    // into the camera image keeps the idle experience comfortably real-time
    // while preserving per-pixel body occlusion for background stars.
    const float bokehRadiusLimit = sanitizeTuningValue(
        tuning.nearBokehRadiusPx, look::kAmbientBokehRadiusPx, 8.0F, 24.0F);
    if (!shockwaveActive && worldStats.ambientCount == world.activeParticleCount()) {
        applySkyBackdrop(bgrImage, camera.yawRad * look::kSkyParallax,
                         camera.pitchRad * look::kSkyParallax,
                         occlusionActive ? &personAlpha : nullptr,
                         tuning.pureBlackBackground);
        const float particleScale = std::clamp(tuning.particleSizeScale, 0.45F, 1.80F);
        const float ambientGain = look::kCompositeGain * 255.0F;
        const look::ParallaxState& parallax = world.parallax();
        const float parallaxPixels = bgrImage.cols * look::kParallaxMaxOffset;
        for (int i = 0; i < world.activeParticleCount(); ++i) {
            const Particle& particle = world.particles()[static_cast<std::size_t>(i)];
            ProjectedPoint current = camera.project(particle.position, bgrImage.cols,
                                                    bgrImage.rows);
            if (!current.visible) {
                continue;
            }
            // Reverse depth-weighted parallax: near stars drift more than far
            // ones, and occlusion depth (rotatedZ) is never altered.
            const float layerShift = parallaxPixels * look::parallaxLayerWeight(particle.visualRole);
            current.screen.x += parallax.x * layerShift;
            current.screen.y += parallax.y * layerShift;
            look::RoleStyle style =
                look::roleStyle(particle.visualRole, particle.brightness, 0.0F);
            const float rotatedZ = camera.worldToCameraRotated(particle.position)[2];
            const bool behind = occlusionActive && rotatedZ < 0.0F;
            look::applyAmbientDepth(style.color, style.energy, rotatedZ);
            // Each depth layer has its own radius cap so far, mid and near stars
            // read as separate planes regardless of size slider.
            const float maxRadius =
                look::ambientRadiusLimit(particle.visualRole, bokehRadiusLimit) * particleScale;
            float radiusPx = particle.sizeWorld * focal / current.depth * particleScale;
            radiusPx = std::clamp(radiusPx, look::kMinSpriteRadiusPx,
                                  std::max(look::kMinSpriteRadiusPx, maxRadius));
            addAmbientSprite(bgrImage, current.screen.x, current.screen.y,
                             selectSprite(radiusPx), style.color.vec(),
                             style.energy * ambientGain,
                             behind ? &personAlpha : nullptr);
            drawStarFlare(bgrImage, particle, current.screen, radiusPx, style, ambientGain,
                          behind ? &personAlpha : nullptr);
        }
        return;
    }

    if (bloomProfiling_) {
        ++bloomProfile_.frames;
    }
    if (foregroundBuffer_.size() != bgrImage.size() || foregroundBuffer_.type() != CV_32FC3) {
        foregroundBuffer_.create(bgrImage.size(), CV_32FC3);
        backgroundBuffer_.create(bgrImage.size(), CV_32FC3);
        foregroundBloomBuffer_.create(bgrImage.size(), CV_32FC3);
        backgroundBloomBuffer_.create(bgrImage.size(), CV_32FC3);
        foregroundGlow_.create(bgrImage.size(), CV_32FC3);
        backgroundGlow_.create(bgrImage.size(), CV_32FC3);
    }
    const bool bloomEnabled = tuning.bloomStrength > 0.002F;
    clearEmissionBuffers(bloomEnabled);
    cv::Mat& foreground = foregroundBuffer_;
    cv::Mat& background = backgroundBuffer_;
    bool foregroundBloomSource = false;
    bool backgroundBloomSource = false;
    const float trailGain = std::clamp(tuning.trailStrength, 0.0F, 1.80F);
    const float particleScale = std::clamp(tuning.particleSizeScale, 0.45F, 1.80F);
    // At the default ~5k density quality is unchanged. Only above that do we
    // spend fewer samples per trail, keeping the same duration/curve while
    // capping the render cost of high-density 7.5k+ presets.
    const float trailBudgetScale = 1.0F - 0.28F * std::clamp(
        (static_cast<float>(world.activeParticleCount()) - 5000.0F) / 2500.0F,
        0.0F, 1.0F);

    const auto drawTrail = [&](const Particle& particle, const ProjectedPoint& current,
                               float radiusPx, float intensity, float durationSec,
                               int maximumSamples, const cv::Vec3f& color, bool behind,
                               float curveGain, float vortex) {
        cv::Mat& layer = behind ? background : foreground;
        if (trailGain <= 0.005F || durationSec <= 0.0F) {
            return;
        }
        const float speed = vectorLength(particle.velocity);
        if (speed <= 0.08F) {
            return;
        }
        const float trailLength = std::min(0.95F, speed * durationSec);
        const cv::Vec3f previousWorld = particle.position -
                                        particle.velocity * (trailLength / speed);
        const ProjectedPoint previous = camera.project(previousWorld, bgrImage.cols,
                                                       bgrImage.rows);
        if (previous.depth <= 0.08F) {
            return;
        }
        const float dx = current.screen.x - previous.screen.x;
        const float dy = current.screen.y - previous.screen.y;
        const float screenLength = std::sqrt(dx * dx + dy * dy);
        if (screenLength < 1.0F) {
            return;
        }
        const float perpendicularX = -dy / screenLength;
        const float perpendicularY = dx / screenLength;
        // Orbit tails curl harder than straight burst tails: the same arch used
        // by the GPU ribbon is widened and spun while gathering.
        const float curveLength = std::min(22.0F, screenLength * (0.07F + 0.10F * curveGain)) *
                                  (1.0F + 0.70F * vortex);
        const float curvePhase = particle.ribbonPhase +
                                 particle.ageSec * (1.35F + 2.10F * vortex);
        const int samples = std::clamp(static_cast<int>(std::ceil(screenLength / 1.38F)),
                                       3, maximumSamples);
        for (int sample = 0; sample < samples; ++sample) {
            const float u = (static_cast<float>(sample) + 0.45F) /
                            static_cast<float>(samples);
            const float fade = std::pow(u, 1.58F);
            const float taper = 0.20F + 0.76F * std::pow(u, 0.74F);
            const float bend = std::sin(kPi * u) * std::sin(curvePhase) * curveLength * curveGain;
            const float shimmer = 0.88F + 0.12F * std::sin(u * 12.0F + curvePhase * 0.73F);
            const float sampleX = previous.screen.x + dx * u + perpendicularX * bend;
            const float sampleY = previous.screen.y + dy * u + perpendicularY * bend;
            const Sprite& tailSprite = selectSprite(
                std::max(look::kMinSpriteRadiusPx, radiusPx * taper));
            addSprite(layer, sampleX, sampleY, tailSprite, color,
                      intensity * trailGain * fade * shimmer * 0.36F);
        }
    };

    const look::ParallaxState& parallax = world.parallax();
    const float parallaxPixels = bgrImage.cols * look::kParallaxMaxOffset;
    for (int i = 0; i < world.activeParticleCount(); ++i) {
        const Particle& particle = world.particles()[static_cast<std::size_t>(i)];
        ProjectedPoint current = camera.project(particle.position, bgrImage.cols,
                                                bgrImage.rows);
        if (!current.visible) {
            continue;
        }
        if (particle.state == ParticleState::Ambient) {
            const float layerShift =
                parallaxPixels * look::parallaxLayerWeight(particle.visualRole);
            current.screen.x += parallax.x * layerShift;
            current.screen.y += parallax.y * layerShift;
        }

        // Colours are BGR emission weights shared with the D3D11 backend. Cool
        // shells and warm cores keep separated radii on purpose: overlapping the
        // two hues at one radius is what used to turn the orb grey.
        look::RoleStyle style =
            look::roleStyle(particle.visualRole, particle.brightness, worldStats.charge);
        look::applyFeedback(style, {worldStats.freezeTone, worldStats.handFade});
        const float rotatedZ = camera.worldToCameraRotated(particle.position)[2];
        if (particle.state == ParticleState::Ambient) {
            look::applyAmbientDepth(style.color, style.energy, rotatedZ);
        } else {
            look::applyEnergyDepth(rotatedZ, style.radiusScale, style.energy);
        }
        const cv::Vec3f color = style.color.vec();
        float intensity = style.energy;
        float radiusPx = particle.sizeWorld * focal / current.depth * particleScale *
                         style.radiusScale;
        float trailSeconds = style.trailSeconds;
        const float curveGain = style.trailCurve;
        float vortex = 0.0F;
        if (particle.state == ParticleState::Launched) {
            intensity *= 0.96F;
            radiusPx *= 1.04F;
        } else if (particle.state == ParticleState::Gathered) {
            // While gathered the tail wraps around the core instead of pointing
            // straight at it; length stays bounded to protect the CPU budget.
            vortex = 0.55F + 0.45F * worldStats.charge;
        }

        // Mixed scenes historically use a 13 px software cap. Apply the advanced
        // slider as a delta so its 14 px default preserves that image exactly.
        const float maxRadius = particle.visualRole == ParticleVisualRole::AmbientBokeh
                                    ? 13.0F + (bokehRadiusLimit - look::kAmbientBokehRadiusPx)
                                    : 13.0F;
        radiusPx = std::clamp(radiusPx, look::kMinSpriteRadiusPx,
                              std::max(look::kMinSpriteRadiusPx, maxRadius * particleScale));
        const bool behind = occlusionActive && rotatedZ < 0.0F;
        cv::Mat& layer = behind ? background : foreground;
        if (style.emissive) {
            (behind ? backgroundBloomSource : foregroundBloomSource) = true;
        }
        const int trailSampleBudget = particle.state == ParticleState::Gathered ? 8 : 10;
        const int budgetedTrailSamples = trailSeconds > 0.0F
                                              ? std::max(4, static_cast<int>(std::lround(
                                                               static_cast<float>(trailSampleBudget) *
                                                               trailBudgetScale)))
                                              : 0;
        drawTrail(particle, current, radiusPx, intensity, trailSeconds, budgetedTrailSamples,
                  color, behind, curveGain, vortex);
        addSprite(layer, current.screen.x, current.screen.y, selectSprite(radiusPx),
                  color, intensity);
        if (style.emissive && bloomEnabled) {
            cv::Mat& bloomLayer = behind ? backgroundBloomBuffer_ : foregroundBloomBuffer_;
            addSprite(bloomLayer, current.screen.x, current.screen.y, selectSprite(radiusPx),
                      color, intensity);
        }
    }
    drawGatherGlow(foreground, background, world, worldStats, occlusionActive, tuning);
    const int shockwaveBloom = drawShockwaves(foreground, background, world, worldStats,
                                              occlusionActive, tuning);
    foregroundBloomSource = foregroundBloomSource || (shockwaveBloom & 1) != 0;
    backgroundBloomSource = backgroundBloomSource || (shockwaveBloom & 2) != 0;

    foregroundBloomSource = foregroundBloomSource && bloomEnabled;
    backgroundBloomSource = backgroundBloomSource && bloomEnabled;
    const float bloomGain = tuning.bloomStrength;
    if (foregroundBloomSource) {
        addBloom(foregroundBloomBuffer_, bloomGain, foregroundGlow_);
    }
    if (backgroundBloomSource) {
        addBloom(backgroundBloomBuffer_, bloomGain, backgroundGlow_);
    }
    compositeFrame(bgrImage, foregroundBloomSource, backgroundBloomSource,
                   occlusionActive ? &personAlpha : nullptr,
                   std::clamp(worldStats.impactPulse, 0.0F, 1.0F),
                   camera.yawRad * look::kSkyParallax,
                   camera.pitchRad * look::kSkyParallax,
                   tuning.pureBlackBackground);
}

}  // namespace aether::particles
