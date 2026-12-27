#include "particles/SoftwareRenderer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace aether::particles {
namespace {

constexpr float kTwoPi = 6.28318530717958647692F;
constexpr float kPi = 3.14159265358979323846F;
constexpr float kMaxEmission = 8.0F;
constexpr float kCompositeGain = 1.08F;

float vectorLength(const cv::Vec3f& value) {
    return std::sqrt(value.dot(value));
}

}  // namespace

SoftwareRenderer::SoftwareRenderer() {
    for (int diameter : {3, 5, 7, 9, 13, 17, 25, 33, 41, 49}) {
        Sprite sprite;
        sprite.diameter = diameter;
        sprite.weights.resize(static_cast<std::size_t>(diameter * diameter));
        const float radius = static_cast<float>(diameter - 1) * 0.5F;
        for (int y = 0; y < diameter; ++y) {
            for (int x = 0; x < diameter; ++x) {
                const float dx = (static_cast<float>(x) - radius) / std::max(1.0F, radius);
                const float dy = (static_cast<float>(y) - radius) / std::max(1.0F, radius);
                const float r2 = dx * dx + dy * dy;
                const float weight = r2 < 1.0F
                                         ? std::exp(-4.15F * r2) * (1.0F - r2) * (1.0F - r2)
                                         : 0.0F;
                sprite.weights[static_cast<std::size_t>(y * diameter + x)] = weight;
            }
        }
        sprites_.push_back(std::move(sprite));
    }
}

const SoftwareRenderer::Sprite& SoftwareRenderer::selectSprite(float radiusPx) const {
    const int desired = std::max(3, static_cast<int>(std::ceil(radiusPx * 4.0F)));
    for (const Sprite& sprite : sprites_) {
        if (sprite.diameter >= desired) {
            return sprite;
        }
    }
    return sprites_.back();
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
    cv::resize(emission, bloomQuarter_, quarterSize, 0.0, 0.0, cv::INTER_AREA);

    // The caller supplies an emissive-only buffer (never the finished camera
    // image), so ambient smoke and bright windows cannot become Bloom sources.
    const float radiusScale = 0.88F + 0.24F * std::clamp(strength, 0.0F, 1.5F);
    cv::GaussianBlur(bloomQuarter_, bloomTight_, cv::Size(0, 0), 1.55F * radiusScale);

    cv::resize(bloomQuarter_, bloomEighth_, eighthSize, 0.0, 0.0, cv::INTER_AREA);
    cv::GaussianBlur(bloomEighth_, bloomWide_, cv::Size(0, 0), 2.35F * radiusScale);
    cv::resize(bloomWide_, bloomWideQuarter_, quarterSize, 0.0, 0.0, cv::INTER_LINEAR);

    cv::resize(bloomEighth_, bloomSixteenth_,
               cv::Size(std::max(1, bloomEighth_.cols / 2),
                        std::max(1, bloomEighth_.rows / 2)),
               0.0, 0.0, cv::INTER_AREA);
    cv::GaussianBlur(bloomSixteenth_, bloomHaze_, cv::Size(0, 0), 2.25F * radiusScale);
    cv::resize(bloomHaze_, bloomHazeQuarter_, quarterSize, 0.0, 0.0, cv::INTER_LINEAR);

    cv::addWeighted(bloomTight_, 0.36F, bloomWideQuarter_, 0.40F, 0.0, bloomCombined_);
    cv::addWeighted(bloomCombined_, 1.0F, bloomHazeQuarter_, 0.30F, 0.0, bloomCombined_);
    bloomCombined_.convertTo(bloomHalfGlow_, CV_32FC3, strength * 3.40F);
    cv::resize(bloomHalfGlow_, glow, emission.size(), 0.0, 0.0, cv::INTER_LINEAR);
}

int SoftwareRenderer::drawShockwaves(cv::Mat& foreground, cv::Mat& background,
                                     const ParticleWorld& world, bool occlusionActive) const {
    const Camera3D& camera = world.camera();
    int bloomSources = 0;
    for (const Shockwave& shockwave : world.shockwaves()) {
        if (!shockwave.active || shockwave.lifetimeSec <= 0.0F || foreground.empty()) {
            continue;
        }
        const float progress = std::clamp(shockwave.ageSec / shockwave.lifetimeSec, 0.0F, 1.0F);
        const float fade = std::pow(1.0F - progress, 1.35F);
        const float radius = shockwave.maxRadius * std::pow(progress, 0.58F);
        std::vector<cv::Point> points;
        points.reserve(49);
        for (int i = 0; i <= 48; ++i) {
            const float angle = kTwoPi * static_cast<float>(i) / 48.0F;
            const cv::Vec3f worldPoint{
                shockwave.center[0] + std::cos(angle) * radius,
                shockwave.center[1] + std::sin(angle) * radius,
                shockwave.center[2],
            };
            const ProjectedPoint projected = camera.project(worldPoint, foreground.cols,
                                                             foreground.rows);
            if (!projected.visible) {
                points.clear();
                break;
            }
            points.emplace_back(static_cast<int>(std::lround(projected.screen.x)),
                                static_cast<int>(std::lround(projected.screen.y)));
        }
        if (points.size() < 2) {
            continue;
        }
        if (ringMask_.size() != foreground.size() || ringMask_.type() != CV_8UC1) {
            ringMask_.create(foreground.size(), CV_8UC1);
        }
        ringMask_.setTo(cv::Scalar::all(0));
        const int thickness = progress < 0.28F ? 2 : 1;
        cv::polylines(ringMask_, points, false,
                      cv::Scalar(std::clamp(255.0F * fade, 0.0F, 255.0F)),
                      thickness, cv::LINE_AA);
        std::vector<cv::Point> activePixels;
        cv::findNonZero(ringMask_, activePixels);
        const bool behind = occlusionActive &&
                            camera.worldToCameraRotated(shockwave.center)[2] < 0.0F;
        cv::Mat& target = behind ? background : foreground;
        bloomSources |= behind ? 2 : 1;
        const cv::Vec3f color{0.72F, 0.62F, 0.52F};
        for (const cv::Point& point : activePixels) {
            const float alpha = static_cast<float>(ringMask_.at<unsigned char>(point)) /
                                255.0F;
            float* pixel = target.ptr<float>(point.y) + point.x * 3;
            const float energy = alpha * fade * 0.36F;
            pixel[0] = std::min(kMaxEmission, pixel[0] + color[0] * energy);
            pixel[1] = std::min(kMaxEmission, pixel[1] + color[1] * energy);
            pixel[2] = std::min(kMaxEmission, pixel[2] + color[2] * energy);
        }
    }
    return bloomSources;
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
    if (!shockwaveActive && worldStats.ambientCount == world.activeParticleCount()) {
        const float particleScale = std::clamp(tuning.particleSizeScale, 0.45F, 1.80F);
        for (int i = 0; i < world.activeParticleCount(); ++i) {
            const Particle& particle = world.particles()[static_cast<std::size_t>(i)];
            const ProjectedPoint current = camera.project(particle.position, bgrImage.cols,
                                                           bgrImage.rows);
            if (!current.visible) {
                continue;
            }
            const bool behind = occlusionActive &&
                                camera.worldToCameraRotated(particle.position)[2] < 0.0F;
            float radiusPx = particle.sizeWorld * focal / current.depth * particleScale;
            radiusPx = std::clamp(radiusPx, 0.52F, 12.0F * particleScale);
            cv::Vec3f color{0.55F, 0.40F, 0.32F};
            float strengthGain = 0.44F;
            float radiusScale = 1.08F;
            if (particle.visualRole == ParticleVisualRole::StarDust) {
                color = {0.92F, 0.70F, 0.42F};
                strengthGain = 0.52F;
                radiusScale = 0.95F;
            } else if (particle.visualRole == ParticleVisualRole::WarmMote) {
                color = {0.28F, 0.52F, 0.95F};
                strengthGain = 0.60F;
                radiusScale = 0.88F;
            }
            radiusPx = std::max(0.48F, radiusPx * radiusScale);
            const float strength = particle.brightness * strengthGain * kCompositeGain * 255.0F;
            addAmbientSprite(bgrImage, current.screen.x, current.screen.y,
                             selectSprite(radiusPx), color, strength,
                             behind ? &personAlpha : nullptr);
        }
        return;
    }

    if (foregroundBuffer_.size() != bgrImage.size() || foregroundBuffer_.type() != CV_32FC3) {
        foregroundBuffer_.create(bgrImage.size(), CV_32FC3);
        backgroundBuffer_.create(bgrImage.size(), CV_32FC3);
        foregroundBloomBuffer_.create(bgrImage.size(), CV_32FC3);
        backgroundBloomBuffer_.create(bgrImage.size(), CV_32FC3);
        foregroundGlow_.create(bgrImage.size(), CV_32FC3);
        backgroundGlow_.create(bgrImage.size(), CV_32FC3);
    }
    foregroundBuffer_.setTo(cv::Scalar::all(0.0));
    backgroundBuffer_.setTo(cv::Scalar::all(0.0));
    foregroundBloomBuffer_.setTo(cv::Scalar::all(0.0));
    backgroundBloomBuffer_.setTo(cv::Scalar::all(0.0));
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
                               float curveGain) {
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
        const float curveLength = std::min(18.0F, screenLength * (0.07F + 0.10F * curveGain));
        const float curvePhase = particle.ribbonPhase + particle.ageSec * 1.35F;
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
            const Sprite& tailSprite = selectSprite(std::max(0.55F, radiusPx * taper));
            addSprite(layer, sampleX, sampleY, tailSprite, color,
                      intensity * trailGain * fade * shimmer * 0.36F);
        }
    };

    for (int i = 0; i < world.activeParticleCount(); ++i) {
        const Particle& particle = world.particles()[static_cast<std::size_t>(i)];
        const ProjectedPoint current = camera.project(particle.position, bgrImage.cols,
                                                       bgrImage.rows);
        if (!current.visible) {
            continue;
        }

        // Colours are BGR emission weights. Cool ink and smoke carry the
        // volume; warm gold/vermilion is reserved for small energy cores and
        // embers so dense overlap cannot converge on a solid white disc.
        cv::Vec3f color{0.55F, 0.40F, 0.32F};
        float intensity = particle.brightness * 0.25F;
        float radiusPx = particle.sizeWorld * focal / current.depth * particleScale;
        float trailSeconds = 0.0F;
        int trailSamples = 0;
        float curveGain = 0.25F;
        switch (particle.visualRole) {
            case ParticleVisualRole::InkSmoke:
                color = {0.55F, 0.40F, 0.32F};
                intensity = particle.brightness * 0.25F;
                break;
            case ParticleVisualRole::StarDust:
                color = {0.92F, 0.70F, 0.42F};
                intensity = particle.brightness * 0.37F;
                break;
            case ParticleVisualRole::WarmMote:
                color = {0.28F, 0.52F, 0.95F};
                intensity = particle.brightness * 0.42F;
                break;
            case ParticleVisualRole::EnergyCore:
                color = {0.14F, 0.42F, 1.00F};
                intensity = particle.brightness * (0.44F + 0.12F * worldStats.charge);
                radiusPx *= 0.84F + 0.12F * worldStats.charge;
                trailSeconds = 0.040F;
                trailSamples = 8;
                curveGain = 0.20F;
                break;
            case ParticleVisualRole::EnergyShell:
                color = {0.90F, 0.64F, 0.44F};
                intensity = particle.brightness * 0.44F;
                trailSeconds = 0.046F;
                trailSamples = 9;
                curveGain = 0.45F;
                break;
            case ParticleVisualRole::EnergyRibbon:
                color = {0.95F, 0.52F, 0.46F};
                intensity = particle.brightness * 0.55F;
                radiusPx *= 0.86F;
                trailSeconds = 0.092F;
                trailSamples = 14;
                curveGain = 1.0F;
                break;
            case ParticleVisualRole::EnergyAura:
                color = {0.68F, 0.48F, 0.40F};
                intensity = particle.brightness * 0.24F;
                radiusPx *= 1.22F;
                trailSeconds = 0.052F;
                trailSamples = 8;
                curveGain = 0.72F;
                break;
            case ParticleVisualRole::InkPlume:
                color = {0.72F, 0.55F, 0.42F};
                intensity = particle.brightness * 0.32F;
                radiusPx *= 1.16F;
                trailSeconds = 0.070F;
                trailSamples = 9;
                curveGain = 0.85F;
                break;
            case ParticleVisualRole::Ember:
                color = {0.16F, 0.40F, 1.00F};
                intensity = particle.brightness * 0.58F;
                radiusPx *= 0.82F;
                trailSeconds = 0.108F;
                trailSamples = 14;
                curveGain = 0.38F;
                break;
        }
        if (particle.state == ParticleState::Launched) {
            intensity *= 0.94F;
            radiusPx *= 1.04F;
        } else if (particle.state == ParticleState::Gathered) {
            trailSeconds *= 0.58F;
        }

        radiusPx = std::clamp(radiusPx, 0.52F, 12.0F * particleScale);
        const bool behind = occlusionActive &&
                            camera.worldToCameraRotated(particle.position)[2] < 0.0F;
        cv::Mat& layer = behind ? background : foreground;
        if (particle.state != ParticleState::Ambient) {
            (behind ? backgroundBloomSource : foregroundBloomSource) = true;
        }
        const int budgetedTrailSamples = trailSamples > 0
                                              ? std::max(4, static_cast<int>(std::lround(
                                                                static_cast<float>(trailSamples) *
                                                                trailBudgetScale)))
                                              : 0;
        drawTrail(particle, current, radiusPx, intensity, trailSeconds, budgetedTrailSamples,
                  color, behind, curveGain);
        addSprite(layer, current.screen.x, current.screen.y, selectSprite(radiusPx),
                  color, intensity);
        if (particle.state != ParticleState::Ambient) {
            cv::Mat& bloomLayer = behind ? backgroundBloomBuffer_ : foregroundBloomBuffer_;
            addSprite(bloomLayer, current.screen.x, current.screen.y, selectSprite(radiusPx),
                      color, intensity * 0.82F);
        }
    }
    const int shockwaveBloom = drawShockwaves(foreground, background, world, occlusionActive);
    foregroundBloomSource = foregroundBloomSource || (shockwaveBloom & 1) != 0;
    backgroundBloomSource = backgroundBloomSource || (shockwaveBloom & 2) != 0;

    const bool bloomEnabled = tuning.bloomStrength > 0.002F;
    foregroundBloomSource = foregroundBloomSource && bloomEnabled;
    backgroundBloomSource = backgroundBloomSource && bloomEnabled;
    if (foregroundBloomSource) {
        addBloom(foregroundBloomBuffer_, tuning.bloomStrength, foregroundGlow_);
    }
    if (backgroundBloomSource) {
        addBloom(backgroundBloomBuffer_, tuning.bloomStrength, backgroundGlow_);
    }
    const float inverse255 = 1.0F / 255.0F;
    const auto toneMap = [](float value) -> unsigned char {
        if (value > 0.88F) {
            const float over = (value - 0.88F) / 0.12F;
            value = 0.88F + 0.12F * (over / (1.0F + over));
        }
        return static_cast<unsigned char>(value * 255.0F + 0.5F);
    };
    for (int y = 0; y < bgrImage.rows; ++y) {
        const float* fgEmission = foreground.ptr<float>(y);
        const float* bgEmission = background.ptr<float>(y);
        const float* fgBloom = foregroundBloomSource ? foregroundGlow_.ptr<float>(y) : nullptr;
        const float* bgBloom = backgroundBloomSource ? backgroundGlow_.ptr<float>(y) : nullptr;
        const float* maskRow = occlusionActive ? personAlpha.ptr<float>(y) : nullptr;
        unsigned char* cameraAndOutputRow = bgrImage.ptr<unsigned char>(y);
        for (int x = 0; x < bgrImage.cols; ++x) {
            const float backgroundVisibility = maskRow != nullptr ? 1.0F - maskRow[x] : 1.0F;
            const int offset = x * 3;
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
            cameraAndOutputRow[offset] = toneMap(
                static_cast<float>(cameraAndOutputRow[offset]) * inverse255 +
                (fg0 + bg0) * kCompositeGain);
            cameraAndOutputRow[offset + 1] = toneMap(
                static_cast<float>(cameraAndOutputRow[offset + 1]) * inverse255 +
                (fg1 + bg1) * kCompositeGain);
            cameraAndOutputRow[offset + 2] = toneMap(
                static_cast<float>(cameraAndOutputRow[offset + 2]) * inverse255 +
                (fg2 + bg2) * kCompositeGain);
        }
    }
}

}  // namespace aether::particles
