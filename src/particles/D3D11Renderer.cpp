#include "particles/D3D11Renderer.h"

#include "particles/NebulaLook.h"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <wrl/client.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

namespace aether::particles {
namespace {

using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;

constexpr int kMaxParticleInstances = 12288;
constexpr int kMaxRingInstances = 16;

struct alignas(16) FrameConstants {
    float width = 0.0F;
    float height = 0.0F;
    float directionX = 0.0F;
    float directionY = 0.0F;
    float bloomStrength = 0.0F;
    float padding0 = 0.0F;
    float skyShiftX = 0.0F;
    float skyShiftY = 0.0F;
    float exposureEv = 0.0F;
    float enhancementStrength = 0.0F;
    float cinematicStrength = 0.0F;
    float impactPulse = 0.0F;
    float whiteBalanceB = 1.0F;
    float whiteBalanceG = 1.0F;
    float whiteBalanceR = 1.0F;
    float padding4 = 0.0F;
};

struct SpriteInstance {
    float centerX = 0.0F;
    float centerY = 0.0F;
    float radius = 0.0F;
    float energy = 0.0F;
    float red = 0.0F;
    float green = 0.0F;
    float blue = 0.0F;
    float innerRatio = 0.0F;
};
static_assert(sizeof(SpriteInstance) == 32, "sprite instance layout must match HLSL");

struct RibbonInstance {
    float p0x = 0.0F;
    float p0y = 0.0F;
    float p1x = 0.0F;
    float p1y = 0.0F;
    float p2x = 0.0F;
    float p2y = 0.0F;
    float width = 1.0F;
    float energy = 0.0F;
    float red = 0.0F;
    float green = 0.0F;
    float blue = 0.0F;
    float alpha = 1.0F;
    float phase = 0.0F;
    float padding0 = 0.0F;
};
static_assert(sizeof(RibbonInstance) == 56, "ribbon instance layout must match HLSL");

struct RingInstance {
    float centerX = 0.0F;
    float centerY = 0.0F;
    float radius = 0.0F;
    float width = 1.0F;
    float energy = 0.0F;
    float red = 0.0F;
    float green = 0.0F;
    float blue = 0.0F;
    float alpha = 1.0F;
    float phase = 0.0F;
    float padding0 = 0.0F;
    float padding1 = 0.0F;
};
static_assert(sizeof(RingInstance) == 48, "ring instance layout must match HLSL");

struct Target {
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11ShaderResourceView> srv;
    int width = 0;
    int height = 0;
};

const char* kShaderSource = R"HLSL(
cbuffer FrameCB : register(b0) {
    float2 viewport;
    float2 direction;
    float bloomStrength;
    float pad0;
    float skyShiftX;
    float skyShiftY;
    float exposureEv;
    float enhancementStrength;
    float cinematicStrength;
    float impactPulse;
    float whiteBalanceB;
    float whiteBalanceG;
    float whiteBalanceR;
    float pad4;
};

SamplerState LinearSampler : register(s0);
Texture2D<float4> Texture0 : register(t0);

struct QuadIn {
    float2 corner : POSITION;
};

struct SpriteInstanceIn {
    float2 center : TEXCOORD0;
    float radius : TEXCOORD1;
    float energy : TEXCOORD2;
    float3 color : TEXCOORD3;
    float innerRatio : TEXCOORD4;
};

struct SpriteVSOut {
    float4 position : SV_POSITION;
    float2 local : TEXCOORD0;
    nointerpolation float energy : TEXCOORD1;
    float3 color : TEXCOORD2;
    nointerpolation float innerRatio : TEXCOORD3;
};

SpriteVSOut VSSprite(QuadIn quad, SpriteInstanceIn inst) {
    SpriteVSOut output;
    // radius is the outer support radius in both backends; local spans [-1,1].
    float2 pixel = inst.center + quad.corner * inst.radius;
    output.position = float4(pixel.x / viewport.x * 2.0 - 1.0,
                             1.0 - pixel.y / viewport.y * 2.0, 0.0, 1.0);
    output.local = quad.corner;
    output.energy = inst.energy;
    output.color = inst.color;
    output.innerRatio = inst.innerRatio;
    return output;
}

float4 spriteColor(SpriteVSOut input) {
    float radius = length(input.local);
    if (radius >= 1.0) discard;
    float radial = radius;
    float fadeIn = 1.0;
    if (input.innerRatio > 0.0) {
        // Exact HLSL counterpart of look::spriteWeight for the hollow shell.
        if (radius <= input.innerRatio || input.innerRatio >= 1.0) discard;
        radial = (radius - input.innerRatio) / (1.0 - input.innerRatio);
        float t = min(1.0, radial / 0.18);
        fadeIn = t * t * (3.0 - 2.0 * t);
    }
    float r2 = radial * radial;
    float edge = (1.0 - r2) * (1.0 - r2);
    float weight = exp(-4.15 * r2) * edge * fadeIn * input.energy;
    return float4(input.color * weight, weight);
}

float4 PSSprite(SpriteVSOut input) : SV_TARGET { return spriteColor(input); }

struct DualOutput {
    float4 target0 : SV_TARGET0;
    float4 target1 : SV_TARGET1;
};

DualOutput PSSpriteDual(SpriteVSOut input) {
    float4 color = spriteColor(input);
    DualOutput output;
    output.target0 = color;
    output.target1 = color;
    return output;
}

)HLSL"
R"HLSL(
struct RibbonInstanceIn {
    float2 p0 : TEXCOORD0;
    float2 p1 : TEXCOORD1;
    float2 p2 : TEXCOORD2;
    float width : TEXCOORD3;
    float energy : TEXCOORD4;
    float4 color : TEXCOORD5;
    float phase : TEXCOORD6;
};

struct RibbonVSOut {
    float4 position : SV_POSITION;
    float2 pixel : TEXCOORD0;
    float2 p0 : TEXCOORD1;
    float2 p1 : TEXCOORD2;
    float2 p2 : TEXCOORD3;
    nointerpolation float width : TEXCOORD4;
    nointerpolation float energy : TEXCOORD5;
    nointerpolation float phase : TEXCOORD6;
    float3 color : TEXCOORD7;
};

RibbonVSOut VSRibbon(QuadIn quad, RibbonInstanceIn inst) {
    RibbonVSOut output;
    float padding = inst.width * 2.4 + 4.0;
    float2 low = min(inst.p0, min(inst.p1, inst.p2)) - padding;
    float2 high = max(inst.p0, max(inst.p1, inst.p2)) + padding;
    float2 pixel = lerp(low, high, quad.corner * 0.5 + 0.5);
    output.position = float4(pixel.x / viewport.x * 2.0 - 1.0,
                             1.0 - pixel.y / viewport.y * 2.0, 0.0, 1.0);
    output.pixel = pixel;
    output.p0 = inst.p0;
    output.p1 = inst.p1;
    output.p2 = inst.p2;
    output.width = inst.width;
    output.energy = inst.energy;
    output.phase = inst.phase;
    output.color = inst.color.rgb;
    return output;
}

float2 bezier(float2 a, float2 b, float2 c, float t) {
    float one = 1.0 - t;
    return one * one * a + 2.0 * one * t * b + t * t * c;
}

float4 ribbonColor(RibbonVSOut input) {
    float bestDistance = 1.0e12;
    float bestT = 0.0;
    [unroll] for (int i = 0; i < 10; ++i) {
        float t0 = i / 10.0;
        float t1 = (i + 1) / 10.0;
        float2 a = bezier(input.p0, input.p1, input.p2, t0);
        float2 b = bezier(input.p0, input.p1, input.p2, t1);
        float2 segment = b - a;
        float denominator = max(dot(segment, segment), 1.0e-5);
        float along = saturate(dot(input.pixel - a, segment) / denominator);
        float2 closest = a + segment * along;
        float distance = dot(input.pixel - closest, input.pixel - closest);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestT = lerp(t0, t1, along);
        }
    }
    float width = max(0.48, input.width * (0.20 + 0.76 * pow(bestT, 0.74)));
    float normalized = bestDistance / (width * width);
    if (normalized >= 1.0) discard;
    float fade = pow(bestT, 1.58);
    float shimmer = 0.88 + 0.12 * sin(bestT * 12.0 + input.phase * 0.73);
    float edge = (1.0 - normalized) * (1.0 - normalized);
    float weight = exp(-2.60 * normalized) * edge * fade * shimmer * input.energy;
    return float4(input.color * weight, weight);
}

float4 PSRibbon(RibbonVSOut input) : SV_TARGET { return ribbonColor(input); }
DualOutput PSRibbonDual(RibbonVSOut input) {
    float4 color = ribbonColor(input);
    DualOutput output;
    output.target0 = color;
    output.target1 = color;
    return output;
}

struct RingInstanceIn {
    float2 center : TEXCOORD0;
    float radius : TEXCOORD1;
    float width : TEXCOORD2;
    float energy : TEXCOORD3;
    float4 color : TEXCOORD4;
    float phase : TEXCOORD5;
};

struct RingVSOut {
    float4 position : SV_POSITION;
    float2 pixel : TEXCOORD0;
    float2 center : TEXCOORD1;
    nointerpolation float radius : TEXCOORD2;
    nointerpolation float width : TEXCOORD3;
    nointerpolation float energy : TEXCOORD4;
    nointerpolation float phase : TEXCOORD5;
    float3 color : TEXCOORD6;
};

RingVSOut VSRing(QuadIn quad, RingInstanceIn inst) {
    RingVSOut output;
    float extent = inst.radius + inst.width * 2.5 + 4.0;
    float2 pixel = inst.center + quad.corner * extent;
    output.position = float4(pixel.x / viewport.x * 2.0 - 1.0,
                             1.0 - pixel.y / viewport.y * 2.0, 0.0, 1.0);
    output.pixel = pixel;
    output.center = inst.center;
    output.radius = inst.radius;
    output.width = inst.width;
    output.energy = inst.energy;
    output.phase = inst.phase;
    output.color = inst.color.rgb;
    return output;
}

float4 ringColor(RingVSOut input) {
    float2 delta = input.pixel - input.center;
    float distanceFromCenter = length(delta);
    // A wide gaussian skirt replaces the old hard one-pixel rim, so the wave
    // reads as a soft pressure shell instead of a drawn circle.
    float band = abs(distanceFromCenter - input.radius) / max(input.width, 0.5);
    if (band >= 1.75) discard;
    float angle = atan2(delta.y, delta.x);
    float inkBreak = 0.55 + 0.45 * smoothstep(-0.35, 0.45, sin(angle * 5.0 + input.phase));
    float edge = saturate(1.0 - band / 1.75);
    float weight = exp(-1.85 * band * band) * edge * edge * inkBreak * input.energy;
    return float4(input.color * weight, weight);
}

float4 PSRing(RingVSOut input) : SV_TARGET { return ringColor(input); }
DualOutput PSRingDual(RingVSOut input) {
    float4 color = ringColor(input);
    DualOutput output;
    output.target0 = color;
    output.target1 = color;
    return output;
}

)HLSL"
R"HLSL(
struct FullscreenOut {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD0;
};

FullscreenOut VSFullscreen(uint vertexId : SV_VertexID) {
    FullscreenOut output;
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    output.uv = uv;
    output.position = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return output;
}

float4 PSDownsample(FullscreenOut input) : SV_TARGET {
    return Texture0.SampleLevel(LinearSampler, input.uv, 0);
}

float4 PSBlur(FullscreenOut input) : SV_TARGET {
    static const float weights[5] = {0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216};
    float2 texel = direction / viewport;
    float4 sum = Texture0.SampleLevel(LinearSampler, input.uv, 0) * weights[0];
    [unroll] for (int i = 1; i < 5; ++i) {
        sum += Texture0.SampleLevel(LinearSampler, input.uv + texel * i, 0) * weights[i];
        sum += Texture0.SampleLevel(LinearSampler, input.uv - texel * i, 0) * weights[i];
    }
    return sum;
}

)HLSL"
R"HLSL(
Texture2D<float> MaskTexture : register(t1);
Texture2D<float4> ForegroundTexture : register(t2);
Texture2D<float4> BackgroundTexture : register(t3);
Texture2D<float4> ForegroundBloom0 : register(t4);
Texture2D<float4> ForegroundBloom1 : register(t5);
Texture2D<float4> ForegroundBloom2 : register(t6);
Texture2D<float4> BackgroundBloom0 : register(t7);
Texture2D<float4> BackgroundBloom1 : register(t8);
Texture2D<float4> BackgroundBloom2 : register(t9);

float toneChannel(float value) {
    if (value <= 0.88) return value;
    float over = value - 0.88;
    return 0.88 + 0.12 * over / (over + 0.12);
}

float3 gradeCamera(float3 value) {
    float gain = exp2(exposureEv * 0.88);
    float normalization = max(1.0e-5, 1.0 - exp(-gain));
    value.r = (1.0 - exp(-gain * saturate(value.r * whiteBalanceR))) / normalization;
    value.g = (1.0 - exp(-gain * saturate(value.g * whiteBalanceG))) / normalization;
    value.b = (1.0 - exp(-gain * saturate(value.b * whiteBalanceB))) / normalization;
    return value;
}

// Exact HLSL counterpart of look::skyDepthRgb (RGB order here, BGR in the
// shared look table). Only pure-black camera pixels receive this faint field.
float3 skyDepthColor(float2 uv) {
    float aspect = viewport.x / viewport.y;
    float x0 = (uv.x * 2.0 - 1.0) * aspect;
    float y0 = uv.y * 2.0 - 1.0;
    float sx = x0 - skyShiftX;
    float sy = y0 - skyShiftY;
    float bu = 0.9396926 * sx + 0.3420201 * sy;
    float bv = -0.3420201 * sx + 0.9396926 * sy;
    float band = exp(-3.20 * bv * bv) * exp(-0.42 * bu * bu);
    float3 sky = float3(0.028, 0.013, 0.020) * band;
    float dx1 = (sx + 0.72) / 0.95;
    float dy1 = (sy + 0.34) / 0.68;
    sky += float3(0.040, 0.028, 0.052) * exp(-(dx1 * dx1 + dy1 * dy1));
    float dx2 = (sx - 0.62) / 0.80;
    float dy2 = (sy - 0.22) / 0.58;
    sky += float3(0.042, 0.022, 0.018) * exp(-(dx2 * dx2 + dy2 * dy2));
    float dx3 = (sx - 0.04) / 1.30;
    float dy3 = (sy + 0.06) / 1.00;
    sky += float3(0.014, 0.008, 0.010) * exp(-(dx3 * dx3 + dy3 * dy3));
    // Wide violet-to-cyan dust veil, RGB order (mirror of look::kDust*).
    float dustEnvelope = exp(-0.55 * bv * bv) * exp(-0.10 * bu * bu);
    float dustMix = smoothstep(-1.55, 1.55, bu);
    float3 dustViolet = float3(0.026, 0.006, 0.033);
    float3 dustCyan = float3(0.004, 0.028, 0.028);
    sky += lerp(dustViolet, dustCyan, dustMix) * dustEnvelope;
    float radius = sqrt(x0 * x0 + y0 * y0);
    float s = saturate((radius - 0.55) / 0.95);
    float vignette = 1.0 - 0.80 * s * s * (3.0 - 2.0 * s);
    return sky * vignette;
}

float4 PSFinal(FullscreenOut input) : SV_TARGET {
    float2 texel = 1.0 / viewport;
    float3 rawCamera = Texture0.SampleLevel(LinearSampler, input.uv, 0).rgb;
    float mask = saturate(MaskTexture.SampleLevel(LinearSampler, input.uv, 0));
    float visibility = 1.0 - mask;
    float3 camera = rawCamera;
    if (enhancementStrength > 0.001) {
        camera = gradeCamera(rawCamera);
        float3 softRaw = 0.25 * (
            Texture0.SampleLevel(LinearSampler, input.uv + float2(texel.x, 0.0), 0).rgb +
            Texture0.SampleLevel(LinearSampler, input.uv - float2(texel.x, 0.0), 0).rgb +
            Texture0.SampleLevel(LinearSampler, input.uv + float2(0.0, texel.y), 0).rgb +
            Texture0.SampleLevel(LinearSampler, input.uv - float2(0.0, texel.y), 0).rgb);
        camera += (camera - gradeCamera(softRaw)) * min(0.16, enhancementStrength * 0.11);
    }
    if (cinematicStrength > 0.001) {
        float2 radius = texel * 5.0;
        float3 softRaw = gradeCamera(rawCamera);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv + float2(radius.x, 0.0), 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv - float2(radius.x, 0.0), 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv + float2(0.0, radius.y), 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv - float2(0.0, radius.y), 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv + radius * 0.7071, 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv - radius * 0.7071, 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv + float2(radius.x, -radius.y) * 0.7071, 0).rgb);
        softRaw += gradeCamera(Texture0.SampleLevel(LinearSampler, input.uv + float2(-radius.x, radius.y) * 0.7071, 0).rgb);
        softRaw /= 9.0;
        camera = lerp(camera, softRaw, visibility * min(0.40, cinematicStrength * 0.72));
        float luminance = dot(camera, float3(0.299, 0.587, 0.114));
        float3 ink = (luminance + (camera - luminance) * 0.84) * 0.94;
        camera = lerp(camera, ink, visibility * min(0.38, cinematicStrength * 0.44));
        float normalizedRadius = length(input.uv * 2.0 - 1.0);
        camera *= 1.0 - cinematicStrength * 0.26 * smoothstep(0.34, 1.20, normalizedRadius) * visibility;
    }
    float skyMask = step(rawCamera.r + rawCamera.g + rawCamera.b, 0.000001);
    camera += skyDepthColor(input.uv) * skyMask * visibility;
    float3 foreground = ForegroundTexture.SampleLevel(LinearSampler, input.uv, 0).rgb;
    float3 background = BackgroundTexture.SampleLevel(LinearSampler, input.uv, 0).rgb * visibility;
    // Wide, low-weight multi-radius taps approximate the separable quarter /
    // eighth / sixteenth halo directly from the emissive-only source. This is
    // deliberately evaluated at final composite time so no extra render-pass
    // hazards or CPU round trips are needed for the common bloom path.
    static const float radii[4] = {3.0, 7.0, 14.0, 26.0};
    static const float weights[4] = {0.050, 0.040, 0.028, 0.016};
    static const float2 taps[8] = {
        float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0),
        float2(0.7071, 0.7071), float2(-0.7071, 0.7071),
        float2(0.7071, -0.7071), float2(-0.7071, -0.7071)
    };
    float3 foregroundBloom = 0.0;
    float3 backgroundBloom = 0.0;
    // The 64-tap halo multiplies to exactly zero when bloom is disabled, so a
    // uniform branch skips the sampling entirely at no visual cost.
    [branch] if (bloomStrength > 0.002) {
        [unroll] for (int r = 0; r < 4; ++r) {
            [unroll] for (int tap = 0; tap < 8; ++tap) {
                float2 offset = taps[tap] * radii[r] * texel;
                foregroundBloom += ForegroundBloom0.SampleLevel(LinearSampler, input.uv + offset, 0).rgb * weights[r];
                backgroundBloom += BackgroundBloom0.SampleLevel(LinearSampler, input.uv + offset, 0).rgb * weights[r];
            }
        }
    }
    // Shared with the CPU renderer: same composite gain, same bloom multiplier
    // and the same short exposure lift after an impact.
    float glowGain = bloomStrength * 3.60;
    float3 color = camera + (foreground + background +
                             (foregroundBloom + backgroundBloom * visibility) * glowGain) * 1.75;
    // Maximum-channel tone mapping preserves the core hue instead of bleaching
    // each channel independently; it matches the software composite exactly.
    float peak = max(color.r, max(color.g, color.b));
    color *= peak > 0.88 ? toneChannel(peak) / peak : 1.0;
    color *= 1.0 + 0.12 * impactPulse;
    return float4(saturate(color), 1.0);
}
)HLSL";

struct Style {
    cv::Vec3f bgr{};
    float intensity = 0.0F;
    float radiusScale = 1.0F;
    float trailSeconds = 0.0F;
    float curveGain = 0.0F;
    float vortex = 0.0F;
    bool emissive = true;
};

float vectorLength(const cv::Vec3f& value) {
    return std::sqrt(std::max(0.0F, value.dot(value)));
}

Style styleFor(const Particle& particle, const ParticleWorldStats& worldStats,
               float rotatedZ) {
    look::RoleStyle shared =
        look::roleStyle(particle.visualRole, particle.brightness, worldStats.charge);
    look::applyFeedback(shared, {worldStats.freezeTone, worldStats.handFade});
    if (particle.state == ParticleState::Ambient) {
        look::applyAmbientDepth(shared.color, shared.energy, rotatedZ);
    } else {
        look::applyEnergyDepth(rotatedZ, shared.radiusScale, shared.energy);
    }
    Style style;
    style.bgr = shared.color.vec();
    style.intensity = shared.energy;
    style.radiusScale = shared.radiusScale;
    style.trailSeconds = shared.trailSeconds;
    style.curveGain = shared.trailCurve;
    style.emissive = shared.emissive;
    if (particle.state == ParticleState::Launched) {
        style.intensity *= 0.96F;
        style.radiusScale *= 1.04F;
    } else if (particle.state == ParticleState::Gathered) {
        // Curled tails while the orb is held; the vortex term matches the 0..1
        // ramp used by the software renderer's arch widening.
        style.vortex = 0.55F + 0.45F * worldStats.charge;
    }
    return style;
}

SpriteInstance makeSprite(float x, float y, float radius, float energy,
                          const cv::Vec3f& bgr, float innerRatio = 0.0F) {
    SpriteInstance instance;
    instance.centerX = x;
    instance.centerY = y;
    instance.radius = radius;
    instance.energy = energy;
    instance.red = bgr[2];
    instance.green = bgr[1];
    instance.blue = bgr[0];
    instance.innerRatio = innerRatio;
    return instance;
}

}  // namespace

struct D3D11Renderer::Impl {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11VertexShader> spriteVs;
    ComPtr<ID3D11PixelShader> spritePs;
    ComPtr<ID3D11PixelShader> spritePsDual;
    ComPtr<ID3D11VertexShader> ribbonVs;
    ComPtr<ID3D11PixelShader> ribbonPs;
    ComPtr<ID3D11PixelShader> ribbonPsDual;
    ComPtr<ID3D11VertexShader> ringVs;
    ComPtr<ID3D11PixelShader> ringPs;
    ComPtr<ID3D11PixelShader> ringPsDual;
    ComPtr<ID3D11VertexShader> fullscreenVs;
    ComPtr<ID3D11PixelShader> finalPs;
    ComPtr<ID3D11InputLayout> spriteLayout;
    ComPtr<ID3D11InputLayout> ribbonLayout;
    ComPtr<ID3D11InputLayout> ringLayout;
    ComPtr<ID3D11Buffer> quadBuffer;
    ComPtr<ID3D11Buffer> frameConstants;
    ComPtr<ID3D11RasterizerState> rasterizer;
    ComPtr<ID3D11BlendState> additiveBlend;
    ComPtr<ID3D11SamplerState> linearSampler;

    ComPtr<ID3D11Buffer> fgAmbientBuffer;
    ComPtr<ID3D11Buffer> fgEnergyBuffer;
    ComPtr<ID3D11Buffer> bgAmbientBuffer;
    ComPtr<ID3D11Buffer> bgEnergyBuffer;
    ComPtr<ID3D11Buffer> fgRibbonBuffer;
    ComPtr<ID3D11Buffer> bgRibbonBuffer;
    ComPtr<ID3D11Buffer> fgRingBuffer;
    ComPtr<ID3D11Buffer> bgRingBuffer;

    Target camera;
    Target mask;
    Target foreground;
    Target foregroundBloomSource;
    Target background;
    Target backgroundBloomSource;
    Target finalTarget;
    ComPtr<ID3D11Texture2D> staging;
    cv::Mat cameraBgra;
    std::vector<float> zeroMask;

    std::string adapter;
    std::string error;
    bool initialized = false;
    bool maskWasValid = false;
    FrameStats stats;

    template <typename T>
    void releaseCom(T& value) {
        value.Reset();
    }

    bool compile(const char* entryPoint, const char* profile,
                 ComPtr<ID3DBlob>& bytecode, std::string* outputError) {
        ComPtr<ID3DBlob> messages;
        const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
        const HRESULT hr = D3DCompile(kShaderSource, std::strlen(kShaderSource), "AETHER030.hlsl",
                                      nullptr, nullptr, entryPoint, profile, flags, 0,
                                      &bytecode, &messages);
        if (FAILED(hr)) {
            if (outputError != nullptr) {
                std::ostringstream stream;
                stream << "D3DCompile failed for " << entryPoint << " (0x" << std::hex
                       << static_cast<unsigned long>(hr) << ")";
                if (messages && messages->GetBufferPointer()) {
                    stream << ": " << static_cast<const char*>(messages->GetBufferPointer());
                }
                *outputError = stream.str();
            }
            return false;
        }
        return true;
    }

    bool createColorTarget(int width, int height, DXGI_FORMAT format, Target& target,
                           std::string* outputError) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(width);
        desc.Height = static_cast<UINT>(height);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        HRESULT hr = device->CreateTexture2D(&desc, nullptr, &target.texture);
        if (SUCCEEDED(hr)) {
            hr = device->CreateRenderTargetView(target.texture.Get(), nullptr, &target.rtv);
        }
        if (SUCCEEDED(hr)) {
            hr = device->CreateShaderResourceView(target.texture.Get(), nullptr, &target.srv);
        }
        target.width = width;
        target.height = height;
        if (FAILED(hr)) {
            if (outputError != nullptr) {
                *outputError = "could not create a D3D11 render target";
            }
            return false;
        }
        return true;
    }

    bool ensureTargets(int width, int height, std::string* outputError) {
        if (foreground.width == width && foreground.height == height && finalTarget.texture) {
            return true;
        }
        camera = {};
        mask = {};
        foreground = {};
        foregroundBloomSource = {};
        background = {};
        backgroundBloomSource = {};
        finalTarget = {};
        staging.Reset();
        if (!createColorTarget(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, camera, outputError) ||
            !createColorTarget(width, height, DXGI_FORMAT_R32_FLOAT, mask, outputError) ||
            !createColorTarget(width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, foreground, outputError) ||
            !createColorTarget(width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, foregroundBloomSource, outputError) ||
            !createColorTarget(width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, background, outputError) ||
            !createColorTarget(width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, backgroundBloomSource, outputError) ||
            !createColorTarget(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, finalTarget, outputError)) {
            return false;
        }
        D3D11_TEXTURE2D_DESC stagingDesc{};
        stagingDesc.Width = static_cast<UINT>(width);
        stagingDesc.Height = static_cast<UINT>(height);
        stagingDesc.MipLevels = 1;
        stagingDesc.ArraySize = 1;
        stagingDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        stagingDesc.SampleDesc.Count = 1;
        stagingDesc.Usage = D3D11_USAGE_STAGING;
        stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        const HRESULT hr = device->CreateTexture2D(&stagingDesc, nullptr, &staging);
        if (FAILED(hr)) {
            if (outputError != nullptr) *outputError = "could not create D3D11 readback staging texture";
            return false;
        }
        return true;
    }

    bool createDynamicBuffer(UINT byteWidth, ComPtr<ID3D11Buffer>& buffer) {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = (byteWidth + 15U) & ~15U;
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        return SUCCEEDED(device->CreateBuffer(&desc, nullptr, &buffer));
    }

    template <typename T>
    bool uploadInstances(const std::vector<T>& values, ComPtr<ID3D11Buffer>& buffer) {
        if (values.empty()) return true;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            return false;
        }
        std::memcpy(mapped.pData, values.data(), values.size() * sizeof(T));
        context->Unmap(buffer.Get(), 0);
        return true;
    }

    bool initializePipeline() {
        D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        const D3D_FEATURE_LEVEL levels[]{D3D_FEATURE_LEVEL_11_0};
        const UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
        HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
                                       levels, 1, D3D11_SDK_VERSION, &device, &level, &context);
        if (FAILED(hr)) {
            error = "D3D11 hardware device could not be created";
            return false;
        }
        ComPtr<IDXGIDevice> dxgiDevice;
        ComPtr<IDXGIAdapter> dxgiAdapter;
        if (SUCCEEDED(device.As(&dxgiDevice)) && SUCCEEDED(dxgiDevice->GetAdapter(&dxgiAdapter))) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(dxgiAdapter->GetDesc(&desc))) {
                const int size = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1,
                                                     nullptr, 0, nullptr, nullptr);
                if (size > 0) {
                    std::string name(static_cast<std::size_t>(size), '\0');
                    WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1,
                                        name.data(), size, nullptr, nullptr);
                    if (!name.empty() && name.back() == '\0') name.pop_back();
                    adapter = std::move(name);
                }
            }
        }
        if (adapter.empty()) adapter = "Windows D3D11 hardware adapter";

        ComPtr<ID3DBlob> bytecode;
        auto shader = [&](const char* entry, const char* profile, ComPtr<ID3DBlob>& code) {
            return compile(entry, profile, code, &error);
        };
        if (!shader("VSSprite", "vs_5_0", bytecode) ||
            FAILED(device->CreateVertexShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                              nullptr, &spriteVs))) return false;
        const D3D11_INPUT_ELEMENT_DESC spriteElements[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 1, offsetof(SpriteInstance, centerX), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT, 1, offsetof(SpriteInstance, radius), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 2, DXGI_FORMAT_R32_FLOAT, 1, offsetof(SpriteInstance, energy), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 3, DXGI_FORMAT_R32G32B32_FLOAT, 1, offsetof(SpriteInstance, red), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 4, DXGI_FORMAT_R32_FLOAT, 1, offsetof(SpriteInstance, innerRatio), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        };
        if (FAILED(device->CreateInputLayout(spriteElements, 6, bytecode->GetBufferPointer(),
                                             bytecode->GetBufferSize(), &spriteLayout)) ||
            !shader("PSSprite", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &spritePs)) ||
            !shader("PSSpriteDual", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &spritePsDual))) return false;

        if (!shader("VSRibbon", "vs_5_0", bytecode) ||
            FAILED(device->CreateVertexShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                              nullptr, &ribbonVs))) return false;
        const D3D11_INPUT_ELEMENT_DESC ribbonElements[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 1, offsetof(RibbonInstance, p0x), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 1, DXGI_FORMAT_R32G32_FLOAT, 1, offsetof(RibbonInstance, p1x), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 2, DXGI_FORMAT_R32G32_FLOAT, 1, offsetof(RibbonInstance, p2x), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 3, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RibbonInstance, width), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 4, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RibbonInstance, energy), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 5, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, offsetof(RibbonInstance, red), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 6, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RibbonInstance, phase), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        };
        if (FAILED(device->CreateInputLayout(ribbonElements, 8, bytecode->GetBufferPointer(),
                                             bytecode->GetBufferSize(), &ribbonLayout)) ||
            !shader("PSRibbon", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &ribbonPs)) ||
            !shader("PSRibbonDual", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &ribbonPsDual))) return false;

        if (!shader("VSRing", "vs_5_0", bytecode) ||
            FAILED(device->CreateVertexShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                              nullptr, &ringVs))) return false;
        const D3D11_INPUT_ELEMENT_DESC ringElements[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 1, offsetof(RingInstance, centerX), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RingInstance, radius), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 2, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RingInstance, width), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 3, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RingInstance, energy), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 4, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, offsetof(RingInstance, red), D3D11_INPUT_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 5, DXGI_FORMAT_R32_FLOAT, 1, offsetof(RingInstance, phase), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        };
        if (FAILED(device->CreateInputLayout(ringElements, 7, bytecode->GetBufferPointer(),
                                             bytecode->GetBufferSize(), &ringLayout)) ||
            !shader("PSRing", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &ringPs)) ||
            !shader("PSRingDual", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &ringPsDual))) return false;

        if (!shader("VSFullscreen", "vs_5_0", bytecode) ||
            FAILED(device->CreateVertexShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                              nullptr, &fullscreenVs)) ||
            !shader("PSFinal", "ps_5_0", bytecode) ||
            FAILED(device->CreatePixelShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                             nullptr, &finalPs))) return false;

        const float quad[] = {-1.0F, -1.0F, 1.0F, -1.0F, -1.0F, 1.0F,
                              -1.0F, 1.0F, 1.0F, -1.0F, 1.0F, 1.0F};
        D3D11_BUFFER_DESC quadDesc{};
        quadDesc.ByteWidth = sizeof(quad);
        quadDesc.Usage = D3D11_USAGE_IMMUTABLE;
        quadDesc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        D3D11_SUBRESOURCE_DATA quadData{quad, 0, 0};
        if (FAILED(device->CreateBuffer(&quadDesc, &quadData, &quadBuffer))) {
            error = "could not create unit quad buffer";
            return false;
        }
        D3D11_BUFFER_DESC constantsDesc{};
        constantsDesc.ByteWidth = sizeof(FrameConstants);
        constantsDesc.Usage = D3D11_USAGE_DEFAULT;
        constantsDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(device->CreateBuffer(&constantsDesc, nullptr, &frameConstants))) {
            error = "could not create frame constant buffer";
            return false;
        }
        D3D11_RASTERIZER_DESC rasterDesc{};
        rasterDesc.FillMode = D3D11_FILL_SOLID;
        rasterDesc.CullMode = D3D11_CULL_NONE;
        rasterDesc.DepthClipEnable = TRUE;
        if (FAILED(device->CreateRasterizerState(&rasterDesc, &rasterizer))) return false;
        D3D11_BLEND_DESC blendDesc{};
        blendDesc.RenderTarget[0].BlendEnable = TRUE;
        blendDesc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
        blendDesc.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
        blendDesc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        blendDesc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
        blendDesc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
        blendDesc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        if (FAILED(device->CreateBlendState(&blendDesc, &additiveBlend))) return false;
        D3D11_SAMPLER_DESC samplerDesc{};
        samplerDesc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        samplerDesc.AddressU = samplerDesc.AddressV = samplerDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        samplerDesc.ComparisonFunc = D3D11_COMPARISON_NEVER;
        samplerDesc.MinLOD = 0.0F;
        samplerDesc.MaxLOD = D3D11_FLOAT32_MAX;
        if (FAILED(device->CreateSamplerState(&samplerDesc, &linearSampler))) return false;

        const bool buffers = createDynamicBuffer(kMaxParticleInstances * sizeof(SpriteInstance), fgAmbientBuffer) &&
            createDynamicBuffer(kMaxParticleInstances * sizeof(SpriteInstance), fgEnergyBuffer) &&
            createDynamicBuffer(kMaxParticleInstances * sizeof(SpriteInstance), bgAmbientBuffer) &&
            createDynamicBuffer(kMaxParticleInstances * sizeof(SpriteInstance), bgEnergyBuffer) &&
            createDynamicBuffer(kMaxParticleInstances * sizeof(RibbonInstance), fgRibbonBuffer) &&
            createDynamicBuffer(kMaxParticleInstances * sizeof(RibbonInstance), bgRibbonBuffer) &&
            createDynamicBuffer(kMaxRingInstances * sizeof(RingInstance), fgRingBuffer) &&
            createDynamicBuffer(kMaxRingInstances * sizeof(RingInstance), bgRingBuffer);
        if (!buffers) {
            error = "could not create D3D11 dynamic instance buffers";
            return false;
        }
        initialized = true;
        return true;
    }

    void cleanupTargets() {
        camera = {}; mask = {}; foreground = {}; foregroundBloomSource = {};
        background = {}; backgroundBloomSource = {}; finalTarget = {};
        staging.Reset();
    }

    void shutdown() {
        cleanupTargets();
        initialized = false;
        device.Reset(); context.Reset();
        spriteVs.Reset(); spritePs.Reset(); spritePsDual.Reset(); ribbonVs.Reset(); ribbonPs.Reset(); ribbonPsDual.Reset();
        ringVs.Reset(); ringPs.Reset(); ringPsDual.Reset(); fullscreenVs.Reset();
        finalPs.Reset(); spriteLayout.Reset(); ribbonLayout.Reset();
        ringLayout.Reset(); quadBuffer.Reset(); frameConstants.Reset(); rasterizer.Reset();
        additiveBlend.Reset(); linearSampler.Reset(); fgAmbientBuffer.Reset();
        fgEnergyBuffer.Reset(); bgAmbientBuffer.Reset(); bgEnergyBuffer.Reset();
        fgRibbonBuffer.Reset(); bgRibbonBuffer.Reset(); fgRingBuffer.Reset(); bgRingBuffer.Reset();
    }

    void updateConstants(float width, float height, float dx = 0.0F, float dy = 0.0F,
                         float bloomStrength = 0.0F, const VideoGrade* grade = nullptr,
                         float impactPulse = 0.0F, float skyShiftX = 0.0F,
                         float skyShiftY = 0.0F) {
        FrameConstants constants;
        constants.width = width;
        constants.height = height;
        constants.directionX = dx;
        constants.directionY = dy;
        constants.bloomStrength = bloomStrength;
        constants.skyShiftX = skyShiftX;
        constants.skyShiftY = skyShiftY;
        constants.impactPulse = std::clamp(impactPulse, 0.0F, 1.0F);
        if (grade != nullptr) {
            constants.exposureEv = grade->exposureEv;
            constants.enhancementStrength = grade->enhancementStrength;
            constants.cinematicStrength = grade->cinematicStrength;
            constants.whiteBalanceB = grade->whiteBalanceB;
            constants.whiteBalanceG = grade->whiteBalanceG;
            constants.whiteBalanceR = grade->whiteBalanceR;
        }
        context->UpdateSubresource(frameConstants.Get(), 0, nullptr, &constants, 0, 0);
    }

    void setQuadAndInstanceBuffer(ID3D11Buffer* instances, UINT instanceStride) {
        ID3D11Buffer* buffers[2]{quadBuffer.Get(), instances};
        const UINT strides[2]{sizeof(float) * 2, instanceStride};
        const UINT offsets[2]{0, 0};
        context->IASetVertexBuffers(0, 2, buffers, strides, offsets);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    }

    template <typename T>
    void drawInstances(const std::vector<T>& values, ID3D11Buffer* buffer,
                       ID3D11VertexShader* vs, ID3D11PixelShader* ps,
                       ID3D11InputLayout* layout, UINT stride) {
        if (values.empty()) return;
        context->VSSetShader(vs, nullptr, 0);
        context->PSSetShader(ps, nullptr, 0);
        context->IASetInputLayout(layout);
        setQuadAndInstanceBuffer(buffer, stride);
        context->DrawInstanced(6, static_cast<UINT>(values.size()), 0, 0);
    }
};
D3D11Renderer::D3D11Renderer() : impl_(std::make_unique<Impl>()) {}
D3D11Renderer::~D3D11Renderer() { shutdown(); }

bool D3D11Renderer::initialize(std::string* errorMessage) {
    if (impl_->initialized) return true;
    impl_->error.clear();
    if (!impl_->initializePipeline()) {
        if (errorMessage != nullptr) *errorMessage = impl_->error;
        impl_->shutdown();
        return false;
    }
    return true;
}

void D3D11Renderer::shutdown() {
    if (impl_) impl_->shutdown();
}

bool D3D11Renderer::ready() const { return impl_ && impl_->initialized; }

const std::string& D3D11Renderer::adapterName() const {
    static const std::string empty;
    return impl_ ? impl_->adapter : empty;
}

const D3D11Renderer::FrameStats& D3D11Renderer::lastStats() const {
    return impl_->stats;
}

bool D3D11Renderer::render(cv::Mat& bgrImage, const ParticleWorld& world,
                           const VisualTuning& tuning, const cv::Mat& personAlpha,
                           const VideoGrade& videoGrade) {
    if (!impl_->initialized || bgrImage.empty() || bgrImage.type() != CV_8UC3 ||
        bgrImage.cols < 1 || bgrImage.rows < 1) return false;
    const auto submitStarted = Clock::now();
    const int width = bgrImage.cols;
    const int height = bgrImage.rows;
    std::string targetError;
    if (!impl_->ensureTargets(width, height, &targetError)) {
        impl_->error = targetError;
        return false;
    }

    const Camera3D& camera = world.camera();
    const ParticleWorldStats worldStats = world.stats();
    const bool maskValid = personAlpha.type() == CV_32FC1 && personAlpha.size() == bgrImage.size();
    const bool occlusionActive = tuning.occlusionEnabled && maskValid;
    const float focal = camera.focalLength(height);
    const float particleScale = std::clamp(tuning.particleSizeScale, 0.45F, 1.80F);
    const float trailGain = std::clamp(tuning.trailStrength, 0.0F, 1.80F);

    std::vector<SpriteInstance> fgAmbient;
    std::vector<SpriteInstance> fgEnergy;
    std::vector<SpriteInstance> bgAmbient;
    std::vector<SpriteInstance> bgEnergy;
    std::vector<RibbonInstance> fgRibbons;
    std::vector<RibbonInstance> bgRibbons;
    std::vector<RingInstance> fgRings;
    std::vector<RingInstance> bgRings;
    const int active = std::min(world.activeParticleCount(), static_cast<int>(world.particles().size()));
    fgAmbient.reserve(static_cast<std::size_t>(active));
    fgEnergy.reserve(static_cast<std::size_t>(active));
    bgAmbient.reserve(static_cast<std::size_t>(active));
    bgEnergy.reserve(static_cast<std::size_t>(active));
    fgRibbons.reserve(static_cast<std::size_t>(active / 3));
    bgRibbons.reserve(static_cast<std::size_t>(active / 3));

    const float bokehRadiusLimit = sanitizeTuningValue(
        tuning.nearBokehRadiusPx, look::kAmbientBokehRadiusPx, 8.0F, 24.0F);
    const look::ParallaxState& parallax = world.parallax();
    const float parallaxPixels = width * look::kParallaxMaxOffset;
    for (int i = 0; i < active; ++i) {
        const Particle& particle = world.particles()[static_cast<std::size_t>(i)];
        ProjectedPoint current = camera.project(particle.position, width, height);
        if (!current.visible) continue;
        if (particle.state == ParticleState::Ambient) {
            const float layerShift =
                parallaxPixels * look::parallaxLayerWeight(particle.visualRole);
            current.screen.x += parallax.x * layerShift;
            current.screen.y += parallax.y * layerShift;
        }
        const float rotatedZ = camera.worldToCameraRotated(particle.position)[2];
        const Style style = styleFor(particle, worldStats, rotatedZ);
        float radiusPx = particle.sizeWorld * focal / std::max(current.depth, 0.05F) * particleScale;
        const float maxRadius = particle.state == ParticleState::Ambient
                                    ? look::ambientRadiusLimit(particle.visualRole,
                                                               bokehRadiusLimit) *
                                          particleScale
                                    : 13.0F * particleScale;
        radiusPx = std::clamp(radiusPx * style.radiusScale, look::kMinSpriteRadiusPx,
                              std::max(look::kMinSpriteRadiusPx, maxRadius));
        const bool behind = occlusionActive && rotatedZ < 0.0F;
        const SpriteInstance sprite = makeSprite(current.screen.x, current.screen.y,
                                                 radiusPx, style.intensity, style.bgr);
        std::vector<SpriteInstance>& spriteTarget = particle.state == ParticleState::Ambient
                                                        ? (behind ? bgAmbient : fgAmbient)
                                                        : (behind ? bgEnergy : fgEnergy);
        if (spriteTarget.size() < static_cast<std::size_t>(kMaxParticleInstances)) {
            spriteTarget.push_back(sprite);
        }
        if (particle.state == ParticleState::Ambient &&
            (particle.visualRole == ParticleVisualRole::AmbientBokeh ||
             particle.visualRole == ParticleVisualRole::AmbientStar)) {
            // Wide low-energy halo, then a four-point flare with offsets and
            // energies from the shared look table, identical to the software path.
            const float haloRadius = std::min(
                look::kMaxSpriteRadiusPx,
                std::max(look::kMinSpriteRadiusPx,
                         radiusPx * look::kNearStarHaloRadiusScale));
            if (spriteTarget.size() < static_cast<std::size_t>(kMaxParticleInstances)) {
                spriteTarget.push_back(makeSprite(
                    current.screen.x, current.screen.y, haloRadius,
                    style.intensity * look::kNearStarHaloEnergy, style.bgr));
            }
            for (int axis = 0; axis < 2; ++axis) {
                for (int side = -1; side <= 1; side += 2) {
                    for (int step = 0; step < 3; ++step) {
                        if (spriteTarget.size() >=
                            static_cast<std::size_t>(kMaxParticleInstances)) {
                            break;
                        }
                        const float offset =
                            radiusPx * look::kNearStarRayDistance[step] * static_cast<float>(side);
                        const float spikeRadius = std::max(
                            look::kMinSpriteRadiusPx, radiusPx * look::kNearStarRayRadius[step]);
                        spriteTarget.push_back(makeSprite(
                            current.screen.x + (axis == 0 ? offset : 0.0F),
                            current.screen.y + (axis == 1 ? offset : 0.0F), spikeRadius,
                            style.intensity * look::kNearStarRayEnergy[step], style.bgr));
                    }
                }
            }
        }
        if (particle.state == ParticleState::Ambient || trailGain <= 0.005F ||
            style.trailSeconds <= 0.0F) continue;
        const float speed = vectorLength(particle.velocity);
        if (speed <= 0.08F) continue;
        const float trailLength = std::min(0.95F, speed * style.trailSeconds);
        const cv::Vec3f previousWorld = particle.position -
                                        particle.velocity * (trailLength / speed);
        const ProjectedPoint previous = camera.project(previousWorld, width, height);
        if (!previous.visible || previous.depth <= 0.08F) continue;
        const float dx = current.screen.x - previous.screen.x;
        const float dy = current.screen.y - previous.screen.y;
        const float screenLength = std::sqrt(dx * dx + dy * dy);
        if (screenLength < 1.0F) continue;
        const float curveLength = std::min(22.0F, screenLength * (0.07F + 0.10F * style.curveGain)) *
                                  (1.0F + 0.70F * style.vortex);
        const float curvePhase = particle.ribbonPhase +
                                 particle.ageSec * (1.35F + 2.10F * style.vortex);
        const float bend = curveLength * std::sin(curvePhase) * style.curveGain;
        const float perpendicularX = -dy / screenLength;
        const float perpendicularY = dx / screenLength;
        RibbonInstance ribbon;
        ribbon.p0x = previous.screen.x;
        ribbon.p0y = previous.screen.y;
        ribbon.p1x = (previous.screen.x + current.screen.x) * 0.5F + perpendicularX * bend;
        ribbon.p1y = (previous.screen.y + current.screen.y) * 0.5F + perpendicularY * bend;
        ribbon.p2x = current.screen.x;
        ribbon.p2y = current.screen.y;
        ribbon.width = std::max(look::kMinSpriteRadiusPx, radiusPx);
        ribbon.energy = style.intensity * trailGain * 0.36F;
        ribbon.red = style.bgr[2];
        ribbon.green = style.bgr[1];
        ribbon.blue = style.bgr[0];
        ribbon.phase = curvePhase;
        std::vector<RibbonInstance>& ribbonTarget = behind ? bgRibbons : fgRibbons;
        if (ribbonTarget.size() < static_cast<std::size_t>(kMaxParticleInstances)) {
            ribbonTarget.push_back(ribbon);
        }
    }

    const float impactGain = std::clamp(tuning.impactStrength, 0.0F, 1.80F);
    for (const Shockwave& shockwave : world.shockwaves()) {
        if (!shockwave.active || shockwave.lifetimeSec <= 0.0F) continue;
        const float progress = std::clamp(shockwave.ageSec / shockwave.lifetimeSec, 0.0F, 1.0F);
        const bool circleRing = shockwave.circle;
        const float fade = std::pow(1.0F - progress, circleRing ? 1.05F : 1.55F);
        const float worldRadius =
            shockwave.maxRadius * std::pow(progress, circleRing ? 0.46F : 0.58F);
        const ProjectedPoint center = camera.project(shockwave.center, width, height);
        if (!center.visible || center.depth <= 0.05F) continue;
        const bool behind = occlusionActive &&
                            camera.worldToCameraRotated(shockwave.center)[2] < 0.0F;
        std::vector<RingInstance>& rings = behind ? bgRings : fgRings;
        // The circle ring ignores a light preset: thick strokes and a gain floor.
        const float ringGain = circleRing ? std::max(impactGain, look::kCircleRingGainFloor)
                                          : impactGain;
        const float ringEnergy = circleRing ? look::kCircleRingEnergy : look::kShockwaveCoreEnergy;
        const look::Rgb coreColor =
            circleRing ? look::kCircleRingCoreColor : look::kShockwaveCoreColor;
        const look::Rgb haloColor =
            circleRing ? look::kCircleRingHaloColor : look::kShockwaveHaloColor;
        // Two concentric bands at slightly different depths: a bright narrow
        // rim leads toward the camera while a wide dim skirt trails behind, the
        // GPU counterpart of the CPU's three depth-offset strokes. Still exactly
        // two instances per shockwave (core + halo).
        const float shellOffset = circleRing
                                      ? look::shockwaveShellOffset(progress, worldRadius) * 0.40F
                                      : look::shockwaveShellOffset(progress, worldRadius);
        const ProjectedPoint frontCenter =
            camera.project({shockwave.center[0], shockwave.center[1],
                            shockwave.center[2] + shellOffset},
                           width, height);
        const ProjectedPoint backCenter =
            camera.project({shockwave.center[0], shockwave.center[1],
                            shockwave.center[2] - shellOffset},
                           width, height);
        RingInstance ring;
        ring.centerX = frontCenter.visible ? frontCenter.screen.x : center.screen.x;
        ring.centerY = frontCenter.visible ? frontCenter.screen.y : center.screen.y;
        ring.radius = worldRadius * focal /
                      std::max(0.05F, frontCenter.visible ? frontCenter.depth : center.depth);
        ring.phase = shockwave.ageSec * 3.7F + shockwave.center[0];
        ring.width = circleRing ? 5.0F : 2.4F;
        ring.energy = fade * ringEnergy * ringGain;
        ring.red = coreColor.r;
        ring.green = coreColor.g;
        ring.blue = coreColor.b;
        if (rings.size() < static_cast<std::size_t>(kMaxRingInstances)) rings.push_back(ring);
        RingInstance halo = ring;
        halo.centerX = backCenter.visible ? backCenter.screen.x : center.screen.x;
        halo.centerY = backCenter.visible ? backCenter.screen.y : center.screen.y;
        halo.radius = worldRadius * focal /
                      std::max(0.05F, backCenter.visible ? backCenter.depth : center.depth);
        halo.width = circleRing ? 16.0F : 9.0F;
        halo.energy = fade * (circleRing ? look::kCircleRingEnergy * 0.46F
                                         : look::kShockwaveHaloEnergy) *
                      ringGain;
        halo.red = haloColor.r;
        halo.green = haloColor.g;
        halo.blue = haloColor.b;
        if (rings.size() < static_cast<std::size_t>(kMaxRingInstances)) rings.push_back(halo);

        const float flashGain = circleRing
                                    ? 0.35F * (1.0F - progress)
                                    : std::clamp(worldStats.impactPulse, 0.0F, 1.0F) *
                                          (0.6F + 0.4F * shockwave.strength) * impactGain;
        if (flashGain > 0.005F) {
            const float flashRadius = shockwave.maxRadius * 0.34F * focal / center.depth;
            std::vector<SpriteInstance>& flash = behind ? bgEnergy : fgEnergy;
            for (std::size_t i = 0; i < look::kImpactGlowCount; ++i) {
                const look::GlowLayer& glow = look::kImpactGlow[i];
                if (flash.size() >= static_cast<std::size_t>(kMaxParticleInstances)) break;
                const float radius = std::min(
                    look::kMaxSpriteRadiusPx,
                    std::max(look::kMinSpriteRadiusPx, flashRadius * glow.radiusScale));
                flash.push_back(makeSprite(center.screen.x, center.screen.y, radius,
                                           glow.energy * flashGain, glow.color.vec()));
            }
        }
    }

    const BallGroup& ball = world.ball();
    if (ball.phase != BallPhase::Inactive) {
        const ProjectedPoint center = camera.project(ball.center, width, height);
        if (center.visible && center.depth > 0.05F) {
            const float charge = ball.phase == BallPhase::Gathering ? worldStats.charge : 1.0F;
            const float corePx = 0.098F * std::clamp(tuning.orbSizeScale, 0.50F, 1.80F) *
                                 (0.82F + 0.34F * charge) * focal / center.depth;
            const float glowGain = std::clamp(tuning.coreGlow, 0.0F, 2.0F) *
                                   (1.0F + 0.18F * worldStats.impactPulse);
            const bool behind = occlusionActive &&
                                camera.worldToCameraRotated(ball.center)[2] < 0.0F;
            std::vector<SpriteInstance>& glowTarget = behind ? bgEnergy : fgEnergy;
            for (std::size_t i = 0; i < look::kGatherGlowCount; ++i) {
                const look::GlowLayer& glow = look::kGatherGlow[i];
                if (glowTarget.size() >= static_cast<std::size_t>(kMaxParticleInstances)) break;
                const float radius = std::min(
                    look::kMaxSpriteRadiusPx,
                    std::max(look::kMinSpriteRadiusPx, corePx * glow.radiusScale));
                glowTarget.push_back(makeSprite(
                    center.screen.x, center.screen.y, radius,
                    glow.energy * glowGain * (0.55F + 0.45F * charge), glow.color.vec(),
                    glow.innerRatio));
            }
        }
    }

    cv::cvtColor(bgrImage, impl_->cameraBgra, cv::COLOR_BGR2BGRA);
    impl_->context->UpdateSubresource(impl_->camera.texture.Get(), 0, nullptr,
                                      impl_->cameraBgra.data, width * 4, 0);
    if (maskValid) {
        cv::Mat mask = personAlpha.isContinuous() ? personAlpha : personAlpha.clone();
        impl_->context->UpdateSubresource(impl_->mask.texture.Get(), 0, nullptr, mask.data, width * 4, 0);
        impl_->maskWasValid = true;
    } else if (impl_->maskWasValid || impl_->zeroMask.empty()) {
        impl_->zeroMask.assign(static_cast<std::size_t>(width * height), 0.0F);
        impl_->context->UpdateSubresource(impl_->mask.texture.Get(), 0, nullptr,
                                          impl_->zeroMask.data(), width * 4, 0);
        impl_->maskWasValid = false;
    }

    ID3D11DeviceContext* context = impl_->context.Get();
    ID3D11RenderTargetView* clearTargets[] = {
        impl_->foreground.rtv.Get(), impl_->foregroundBloomSource.rtv.Get(),
        impl_->background.rtv.Get(), impl_->backgroundBloomSource.rtv.Get(),
    };
    const float transparent[4]{0.0F, 0.0F, 0.0F, 0.0F};
    for (ID3D11RenderTargetView* target : clearTargets) context->ClearRenderTargetView(target, transparent);
    D3D11_VIEWPORT viewport{};
    viewport.Width = static_cast<float>(width);
    viewport.Height = static_cast<float>(height);
    viewport.MaxDepth = 1.0F;
    context->RSSetViewports(1, &viewport);
    context->RSSetState(impl_->rasterizer.Get());
    context->OMSetBlendState(impl_->additiveBlend.Get(), nullptr, 0xFFFFFFFFU);
    ID3D11SamplerState* samplers[1]{impl_->linearSampler.Get()};
    context->PSSetSamplers(0, 1, samplers);
    ID3D11Buffer* constants[1]{impl_->frameConstants.Get()};
    context->VSSetConstantBuffers(0, 1, constants);
    context->PSSetConstantBuffers(0, 1, constants);
    impl_->updateConstants(static_cast<float>(width), static_cast<float>(height));

    if (!impl_->uploadInstances(fgAmbient, impl_->fgAmbientBuffer) ||
        !impl_->uploadInstances(fgEnergy, impl_->fgEnergyBuffer) ||
        !impl_->uploadInstances(bgAmbient, impl_->bgAmbientBuffer) ||
        !impl_->uploadInstances(bgEnergy, impl_->bgEnergyBuffer) ||
        !impl_->uploadInstances(fgRibbons, impl_->fgRibbonBuffer) ||
        !impl_->uploadInstances(bgRibbons, impl_->bgRibbonBuffer) ||
        !impl_->uploadInstances(fgRings, impl_->fgRingBuffer) ||
        !impl_->uploadInstances(bgRings, impl_->bgRingBuffer)) return false;

    auto drawLayer = [&](Target& hdr, Target& bloom, const std::vector<SpriteInstance>& ambient,
                         const std::vector<SpriteInstance>& energy,
                         const std::vector<RibbonInstance>& ribbons,
                         const std::vector<RingInstance>& rings,
                         ID3D11Buffer* ambientBuffer, ID3D11Buffer* energyBuffer,
                         ID3D11Buffer* ribbonBuffer, ID3D11Buffer* ringBuffer) {
        if (!ambient.empty()) {
            ID3D11RenderTargetView* one[1]{hdr.rtv.Get()};
            context->OMSetRenderTargets(1, one, nullptr);
            impl_->drawInstances(ambient, ambientBuffer, impl_->spriteVs.Get(), impl_->spritePs.Get(),
                                 impl_->spriteLayout.Get(), sizeof(SpriteInstance));
        }
        if (!energy.empty() || !ribbons.empty() || !rings.empty()) {
            ID3D11RenderTargetView* two[2]{hdr.rtv.Get(), bloom.rtv.Get()};
            context->OMSetRenderTargets(2, two, nullptr);
            impl_->drawInstances(energy, energyBuffer, impl_->spriteVs.Get(), impl_->spritePsDual.Get(),
                                 impl_->spriteLayout.Get(), sizeof(SpriteInstance));
            impl_->drawInstances(ribbons, ribbonBuffer, impl_->ribbonVs.Get(), impl_->ribbonPsDual.Get(),
                                 impl_->ribbonLayout.Get(), sizeof(RibbonInstance));
            impl_->drawInstances(rings, ringBuffer, impl_->ringVs.Get(), impl_->ringPsDual.Get(),
                                 impl_->ringLayout.Get(), sizeof(RingInstance));
        }
    };
    drawLayer(impl_->foreground, impl_->foregroundBloomSource, fgAmbient, fgEnergy,
              fgRibbons, fgRings, impl_->fgAmbientBuffer.Get(), impl_->fgEnergyBuffer.Get(),
              impl_->fgRibbonBuffer.Get(), impl_->fgRingBuffer.Get());
    drawLayer(impl_->background, impl_->backgroundBloomSource, bgAmbient, bgEnergy,
              bgRibbons, bgRings, impl_->bgAmbientBuffer.Get(), impl_->bgEnergyBuffer.Get(),
              impl_->bgRibbonBuffer.Get(), impl_->bgRingBuffer.Get());
    ID3D11RenderTargetView* noTargets[1]{nullptr};
    context->OMSetRenderTargets(1, noTargets, nullptr);

    context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFU);
    ID3D11ShaderResourceView* finalViews[10]{
        impl_->camera.srv.Get(), impl_->mask.srv.Get(), impl_->foreground.srv.Get(),
        impl_->background.srv.Get(), impl_->foregroundBloomSource.srv.Get(),
        impl_->foregroundBloomSource.srv.Get(), impl_->foregroundBloomSource.srv.Get(),
        impl_->backgroundBloomSource.srv.Get(), impl_->backgroundBloomSource.srv.Get(),
        impl_->backgroundBloomSource.srv.Get(),
    };
    // Both bloom sources stay black when nothing emissive was drawn; the taps
    // would sample black and multiply to zero either way, so the shader gets
    // zero gain and skips them entirely with a bit-identical result.
    const bool bloomSourcesEmpty = fgEnergy.empty() && bgEnergy.empty() &&
                                   fgRibbons.empty() && bgRibbons.empty() &&
                                   fgRings.empty() && bgRings.empty();
    // Bloom strength is preset-driven; both backends feed the same gain so they
    // flare the same way.
    impl_->updateConstants(static_cast<float>(width), static_cast<float>(height),
                           0.0F, 0.0F,
                           !bloomSourcesEmpty && tuning.bloomStrength > 0.002F
                               ? tuning.bloomStrength
                               : 0.0F,
                           &videoGrade, worldStats.impactPulse,
                           camera.yawRad * look::kSkyParallax,
                           camera.pitchRad * look::kSkyParallax);
    D3D11_VIEWPORT fullViewport{};
    fullViewport.Width = static_cast<float>(width);
    fullViewport.Height = static_cast<float>(height);
    fullViewport.MaxDepth = 1.0F;
    context->RSSetViewports(1, &fullViewport);
    context->PSSetShaderResources(0, 10, finalViews);
    ID3D11RenderTargetView* finalView[1]{impl_->finalTarget.rtv.Get()};
    context->OMSetRenderTargets(1, finalView, nullptr);
    context->VSSetShader(impl_->fullscreenVs.Get(), nullptr, 0);
    context->PSSetShader(impl_->finalPs.Get(), nullptr, 0);
    context->IASetInputLayout(nullptr);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->Draw(3, 0);
    ID3D11ShaderResourceView* nullViews[10]{};
    context->PSSetShaderResources(0, 10, nullViews);
    context->OMSetRenderTargets(1, noTargets, nullptr);

    context->CopyResource(impl_->staging.Get(), impl_->finalTarget.texture.Get());
    context->Flush();
    const auto submitFinished = Clock::now();
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(impl_->staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        impl_->error = "D3D11 completed-frame readback failed";
        return false;
    }
    cv::Mat bgra(height, width, CV_8UC4, mapped.pData, mapped.RowPitch);
    cv::cvtColor(bgra, bgrImage, cv::COLOR_BGRA2BGR);
    context->Unmap(impl_->staging.Get(), 0);
    const auto readbackFinished = Clock::now();
    impl_->stats.foregroundSprites = static_cast<int>(fgAmbient.size() + fgEnergy.size());
    impl_->stats.backgroundSprites = static_cast<int>(bgAmbient.size() + bgEnergy.size());
    impl_->stats.ribbons = static_cast<int>(fgRibbons.size() + bgRibbons.size());
    impl_->stats.rings = static_cast<int>(fgRings.size() + bgRings.size());
    impl_->stats.submitMs = std::chrono::duration<double, std::milli>(submitFinished - submitStarted).count();
    impl_->stats.readbackMs = std::chrono::duration<double, std::milli>(readbackFinished - submitFinished).count();
    return true;
}

}  // namespace aether::particles
