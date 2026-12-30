#include "gesture/GestureTypes.h"
#include "particles/Camera3D.h"
#include "particles/ParticleWorld.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aether::particles;
namespace gesture = aether::gesture;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

gesture::GestureEvent makeEvent(gesture::GestureEventType type) {
    gesture::GestureEvent event;
    event.type = type;
    return event;
}

void beginGather(ParticleWorld& world, const cv::Vec3f& target) {
    world.setPalmTargetWorld(target, true);
    gesture::GestureSnapshot snapshot;
    world.handleGestureEvents({makeEvent(gesture::GestureEventType::RightGatherStarted)}, snapshot);
}

float averageDistance(const std::vector<Particle>& particles, const std::vector<int>& members,
                      const cv::Vec3f& center) {
    double sum = 0.0;
    for (int index : members) {
        const cv::Vec3f delta = particles[static_cast<std::size_t>(index)].position - center;
        sum += std::sqrt(delta.dot(delta));
    }
    return members.empty() ? 0.0F : static_cast<float>(sum / static_cast<double>(members.size()));
}

void testPoolAndAmbientDeterminism() {
    ParticleWorld first(500, 12345U);
    ParticleWorld second(500, 12345U);
    require(first.stats().ambientCount == 500, "pool was not initialized as ambient particles");
    for (int i = 0; i < 180; ++i) {
        first.stepFixed();
        second.stepFixed();
    }
    for (std::size_t i = 0; i < first.particles().size(); ++i) {
        require(cv::norm(first.particles()[i].position - second.particles()[i].position) < 1.0e-7,
                "ambient simulation is not deterministic for a fixed seed");
    }
}

void testGatherAndExplosion() {
    ParticleWorld world(2000, 42U);
    const cv::Vec3f target{0.25F, 0.08F, 0.0F};
    beginGather(world, target);
    const BallGroup& ball = world.ball();
    require(ball.phase == BallPhase::Gathering && ball.members.size() == 1600,
            "gather did not select the configured nearby particle group");
    const float before = averageDistance(world.particles(), ball.members, target);
    const std::vector<int> members = ball.members;
    for (int i = 0; i < 60; ++i) {
        world.stepFixed();
    }
    const float gathered = averageDistance(world.particles(), members, target);
    require(gathered < before * 0.72F, "gathered particles did not converge on the palm target");
    const ParticleWorldStats gatherStats = world.stats();
    require(gatherStats.gatheredCount == 1600 && gatherStats.ambientCount == 400 &&
                gatherStats.charge > 0.60F,
            "gather state counts or charge are incorrect");

    gesture::GestureSnapshot snapshot;
    world.handleGestureEvents({makeEvent(gesture::GestureEventType::RightReleaseExplode)}, snapshot);
    require(world.ball().phase == BallPhase::Inactive, "energy ball remained active after explosion");
    require(world.stats().explodingCount == 1600, "explosion did not release gathered particles");
    require(std::any_of(world.shockwaves().begin(), world.shockwaves().end(),
                        [](const Shockwave& wave) { return wave.active; }),
            "explosion did not spawn a shockwave");
    const float radiusBefore = averageDistance(world.particles(), members, target);
    for (int i = 0; i < 12; ++i) {
        world.stepFixed();
    }
    const float radiusAfter = averageDistance(world.particles(), members, target);
    require(radiusAfter > radiusBefore * 1.20F, "explosion particles did not expand outward");

    for (int i = 0; i < 260; ++i) {
        world.stepFixed();
    }
    const ParticleWorldStats recycled = world.stats();
    require(recycled.explodingCount == 0 && recycled.ambientCount == 2000,
            "expired explosion particles did not return to the fixed pool");
}

void testLaunchFlightAndBurst() {
    ParticleWorld world(2000, 7U);
    Camera3D camera;
    world.setCamera(camera);
    beginGather(world, {0.0F, 0.0F, 0.0F});
    for (int i = 0; i < 45; ++i) {
        world.stepFixed();
    }

    gesture::GestureEvent launch = makeEvent(gesture::GestureEventType::RightReleaseLaunch);
    launch.motion.valid = true;
    launch.motion.directionPxPerSec = {520.0F, -260.0F};
    launch.motion.averageSpeedPalmWidthsPerSec = 4.2F;
    gesture::GestureSnapshot snapshot;
    world.handleGestureEvents({launch}, snapshot);
    require(world.ball().phase == BallPhase::Launched, "launch event did not enter flight phase");
    const cv::Vec3f startCenter = world.ball().center;
    require(world.stats().launchedCount == 1600, "launched group has wrong particle count");
    for (int i = 0; i < 12; ++i) {
        world.stepFixed();
    }
    require(world.ball().center[0] > startCenter[0] + 0.15F &&
                world.ball().center[1] > startCenter[1] + 0.05F,
            "launched energy ball did not follow the gesture direction");

    for (int i = 0; i < 36; ++i) {
        world.stepFixed();
    }
    require(world.ball().phase == BallPhase::Inactive, "launched ball did not burst after flight");
    require(world.stats().launchedCount == 0 && world.stats().explodingCount == 1600,
            "launched particles did not transition to explosion");
}

void testFreezeContinuity() {
    ParticleWorld continuous(800, 99U);
    ParticleWorld paused(800, 99U);
    for (ParticleWorld* world : {&continuous, &paused}) {
        beginGather(*world, {0.1F, -0.05F, 0.0F});
        for (int i = 0; i < 30; ++i) {
            world->stepFixed();
        }
        gesture::GestureSnapshot snapshot;
        world->handleGestureEvents({makeEvent(gesture::GestureEventType::RightReleaseExplode)}, snapshot);
        for (int i = 0; i < 10; ++i) {
            world->stepFixed();
        }
    }

    for (int i = 0; i < 100; ++i) {
        continuous.stepFixed();
    }

    paused.setFrozen(true);
    paused.advance(10.0);
    paused.stepFixed();
    paused.setFrozen(false);
    for (int i = 0; i < 100; ++i) {
        paused.stepFixed();
    }

    require(std::abs(continuous.stats().sceneTimeSec - paused.stats().sceneTimeSec) < 1.0e-9,
            "scene clocks diverged after freeze/resume");
    for (std::size_t i = 0; i < continuous.particles().size(); ++i) {
        const Particle& a = continuous.particles()[i];
        const Particle& b = paused.particles()[i];
        require(cv::norm(a.position - b.position) < 2.0e-5F &&
                    cv::norm(a.velocity - b.velocity) < 2.0e-5F,
                "particle state diverged after freeze/resume");
        require(a.state == b.state && std::abs(a.ageSec - b.ageSec) < 1.0e-6F &&
                    std::abs(a.lifetimeSec - b.lifetimeSec) < 1.0e-6F,
                "particle timers or states changed during freeze");
    }
    for (std::size_t i = 0; i < continuous.shockwaves().size(); ++i) {
        require(std::abs(continuous.shockwaves()[i].ageSec - paused.shockwaves()[i].ageSec) < 1.0e-6F,
                "shockwave timer changed during freeze");
    }
}

void testImpactPulseEnvelope() {
    ParticleWorld world(1000, 0xA37E2026ULL);
    world.setPalmTargetWorld({0.0F, 0.08F, 0.0F}, true);
    gesture::GestureSnapshot snapshot;
    gesture::GestureEvent gather;
    gather.type = gesture::GestureEventType::RightGatherStarted;
    world.handleGestureEvents({gather}, snapshot);
    for (int i = 0; i < 120; ++i) world.stepFixed();
    require(world.stats().impactPulse == 0.0F, "gathering must not emit an impact pulse");
    gesture::GestureEvent release;
    release.type = gesture::GestureEventType::RightReleaseExplode;
    world.handleGestureEvents({release}, snapshot);
    world.stepFixed();
    const float initial = world.stats().impactPulse;
    require(initial > 0.90F && initial <= 1.0F, "release pulse did not start near full strength");
    for (int i = 0; i < 12; ++i) world.stepFixed();
    const float decayed = world.stats().impactPulse;
    require(decayed > 0.0F && decayed < initial * 0.65F, "impact pulse did not decay promptly");
    for (int i = 0; i < 40; ++i) world.stepFixed();
    require(world.stats().impactPulse == 0.0F, "impact pulse outlived the shockwave");
    require(std::none_of(world.shockwaves().begin(), world.shockwaves().end(),
                         [](const Shockwave& shockwave) { return shockwave.active; }),
            "expired shockwave was not recycled");
}

void testChargeRingAndFeedbackEnvelopes() {
    ParticleWorld world(2000, 42U);
    require(world.stats().freezeTone == 0.0F && world.stats().handFade == 0.0F,
            "feedback envelopes must be idle on an untouched scene");

    const cv::Vec3f target{0.0F, 0.0F, 0.0F};
    beginGather(world, target);
    for (int i = 0; i < 45; ++i) {
        world.stepFixed();
    }

    int ringCount = 0;
    double radiusSum = 0.0;
    float radiusMin = 1.0e9F;
    float radiusMax = 0.0F;
    for (int index : world.ball().members) {
        const Particle& particle = world.particles()[static_cast<std::size_t>(index)];
        if (particle.visualRole != ParticleVisualRole::EnergyRing) {
            continue;
        }
        ++ringCount;
        const float radius = cv::norm(particle.position - target);
        radiusSum += radius;
        radiusMin = std::min(radiusMin, radius);
        radiusMax = std::max(radiusMax, radius);
        require(particle.orbitElevation == 0.0F,
                "charging ring particles must stay on one flat band");
    }
    require(ringCount >= static_cast<int>(world.ball().members.size() / 16),
            "gather no longer forms a charging ring");
    const float ringMeanRadius = static_cast<float>(radiusSum / static_cast<double>(ringCount));
    require(ringMeanRadius > 0.12F && ringMeanRadius < 0.34F,
            "charging ring radius drifted away from the orb surface");
    require(radiusMax - radiusMin < ringMeanRadius * 0.5F,
            "charging ring particles are not clustered into a readable band");

    // Freeze: the tone ramps in while time is held, then decays after release.
    world.setFrozen(true);
    const double frozenSceneTime = world.stats().sceneTimeSec;
    for (int i = 0; i < 2; ++i) {
        world.advance(0.1);
    }
    const float midTone = world.stats().freezeTone;
    require(midTone > 0.45F && midTone < 0.85F, "freeze tone did not ramp smoothly");
    for (int i = 0; i < 3; ++i) {
        world.advance(0.1);
    }
    require(world.stats().freezeTone >= 0.99F, "freeze tone never solidified");
    require(std::abs(world.stats().sceneTimeSec - frozenSceneTime) < 1.0e-9,
            "freeze feedback must not advance the simulation clock");

    world.setFrozen(false);
    for (int i = 0; i < 4; ++i) {
        world.advance(0.1);
    }
    require(world.stats().freezeTone == 0.0F, "freeze tone did not clear after resume");

    // Hand loss: fade in while lost, then ease back once the hand returns.
    world.setHandFeedback(true);
    for (int i = 0; i < 6; ++i) {
        world.advance(0.1);
    }
    require(world.stats().handFade >= 0.99F, "lost hand never faded the field");

    world.setHandFeedback(false);
    for (int i = 0; i < 9; ++i) {
        world.advance(0.1);
    }
    require(world.stats().handFade == 0.0F, "hand fade did not recover after reacquire");
}

void testPrayerBridgeCompression() {
    ParticleWorld world(2000, 7U);
    const cv::Vec3f leftAnchor{-0.6F, 0.0F, 0.0F};
    const cv::Vec3f rightAnchor{0.6F, 0.0F, 0.0F};
    world.setPrayerState(true, 0.0F, leftAnchor, rightAnchor);
    require(world.ball().phase == BallPhase::Gathering,
            "prayer bridge did not start a charge between the palms");
    for (int i = 0; i < 45; ++i) {
        world.stepFixed();
    }

    const auto spread = [&](float& along, float& across) {
        double alongSum = 0.0;
        double acrossSum = 0.0;
        for (int index : world.ball().members) {
            const cv::Vec3f delta =
                world.particles()[static_cast<std::size_t>(index)].position - world.ball().center;
            alongSum += std::abs(delta[0]);
            acrossSum += std::sqrt(delta[1] * delta[1] + delta[2] * delta[2]);
        }
        const double count =
            static_cast<double>(std::max<std::size_t>(1, world.ball().members.size()));
        along = static_cast<float>(alongSum / count);
        across = static_cast<float>(acrossSum / count);
    };

    float alongBefore = 0.0F;
    float acrossBefore = 0.0F;
    spread(alongBefore, acrossBefore);

    world.setPrayerState(true, 1.0F, leftAnchor, rightAnchor);
    for (int i = 0; i < 60; ++i) {
        world.stepFixed();
    }
    float alongAfter = 0.0F;
    float acrossAfter = 0.0F;
    spread(alongAfter, acrossAfter);
    require(acrossAfter < acrossBefore * 0.85F,
            "prayer bridge did not compress across the palm axis");
    require(alongAfter > acrossAfter,
            "prayer bridge did not stretch along the palm axis");
    // Stronger bridge: a tight bright band plus a bloom pulse the renderers read.
    require(acrossAfter < acrossBefore * 0.70F,
            "prayer bridge band is not tight enough to read on a black sky");
    require(world.stats().prayerGlow >= 0.55F,
            "prayer bridge does not feed the bloom pulse");

    world.setPrayerState(false, 0.0F, leftAnchor, rightAnchor);
    require(world.ball().phase == BallPhase::Inactive,
            "separating the palms did not release the bridge");
    require(world.stats().explodingCount > 0,
            "bridge release did not burst the stored charge");
}

void testCircleVortexField() {
    ParticleWorld twisted(1000, 21U);
    ParticleWorld reference(1000, 21U);
    for (int i = 0; i < 60; ++i) {
        twisted.stepFixed();
        reference.stepFixed();
    }

    twisted.applyCircleVortex({0.0F, 0.0F, 0.0F}, 1, 1.0F);
    require(twisted.stats().vortexActive, "circle vortex did not arm");
    twisted.stepFixed();
    reference.stepFixed();

    int movedInBand = 0;
    int movedOutside = 0;
    for (int i = 0; i < 1000; ++i) {
        const Particle& base = reference.particles()[static_cast<std::size_t>(i)];
        const Particle& item = twisted.particles()[static_cast<std::size_t>(i)];
        const float planar = std::sqrt(base.position[0] * base.position[0] +
                                       base.position[1] * base.position[1]);
        const float shift = cv::norm(item.position - base.position);
        if (planar > 0.20F && planar < 1.35F) {
            if (shift > 1.0e-4F) {
                ++movedInBand;
            }
        } else if (planar > 2.20F) {
            if (shift > 1.0e-6F) {
                ++movedOutside;
            }
        }
    }
    require(movedInBand > 40, "circle vortex did not twist the ambient ring");
    require(movedOutside == 0, "circle vortex reached stars outside its ring band");

    // The ring must stay visible for at least 1.5 s (the user reported the old
    // 0.95 s effect as "invisible"), and it decays after that.
    for (int i = 0; i < 90; ++i) {
        twisted.stepFixed();
    }
    require(twisted.stats().vortexActive, "circle vortex faded before 1.5 s");
    for (int i = 0; i < 45; ++i) {
        twisted.stepFixed();
    }
    require(!twisted.stats().vortexActive, "circle vortex never expired");

    // The dedicated ring owns its own two second life and must not rely on the
    // burst exposure pulse, which would keep the whole frame lifted.
    {
        ParticleWorld ringWorld(1500, 33U);
        for (int i = 0; i < 20; ++i) {
            ringWorld.stepFixed();
        }
        ringWorld.applyCircleVortex({0.0F, 0.0F, 0.0F}, 1, 1.0F);
        const auto circleRing = [&]() -> const Shockwave* {
            for (const Shockwave& shockwave : ringWorld.shockwaves()) {
                if (shockwave.active && shockwave.circle) {
                    return &shockwave;
                }
            }
            return nullptr;
        };
        const Shockwave* ring = circleRing();
        require(ring != nullptr, "the circle gesture spawned no ring");
        require(ring->lifetimeSec >= 1.90F, "the circle ring is shorter than two seconds");
        require(ringWorld.stats().circleFlash > 0.9F,
                "the circle trigger did not fire its full-frame flash");
        // The ring must not keep the burst exposure lift up: after the short flash
        // the frame returns to normal while the ring is still drawing.
        for (int i = 0; i < 40; ++i) {
            ringWorld.stepFixed();
        }
        require(ringWorld.stats().impactPulse < 0.20F,
                "the circle ring holds the burst exposure lift for its whole life");
        require(circleRing() != nullptr, "the circle ring died with the flash");
        // A light look must not shrink the ring below the visible size.
        ringWorld.setOrbSizeScale(0.50F);
        ringWorld.applyCircleVortex({0.0F, 0.0F, 0.0F}, 1, 1.0F);
        ring = circleRing();
        require(ring != nullptr && ring->maxRadius >= 1.0F,
                "a light look shrank the circle ring below the visible size");
        for (int i = 0; i < 60; ++i) {
            ringWorld.stepFixed();
        }
        require(ringWorld.stats().circleFlash == 0.0F, "the circle flash never decayed");
    }
    // Ring particles are pulled onto one radius, so the swirl reads as a ring.
    ParticleWorld suction(1500, 21U);
    for (int i = 0; i < 30; ++i) {
        suction.stepFixed();
    }
    const auto meanBandRadius = [&](const ParticleWorld& target) {
        double sum = 0.0;
        int count = 0;
        for (int i = 0; i < 1000; ++i) {
            const Particle& item = target.particles()[static_cast<std::size_t>(i)];
            const float planar = std::sqrt(item.position[0] * item.position[0] +
                                           item.position[1] * item.position[1]);
            if (planar > 0.20F && planar < 0.70F) {
                sum += std::abs(planar - 0.78F);
                ++count;
            }
        }
        return count > 0 ? static_cast<float>(sum / count) : 0.0F;
    };
    const float spreadBefore = meanBandRadius(suction);
    suction.applyCircleVortex({0.0F, 0.0F, 0.0F}, 1, 1.0F);
    for (int i = 0; i < 30; ++i) {
        suction.stepFixed();
    }
    const float spreadAfter = meanBandRadius(suction);
    require(spreadAfter < spreadBefore,
            "circle vortex does not pull the inner stars onto the ring radius");
}

void testCameraRoundTrip() {    Camera3D camera;
    camera.yawRad = 0.21F;
    camera.pitchRad = -0.09F;
    const cv::Point2f pixel{931.0F, 247.0F};
    const cv::Vec3f world = camera.unprojectToPlaneZ(pixel, 1280, 720, -0.15F);
    require(std::abs(world[2] + 0.15F) < 1.0e-4F, "unprojection missed the requested depth plane");
    const ProjectedPoint projected = camera.project(world, 1280, 720);
    require(projected.visible && std::abs(projected.screen.x - pixel.x) < 0.02F &&
                std::abs(projected.screen.y - pixel.y) < 0.02F,
            "camera projection/unprojection round trip failed");
}

}  // namespace

int main() {
    try {
        testPoolAndAmbientDeterminism();
        testGatherAndExplosion();
        testLaunchFlightAndBurst();
        testFreezeContinuity();
        testImpactPulseEnvelope();
        testChargeRingAndFeedbackEnvelopes();
        testPrayerBridgeCompression();
        testCircleVortexField();
        testCameraRoundTrip();
        std::cout << "Particle world tests passed: deterministic pool, palm gather, explosion, "
                     "directed launch, burst, freeze continuity, impact pulse, charging ring, "
                     "freeze/hand-loss feedback, prayer bridge compression and camera "
                     "projection.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Particle world test failed: " << exception.what() << '\n';
        return 1;
    }
}
