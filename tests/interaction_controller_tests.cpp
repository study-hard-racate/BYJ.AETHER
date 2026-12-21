#include "gesture/GestureTypes.h"
#include "interaction/InteractionController.h"
#include "particles/Camera3D.h"
#include "particles/ParticleWorld.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace gesture = aether::gesture;
using namespace aether::particles;
using namespace aether::interaction;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

gesture::GestureSnapshot makeFrozenPinch(bool leftPinch, bool rightPinch,
                                         const cv::Point2f& leftPointer = {},
                                         const cv::Point2f& rightPointer = {}) {
    gesture::GestureSnapshot snapshot;
    snapshot.unlocked = true;
    snapshot.mode = gesture::InteractionMode::Frozen;
    snapshot.left.active = true;
    snapshot.right.active = true;
    snapshot.left.confirmedPosture = leftPinch ? gesture::HandPosture::Pinch
                                               : gesture::HandPosture::Open;
    snapshot.right.confirmedPosture = rightPinch ? gesture::HandPosture::Pinch
                                                 : gesture::HandPosture::Open;
    snapshot.left.pinchPointPx = leftPointer;
    snapshot.right.pinchPointPx = rightPointer;
    snapshot.right.palmWidthPx = 100.0F;
    return snapshot;
}

gesture::GestureSnapshot makeIdle() {
    gesture::GestureSnapshot snapshot;
    snapshot.unlocked = true;
    snapshot.mode = gesture::InteractionMode::Idle;
    snapshot.left.active = true;
    snapshot.right.active = true;
    snapshot.left.confirmedPosture = gesture::HandPosture::Neutral;
    snapshot.right.confirmedPosture = gesture::HandPosture::Open;
    return snapshot;
}

void prepareExplosion(ParticleWorld& world, Camera3D& camera) {
    world.setCamera(camera);
    world.setPalmTargetWorld({0.0F, 0.0F, 0.0F}, true);
    gesture::GestureSnapshot snapshot = makeIdle();
    gesture::GestureEvent gather;
    gather.type = gesture::GestureEventType::RightGatherStarted;
    world.handleGestureEvents({gather}, snapshot);
    for (int i = 0; i < 45; ++i) world.stepFixed();
    gesture::GestureEvent explode;
    explode.type = gesture::GestureEventType::RightReleaseExplode;
    world.handleGestureEvents({explode}, snapshot);
    for (int i = 0; i < 8; ++i) world.stepFixed();
    world.setFrozen(true);
}

int findAnchor(const ParticleWorld& world, const Camera3D& camera) {
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        const Particle& particle = world.particles()[i];
        if (particle.state != ParticleState::Exploding || particle.locallyActive) continue;
        const ProjectedPoint projected = camera.project(particle.position, 1280, 720);
        if (projected.visible && projected.screen.x > 180.0F && projected.screen.x < 1100.0F &&
            projected.screen.y > 140.0F && projected.screen.y < 580.0F) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

void testCameraOrbitAndReturn() {
    ParticleWorld world(100, 17U);
    Camera3D camera;
    world.setCamera(camera);
    InteractionController controller(camera, world);

    controller.update(makeFrozenPinch(true, false, {300.0F, 300.0F}), 1.0 / 30.0, 1280, 720);
    require(controller.status().orbitActive, "left pinch did not enter camera orbit mode");
    controller.update(makeFrozenPinch(true, false, {450.0F, 250.0F}), 1.0 / 30.0, 1280, 720);
    require(camera.yawRad > 0.08F && camera.pitchRad > 0.02F,
            "left pinch drag did not update camera yaw/pitch");
    controller.update(makeFrozenPinch(true, false, {2000.0F, -1000.0F}), 1.0 / 30.0, 1280, 720);
    require(camera.yawRad <= 0.2095F && camera.pitchRad <= 0.1048F,
            "camera orbit exceeded configured limits");

    const float lockedYaw = camera.yawRad;
    controller.update(makeFrozenPinch(false, false), 1.0 / 30.0, 1280, 720);
    require(!controller.status().orbitActive && std::abs(camera.yawRad - lockedYaw) < 1.0e-5F,
            "releasing left pinch did not lock the current camera angle");

    for (int i = 0; i < 16; ++i) {
        controller.update(makeIdle(), 1.0 / 30.0, 1280, 720);
    }
    require(std::abs(camera.yawRad) < 0.002F && std::abs(camera.pitchRad) < 0.002F,
            "camera did not smoothly return after unfreeze");

    controller.nudgeOrbit(1.0F, -1.0F, makeFrozenPinch(false, false));
    require(std::abs(camera.yawRad - 0.2094395F) < 1.0e-4F &&
                std::abs(camera.pitchRad + 0.1047198F) < 1.0e-4F,
            "keyboard orbit nudge was not clamped to limits");
}

void testGrabDragParkAndThrow() {
    ParticleWorld world(900, 77U);
    Camera3D camera;
    prepareExplosion(world, camera);
    InteractionController controller(camera, world);
    const int anchorIndex = findAnchor(world, camera);
    require(anchorIndex >= 0, "could not find visible exploding anchor particle");
    const cv::Point2f anchorScreen = camera.project(world.particles()[static_cast<std::size_t>(anchorIndex)].position,
                                                     1280, 720).screen;

    controller.update(makeFrozenPinch(false, true, {}, anchorScreen), 1.0 / 30.0, 1280, 720);
    require(controller.status().grabHeld && controller.status().selectedCount > 0,
            "right pinch did not select a local particle group");
    int selectedCount = 0;
    int unselectedIndex = -1;
    std::vector<cv::Vec3f> before(world.particles().size());
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        before[i] = world.particles()[i].position;
        if (world.particles()[i].hasSavedVelocity) ++selectedCount;
        else if (unselectedIndex < 0 && world.particles()[i].state == ParticleState::Exploding)
            unselectedIndex = static_cast<int>(i);
    }
    require(selectedCount == controller.status().selectedCount,
            "selection count does not match particles marked for local drag");

    const cv::Point2f dragged = anchorScreen + cv::Point2f(90.0F, -35.0F);
    controller.update(makeFrozenPinch(false, true, {}, dragged), 1.0 / 30.0, 1280, 720);
    bool selectedMoved = false;
    bool unselectedMoved = false;
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        const float moved = static_cast<float>(cv::norm(world.particles()[i].position - before[i]));
        if (world.particles()[i].hasSavedVelocity && moved > 0.02F) selectedMoved = true;
        if (static_cast<int>(i) == unselectedIndex && moved > 1.0e-6F) unselectedMoved = true;
    }
    require(selectedMoved && !unselectedMoved,
            "dragging moved the selected group but should not move other particles");

    controller.update(makeFrozenPinch(false, false), 1.0 / 30.0, 1280, 720);
    require(!controller.status().grabHeld && world.locallyActiveCount() == 0,
            "slow release did not park selected particles");
    const std::vector<Particle> parked = world.particles();
    world.advance(1.0);
    float maxDrift = 0.0F;
    for (std::size_t i = 0; i < parked.size(); ++i) {
        maxDrift = std::max(maxDrift, static_cast<float>(cv::norm(
                                              world.particles()[i].position - parked[i].position)));
    }
    require(maxDrift < 1.0e-6F, "parked particles moved while scene was frozen");

    // Find another visible exploding particle for a fast throw.
    int throwAnchor = -1;
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        const Particle& p = world.particles()[i];
        if (p.state != ParticleState::Exploding || p.locallyActive || p.hasSavedVelocity) continue;
        const ProjectedPoint projected = camera.project(p.position, 1280, 720);
        if (projected.visible && projected.screen.x > 200 && projected.screen.x < 1080 &&
            projected.screen.y > 150 && projected.screen.y < 570) {
            throwAnchor = static_cast<int>(i);
            break;
        }
    }
    require(throwAnchor >= 0, "could not find second particle for fast throw");
    cv::Point2f pointer = camera.project(world.particles()[static_cast<std::size_t>(throwAnchor)].position,
                                         1280, 720).screen;
    controller.update(makeFrozenPinch(false, true, {}, pointer), 1.0 / 30.0, 1280, 720);
    require(controller.status().grabHeld, "second grab failed");
    for (int i = 0; i < 5; ++i) {
        pointer += cv::Point2f(42.0F, -16.0F);
        controller.update(makeFrozenPinch(false, true, {}, pointer), 1.0 / 30.0, 1280, 720);
    }
    std::vector<cv::Vec3f> beforeThrow(world.particles().size());
    for (std::size_t i = 0; i < world.particles().size(); ++i) beforeThrow[i] = world.particles()[i].position;
    controller.update(makeFrozenPinch(false, false, {}, pointer), 1.0 / 30.0, 1280, 720);
    require(controller.status().flying && world.locallyActiveCount() > 0,
            "fast right pinch release did not launch local group");
    int unselected = -1;
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        if (!world.particles()[i].locallyActive) { unselected = static_cast<int>(i); break; }
    }
    std::vector<cv::Vec3f> beforeLocal(world.particles().size());
    for (std::size_t i = 0; i < world.particles().size(); ++i) beforeLocal[i] = world.particles()[i].position;
    controller.update(makeFrozenPinch(false, false, {}, pointer), 1.0 / 30.0, 1280, 720);
    bool localMoved = false;
    for (std::size_t i = 0; i < world.particles().size(); ++i) {
        if (world.particles()[i].locallyActive && cv::norm(world.particles()[i].position - beforeLocal[i]) > 0.01F)
            localMoved = true;
    }
    require(localMoved && cv::norm(world.particles()[static_cast<std::size_t>(unselected)].position -
                                   beforeLocal[static_cast<std::size_t>(unselected)]) < 1.0e-6F,
            "local flight moved either nothing or moved unselected particles");
}

}  // namespace

int main() {
    try {
        testCameraOrbitAndReturn();
        testGrabDragParkAndThrow();
        std::cout << "Interaction tests passed: pinch orbit, limits, lock/reset, keyboard nudge, "
                     "front-grab, local drag, park and fast throw.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Interaction test failed: " << exception.what() << '\n';
        return 1;
    }
}
