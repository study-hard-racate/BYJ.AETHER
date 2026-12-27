#include "particles/LocalGrabField.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aether::particles;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<Particle> makeParticles() {
    std::vector<Particle> particles(16);
    for (std::size_t i = 0; i < particles.size(); ++i) {
        particles[i].position = {static_cast<float>(i) * 0.035F - 0.25F,
                                 (static_cast<int>(i % 5) - 2) * 0.03F,
                                 0.2F};
        particles[i].velocity = {};
        particles[i].generation = static_cast<std::uint32_t>(100 + i);
        particles[i].twinklePhase = static_cast<float>(i) * 0.73F;
        particles[i].state = ParticleState::Exploding;
    }
    return particles;
}

void testCoreAuraResponseAndContinuousRelease() {
    LocalGrabField field;
    std::vector<Particle> particles = makeParticles();
    const std::vector<int> core{0, 1, 2, 3, 4};
    const std::vector<int> aura{5, 6, 7, 8, 9};
    const int outside = 12;
    const cv::Vec3f originalOutside = particles[static_cast<std::size_t>(outside)].position;
    field.begin(particles, static_cast<int>(particles.size()), core, aura, {0.0F, 0.0F, 0.2F});
    const LocalGrabField::Snapshot begun = field.snapshot();
    require(begun.active && begun.coreHandles == 5 && begun.auraHandles == 5,
            "local field did not create separate core and aura handles");
    for (int index : core) {
        require(particles[static_cast<std::size_t>(index)].hasSavedVelocity,
                "selected core particle was not marked for local grabbing");
    }

    for (int i = 0; i < 24; ++i) {
        field.drag(particles, {1.15F, 0.18F, 0.2F}, 1.0F / 60.0F);
    }
    const float coreMove = static_cast<float>(cv::norm(particles[2].position -
                                                       cv::Vec3f{-0.18F, -0.06F, 0.2F}));
    const float auraMove = static_cast<float>(cv::norm(particles[7].position -
                                                       cv::Vec3f{-0.005F, 0.0F, 0.2F}));
    require(coreMove > 0.08F, "elastic core did not follow the dragged anchor");
    require(auraMove > 0.001F && auraMove < coreMove,
            "aura must respond more softly than the held core");
    require(cv::norm(particles[static_cast<std::size_t>(outside)].position - originalOutside) < 1.0e-7,
            "particle outside core/aura influence moved");
    require(field.snapshot().stretch > 1.0F, "dragging did not produce measurable stretch");
    for (const Particle& particle : particles) {
        require(std::isfinite(particle.position[0]) && std::isfinite(particle.position[1]) &&
                    std::isfinite(particle.position[2]) &&
                    std::isfinite(particle.velocity[0]) && std::isfinite(particle.velocity[1]) &&
                    std::isfinite(particle.velocity[2]),
                "local field produced a non-finite particle state");
    }

    std::vector<cv::Vec3f> beforeRelease;
    beforeRelease.reserve(particles.size());
    for (const Particle& particle : particles) {
        beforeRelease.push_back(particle.position);
    }
    field.drag(particles, {0.65F, -0.10F, 0.2F}, 1.0F / 60.0F);
    for (std::size_t i = 0; i < particles.size(); ++i) {
        beforeRelease[i] = particles[i].position;
    }
    field.release(particles);
    require(!field.active(), "release did not clear local handles");
    for (std::size_t i = 0; i < particles.size(); ++i) {
        require(cv::norm(particles[i].position - beforeRelease[i]) < 1.0e-7,
                "release teleported a particle back to an old position");
        require(!particles[i].hasSavedVelocity && !particles[i].locallyActive,
                "release left selection flags behind");
    }
}

void testStaleGenerationAndCancellation() {
    LocalGrabField field;
    std::vector<Particle> particles = makeParticles();
    field.begin(particles, static_cast<int>(particles.size()), {0, 1, 2}, {3, 4}, {0.0F, 0.0F, 0.2F});
    const cv::Vec3f firstPosition = particles[0].position;
    ++particles[0].generation;  // Simulates a pool slot being respawned.
    field.drag(particles, {1.0F, 0.0F, 0.2F}, 1.0F / 60.0F);
    require(cv::norm(particles[0].position - firstPosition) < 1.0e-8,
            "a stale handle wrote into a recycled particle slot");

    const cv::Vec3f secondBeforeCancel = particles[2].position;
    field.clear(&particles);
    require(!field.active(), "cancel did not clear local field handles");
    require(cv::norm(particles[2].position - secondBeforeCancel) < 1.0e-7,
            "cancellation moved the held cloud");
    require(!particles[2].hasSavedVelocity && !particles[2].locallyActive,
            "cancellation left stale selection state");

    // Invalid targets and extreme dt values must remain harmless.
    field.begin(particles, static_cast<int>(particles.size()), {1}, {2}, {0.0F, 0.0F, 0.2F});
    field.drag(particles, {std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.2F}, 0.08F);
    field.drag(particles, {2.0F, 0.5F, 0.2F}, 5.0F);
    for (const Particle& particle : particles) {
        require(std::isfinite(particle.position[0]) && std::isfinite(particle.velocity[0]),
                "invalid drag input escaped finite-value protection");
    }
}

}  // namespace

int main() {
    try {
        testCoreAuraResponseAndContinuousRelease();
        testStaleGenerationAndCancellation();
        std::cout << "Local grab field tests passed: core/aura separation, elasticity, "
                     "continuous release, stale-generation protection and cancellation.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Local grab field test failed: " << exception.what() << '\n';
        return 1;
    }
}
