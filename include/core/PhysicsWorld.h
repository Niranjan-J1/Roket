#pragma once
#include "core/RigidBody.h"
#include "core/Integrator.h"
#include <vector>

// Integration method selectable at runtime
// This lets you switch between Euler and RK4 and compare behaviour live
enum class IntegrationMethod
{
    Euler,
    RK4
};

class PhysicsWorld
{
public:
    // ─── World parameters ─────────────────────────────────────────────────
    // These are tunable from the UI parameter panel at runtime
    Vec2  gravity;            // metres per second squared, default (0, -9.81)
    float airDensity;         // kg/m³, used for drag calculations later
    float windForce;          // lateral wind disturbance, newtons
    float windAngle;          // direction of wind in radians

    // ─── Simulation state ─────────────────────────────────────────────────
    float  accumulator;       // leftover time from last frame, fixed timestep pattern
    float  fixedTimestep;     // physics runs at this rate regardless of frame rate
    float  simulationTime;    // total elapsed simulation time in seconds
    bool   isPaused;          // freeze the simulation without destroying state

    IntegrationMethod integrationMethod;

    // ─── Constructor ──────────────────────────────────────────────────────
    PhysicsWorld();

    // ─── Body management ──────────────────────────────────────────────────
    // PhysicsWorld owns all bodies — callers get a pointer back for reading
    RigidBody* addBody(float mass, float inertia);
    void       removeBody(RigidBody* body);
    void       clearBodies();

    // ─── Simulation step ──────────────────────────────────────────────────
    // Call this every frame with the real elapsed time (delta time)
    // Internally uses a fixed timestep accumulator pattern for stability
    void step(float deltaTime);

    // ─── Parameter control ────────────────────────────────────────────────
    void setGravity(float y);
    void setWindForce(float force, float angle);
    void setIntegrationMethod(IntegrationMethod method);
    void pause();
    void resume();
    void reset();

    // ─── Accessors ────────────────────────────────────────────────────────
    const std::vector<RigidBody*>& getBodies() const { return bodies; }
    float getSimulationTime() const { return simulationTime; }

private:
    std::vector<RigidBody*> bodies;

    // Internal fixed timestep update — called by step() potentially multiple times
    void fixedUpdate(float dt);

    // Apply all world forces to a body (gravity, wind, drag)
    void applyWorldForces(RigidBody* body, float dt);

    // The derivative evaluator passed to RK4
    // Has to be a free function or static because of the function pointer signature
    static RigidBodyDerivative evaluateDerivative(
        const RigidBodyState& state,
        float t,
        float dt
    );
};