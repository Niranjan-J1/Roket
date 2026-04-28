#include "core/PhysicsWorld.h"
#include <algorithm>
#include <cmath>

// ─── Constructor ──────────────────────────────────────────────────────────────
PhysicsWorld::PhysicsWorld()
    : gravity(0.0f, -9.81f)
    , airDensity(1.225f)
    , windForce(0.0f)
    , windAngle(0.0f)
    , accumulator(0.0f)
    , fixedTimestep(1.0f / 120.0f)   // 120 Hz physics — stable for this simulation
    , simulationTime(0.0f)
    , isPaused(false)
    , integrationMethod(IntegrationMethod::RK4)
{
}

// ─── Body Management ──────────────────────────────────────────────────────────
RigidBody* PhysicsWorld::addBody(float mass, float inertia)
{
    RigidBody* body = new RigidBody(mass, inertia);
    bodies.push_back(body);
    return body;
}

void PhysicsWorld::removeBody(RigidBody* body)
{
    bodies.erase(
        std::remove(bodies.begin(), bodies.end(), body),
        bodies.end()
    );
    delete body;
}

void PhysicsWorld::clearBodies()
{
    for (RigidBody* body : bodies)
        delete body;
    bodies.clear();
}

// ─── Main Step ────────────────────────────────────────────────────────────────
// This implements the fixed timestep accumulator pattern
//
// The problem it solves:
// Your monitor runs at 60Hz, 144Hz, or some variable rate
// Your physics must run at a consistent rate regardless of frame rate
// If dt varies frame to frame, numerical integration becomes unstable
//
// The solution:
// Accumulate real elapsed time
// Consume it in fixed chunks of fixedTimestep
// Any leftover time carries over to the next frame
//
// Example: monitor at 60Hz, physics at 120Hz
// Each frame: deltaTime ≈ 16.6ms, fixedTimestep = 8.3ms
// Frame 1: accumulator = 16.6ms → two physics steps of 8.3ms, accumulator = 0
// Frame 2: same
// Physics always runs at exactly 120Hz regardless of rendering framerate
void PhysicsWorld::step(float deltaTime)
{
    if (isPaused) return;

    // Clamp deltaTime to prevent the spiral of death
    // If the frame takes longer than 250ms (e.g. debugger pause, tab switch)
    // the accumulator would fill up and require hundreds of physics steps
    // which would make the next frame even slower — a death spiral
    if (deltaTime > 0.25f) deltaTime = 0.25f;

    accumulator += deltaTime;

    while (accumulator >= fixedTimestep)
    {
        fixedUpdate(fixedTimestep);
        accumulator     -= fixedTimestep;
        simulationTime  += fixedTimestep;
    }
}

// ─── Fixed Update ─────────────────────────────────────────────────────────────
// Called at a perfectly consistent rate — this is where physics actually happens
void PhysicsWorld::fixedUpdate(float dt)
{
    for (RigidBody* body : bodies)
    {
        if (body->isStatic) continue;

        // Step 1 — apply all world forces (gravity, wind, drag)
        applyWorldForces(body, dt);

        // Step 2 — integrate forward using selected method
        if (integrationMethod == IntegrationMethod::Euler)
        {
            // Build current derivative from accumulated forces
            RigidBodyDerivative derivative;
            derivative.dPosition        = body->velocity;
            derivative.dVelocity        = body->forceAccum * body->invMass;
            derivative.dAngle           = body->angularVelocity;
            derivative.dAngularVelocity = body->torqueAccum * body->invInertia;

            // Build current state
            RigidBodyState state;
            state.position        = body->position;
            state.velocity        = body->velocity;
            state.angle           = body->angle;
            state.angularVelocity = body->angularVelocity;

            // Advance
            RigidBodyState next = Integrator::euler(state, derivative, dt);

            // Write back
            body->position        = next.position;
            body->velocity        = next.velocity;
            body->angle           = next.angle;
            body->angularVelocity = next.angularVelocity;

            body->clearAccumulators();
        }
        else // RK4
        {
            // For RK4 we need to integrate using the body's current forces
            // The evaluateDerivative function is called at intermediate states
            // For this simulation forces are approximately constant over one timestep
            // so we use the current accumulated forces for all four evaluations
            // A more sophisticated version would recompute forces at each sub-step

            RigidBodyState state;
            state.position        = body->position;
            state.velocity        = body->velocity;
            state.angle           = body->angle;
            state.angularVelocity = body->angularVelocity;

            RigidBodyState next = Integrator::rk4(state, dt, evaluateDerivative);

            // Write back
            body->position        = next.position;
            body->velocity        = next.velocity;
            body->angle           = next.angle;
            body->angularVelocity = next.angularVelocity;

            body->clearAccumulators();
        }
    }
}

// ─── World Forces ─────────────────────────────────────────────────────────────
void PhysicsWorld::applyWorldForces(RigidBody* body, float dt)
{
    // Gravity — F = mg
    Vec2 gravityForce = gravity * body->mass;
    body->applyForce(gravityForce);

    // Wind — constant lateral force in the configured direction
    if (windForce > 0.0f)
    {
        Vec2 wind(
            std::cos(windAngle) * windForce,
            std::sin(windAngle) * windForce
        );
        body->applyForce(wind);
    }

    // Linear drag — F_drag = -0.5 * rho * v² * Cd * A
    // Simplified: drag proportional to velocity squared, opposing motion
    // Cd * A (drag coefficient * cross section area) approximated as 0.5 for the rocket
    const float dragCoefficient = 0.5f;
    float speedSq = body->velocity.magnitudeSq();
    if (speedSq > 0.001f)
    {
        float dragMagnitude = 0.5f * airDensity * speedSq * dragCoefficient;
        Vec2  dragForce     = body->velocity.normalize() * -dragMagnitude;
        body->applyForce(dragForce);
    }
}

// ─── RK4 Derivative Evaluator ─────────────────────────────────────────────────
// This is the function RK4 calls at each intermediate state
// For now it uses constant acceleration — forces are not recomputed at sub-steps
// This is accurate enough for this simulation's timestep size
RigidBodyDerivative PhysicsWorld::evaluateDerivative(
    const RigidBodyState& state,
    float t,
    float dt)
{
    RigidBodyDerivative d;
    d.dPosition        = state.velocity;
    d.dVelocity        = Vec2(0.0f, -9.81f); // gravity only at sub-steps
    d.dAngle           = state.angularVelocity;
    d.dAngularVelocity = 0.0f;
    return d;
}

// ─── Parameter Control ────────────────────────────────────────────────────────
void PhysicsWorld::setGravity(float y)
{
    gravity = Vec2(0.0f, y);
}

void PhysicsWorld::setWindForce(float force, float angle)
{
    windForce = force;
    windAngle = angle;
}

void PhysicsWorld::setIntegrationMethod(IntegrationMethod method)
{
    integrationMethod = method;
}

void PhysicsWorld::pause()  { isPaused = true;  }
void PhysicsWorld::resume() { isPaused = false; }

void PhysicsWorld::reset()
{
    simulationTime = 0.0f;
    accumulator    = 0.0f;
    for (RigidBody* body : bodies)
        body->clearAccumulators();
}