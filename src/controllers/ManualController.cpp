#include "controllers/ManualController.h"
#include <algorithm>

ManualController::ManualController(GLFWwindow* window)
    : window(window)
    , currentThrottle(0.0f)
    , currentGimbal(0.0f)
    , throttleStep(0.5f)
    , gimbalStep(1.0f)
{
}

ControlCommand ManualController::update(const RocketState& state, float dt)
{
    // ── Throttle ──────────────────────────────────────────────────────────
    // W / Up arrow    → increase throttle
    // S / Down arrow  → decrease throttle
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)
    {
        currentThrottle += throttleStep * dt;
    }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)
    {
        currentThrottle -= throttleStep * dt;
    }

    // ── Gimbal ────────────────────────────────────────────────────────────
    // A / Left arrow  → gimbal left
    // D / Right arrow → gimbal right
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)
    {
        currentGimbal -= gimbalStep * dt;
    }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS)
    {
        currentGimbal += gimbalStep * dt;
    }

    // ── Space → cut engines immediately ───────────────────────────────────
    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
        currentThrottle = 0.0f;

    // Clamp to valid ranges
    currentThrottle = std::clamp(currentThrottle, 0.0f, 1.0f);
    currentGimbal   = std::clamp(currentGimbal, -0.5f, 0.5f);

    return { currentThrottle, currentGimbal };
}

void ManualController::reset()
{
    currentThrottle = 0.0f;
    currentGimbal   = 0.0f;
}