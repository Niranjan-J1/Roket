#pragma once
#include "controllers/IController.h"
#include <GLFW/glfw3.h>

class ManualController : public IController
{
public:
    explicit ManualController(GLFWwindow* window);

    ControlCommand update(const RocketState& state, float dt) override;
    void           reset() override;
    const char*    getName() const override { return "Manual"; }

    // Tunable feel parameters — exposed to UI
    float throttleStep;    // how fast throttle changes per second
    float gimbalStep;      // how fast gimbal moves per second

private:
    GLFWwindow* window;
    float       currentThrottle;
    float       currentGimbal;
};