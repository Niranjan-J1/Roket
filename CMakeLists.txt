cmake_minimum_required(VERSION 3.20)
project(RocketLander CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

file(GLOB_RECURSE SOURCES "src/*.cpp")

add_executable(RocketLander ${SOURCES})

target_include_directories(RocketLander PRIVATE include)

target_link_libraries(RocketLander PRIVATE
    imgui::imgui
    implot::implot
    glfw
    OpenGL::GL
)