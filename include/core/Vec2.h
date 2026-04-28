#pragma once
#include <cmath>

struct Vec2
{
    float x;
    float y;

    Vec2() : x(0.0f), y(0.0f) {}
    Vec2(float x, float y) : x(x), y(y) {}

    Vec2 operator+(const Vec2& v) const { return { x + v.x, y + v.y }; }
    Vec2 operator-(const Vec2& v) const { return { x - v.x, y - v.y }; }
    Vec2 operator*(float scalar)  const { return { x * scalar, y * scalar }; }

    Vec2& operator+=(const Vec2& v) { x += v.x; y += v.y; return *this; }
    Vec2& operator-=(const Vec2& v) { x -= v.x; y -= v.y; return *this; }
    Vec2& operator*=(float scalar)  { x *= scalar; y *= scalar; return *this; }

    float magnitude()    const { return std::sqrt(x * x + y * y); }
    float magnitudeSq()  const { return x * x + y * y; }

    Vec2 normalize() const
    {
        float mag = magnitude();
        if (mag > 1e-8f)
            return { x / mag, y / mag };
        return { 0.0f, 0.0f };
    }

    float dot(const Vec2& v) const { return x * v.x + y * v.y; }

    Vec2 rotate(float angle) const
    {
        float c = std::cos(angle);
        float s = std::sin(angle);
        return { x * c - y * s, x * s + y * c };
    }

    float cross(const Vec2& v) const { return x * v.y - y * v.x; }

    Vec2 perpendicular() const { return { -y, x }; }
};