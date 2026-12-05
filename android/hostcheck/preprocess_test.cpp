// Checks on the Qt-free digit pipeline: the properties the desktop pipeline has
// (MNIST-style margin, centre-of-mass centring, scale invariance) have to survive
// the port, otherwise the same .wgt gives different answers on the phone.

#include "digit_preprocess.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(const bool condition, const std::string& what) {
    std::printf("%s  %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) {
        ++failures;
    }
}

struct Canvas {
    int side;
    std::vector<float> ink;

    explicit Canvas(const int side) : side(side), ink(static_cast<std::size_t>(side) * side, 0.f) {}

    void disc(const double cx, const double cy, const double radius) {
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const double dx = x + 0.5 - cx;
                const double dy = y + 0.5 - cy;
                if (dx * dx + dy * dy <= radius * radius) {
                    ink[y * side + x] = 1.f;
                }
            }
        }
    }

    void stroke(double x0, double y0, double x1, double y1, const double width) {
        const int steps = 400;
        for (int i = 0; i <= steps; ++i) {
            const double t = static_cast<double>(i) / steps;
            disc(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, width / 2.);
        }
    }
};

struct Stats {
    double mass{0.};
    double cx{0.};
    double cy{0.};
    int minX{Digits::kMnistSide};
    int maxX{-1};
    int minY{Digits::kMnistSide};
    int maxY{-1};
};

Stats Measure(const std::vector<float>& frame) {
    Stats stats;
    for (int y = 0; y < Digits::kMnistSide; ++y) {
        for (int x = 0; x < Digits::kMnistSide; ++x) {
            const double value = frame[y * Digits::kMnistSide + x];
            stats.mass += value;
            stats.cx += x * value;
            stats.cy += y * value;
            if (value > 0.f) {
                stats.minX = std::min(stats.minX, x);
                stats.maxX = std::max(stats.maxX, x);
                stats.minY = std::min(stats.minY, y);
                stats.maxY = std::max(stats.maxY, y);
            }
        }
    }
    if (stats.mass > 0.) {
        stats.cx /= stats.mass;
        stats.cy /= stats.mass;
    }
    return stats;
}

}  // namespace

int main() {
    {
        Canvas canvas(300);
        const auto frame = Digits::ToMnistInk(canvas.ink.data(), canvas.side);
        Check(frame.size() == static_cast<std::size_t>(Digits::kMnistPixels), "empty canvas returns a 28x28 frame");
        Check(Measure(frame).mass == 0., "empty canvas carries no ink");
    }

    {
        // A blob in the top-left corner still comes out centred.
        Canvas canvas(300);
        canvas.disc(60, 50, 28);
        const auto frame = Digits::ToMnistInk(canvas.ink.data(), canvas.side);
        const Stats stats = Measure(frame);
        const double center = (Digits::kMnistSide - 1) / 2.;
        Check(stats.mass > 0., "off-centre blob produces ink");
        Check(std::abs(stats.cx - center) < 0.75, "centre of mass lands on the x centre");
        Check(std::abs(stats.cy - center) < 0.75, "centre of mass lands on the y centre");
    }

    {
        // reader::kCropMarginFractionOfMaxSide is 4/20, so a tight square of ink
        // should end up spanning roughly 20 of the 28 rows, as MNIST does.
        Canvas canvas(400);
        canvas.disc(200, 200, 70);
        const auto frame = Digits::ToMnistInk(canvas.ink.data(), canvas.side);
        const Stats stats = Measure(frame);
        const int span = std::max(stats.maxX - stats.minX + 1, stats.maxY - stats.minY + 1);
        Check(span >= 18 && span <= 22, "ink spans ~20 of 28 rows (got " + std::to_string(span) + ")");
    }

    {
        // Same shape, two sizes and two positions: the frames must agree, since
        // the crop is what normalises scale before the network sees anything.
        Canvas small(400);
        small.stroke(120, 120, 180, 240, 18);
        small.stroke(180, 240, 240, 120, 18);

        Canvas large(400);
        large.stroke(60, 40, 180, 280, 36);
        large.stroke(180, 280, 300, 40, 36);

        const auto a = Digits::ToMnistInk(small.ink.data(), small.side);
        const auto b = Digits::ToMnistInk(large.ink.data(), large.side);

        double worst = 0.;
        double total = 0.;
        for (int i = 0; i < Digits::kMnistPixels; ++i) {
            const double diff = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            worst = std::max(worst, diff);
            total += diff;
        }
        const double mean = total / Digits::kMnistPixels;
        Check(mean < 0.05, "scaled copies of one shape agree on average (mean diff " + std::to_string(mean) + ")");
        Check(worst < 0.6, "no pixel disagrees wildly (worst " + std::to_string(worst) + ")");
    }

    {
        // Paper is 1.0 and full stroke is 0.0 in the network's input space.
        std::vector<float> frame(Digits::kMnistPixels, 0.f);
        frame[0] = 1.f;
        frame[1] = 0.5f;
        const auto input = Digits::InkToNetworkInput(frame);
        Check(input.size() == static_cast<std::size_t>(Digits::kMnistPixels), "input is 784 values");
        Check(std::abs(input[0] - 0.0) < 1e-9, "full stroke maps to 0.0");
        Check(std::abs(input[1] - 0.5) < 1e-9, "half stroke maps to 0.5");
        Check(std::abs(input[2] - 1.0) < 1e-9, "paper maps to 1.0");
    }

    std::printf("\n%s\n", failures == 0 ? "all checks passed" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
