#include "digit_preprocess.h"

#include <algorithm>
#include <cmath>

namespace Digits {
namespace {

struct Box {
    double left{0.};
    double top{0.};
    double side{0.};
};

// Tight bounding box of the ink, then the desktop's margin/square/centre steps.
bool InkBox(const float* ink, const int side, Box& box) {
    int minX = side;
    int minY = side;
    int maxX = -1;
    int maxY = -1;

    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            if (ink[y * side + x] > 0.f) {
                minX = std::min(minX, x);
                maxX = std::max(maxX, x);
                minY = std::min(minY, y);
                maxY = std::max(maxY, y);
            }
        }
    }

    if (maxX < 0) {
        return false;
    }

    // Qt rects are half-open in the same sense: width = max - min + 1 pixel.
    double left = minX;
    double top = minY;
    double width = maxX - minX + 1;
    double height = maxY - minY + 1;

    const double tightSpan = std::max(width, height);
    const double margin = tightSpan * kCropMarginFractionOfMaxSide;
    left -= margin;
    top -= margin;
    width += 2 * margin;
    height += 2 * margin;

    const double maxSide = std::max(width, height);
    const double centerX = left + width / 2.;
    const double centerY = top + height / 2.;

    box.side = maxSide;
    box.left = centerX - maxSide / 2.;
    box.top = centerY - maxSide / 2.;
    return true;
}

// Box filter from the crop square down to 28x28. Source samples outside the
// canvas read as paper, which is what rendering a scene rect wider than the
// scene does on the desktop (the QImage is filled white first).
float SampleCell(
    const float* ink,
    const int side,
    const double x0,
    const double y0,
    const double x1,
    const double y1
) {
    const int firstX = static_cast<int>(std::floor(x0));
    const int lastX = static_cast<int>(std::ceil(x1));
    const int firstY = static_cast<int>(std::floor(y0));
    const int lastY = static_cast<int>(std::ceil(y1));

    double sum = 0.;
    double weight = 0.;
    for (int y = firstY; y < lastY; ++y) {
        const double overlapY = std::min<double>(y + 1, y1) - std::max<double>(y, y0);
        if (overlapY <= 0.) {
            continue;
        }
        for (int x = firstX; x < lastX; ++x) {
            const double overlapX = std::min<double>(x + 1, x1) - std::max<double>(x, x0);
            if (overlapX <= 0.) {
                continue;
            }
            const double area = overlapX * overlapY;
            weight += area;
            const bool inside = x >= 0 && x < side && y >= 0 && y < side;
            if (inside) {
                sum += area * ink[y * side + x];
            }
        }
    }

    if (weight <= 0.) {
        return 0.f;
    }
    return static_cast<float>(std::clamp(sum / weight, 0., 1.));
}

// reader::centerOfMassAlign — shift the frame so the ink's centre of mass lands
// in the middle. Qt translates with smoothing off, so a whole-pixel shift is the
// faithful equivalent; vacated rows and columns become paper.
void CenterOfMassAlign(std::vector<float>& frame) {
    double mass = 0.;
    double cx = 0.;
    double cy = 0.;
    for (int y = 0; y < kMnistSide; ++y) {
        for (int x = 0; x < kMnistSide; ++x) {
            const double value = frame[y * kMnistSide + x];
            mass += value;
            cx += x * value;
            cy += y * value;
        }
    }

    if (mass < 1e-6) {
        return;
    }

    cx /= mass;
    cy /= mass;

    const double target = (kMnistSide - 1) / 2.;
    const int dx = static_cast<int>(std::lround(target - cx));
    const int dy = static_cast<int>(std::lround(target - cy));
    if (dx == 0 && dy == 0) {
        return;
    }

    std::vector<float> shifted(kMnistPixels, 0.f);
    for (int y = 0; y < kMnistSide; ++y) {
        const int sourceY = y - dy;
        if (sourceY < 0 || sourceY >= kMnistSide) {
            continue;
        }
        for (int x = 0; x < kMnistSide; ++x) {
            const int sourceX = x - dx;
            if (sourceX < 0 || sourceX >= kMnistSide) {
                continue;
            }
            shifted[y * kMnistSide + x] = frame[sourceY * kMnistSide + sourceX];
        }
    }
    frame.swap(shifted);
}

}  // namespace

std::vector<float> ToMnistInk(const float* ink, const int side) {
    std::vector<float> frame(kMnistPixels, 0.f);
    if (ink == nullptr || side <= 0) {
        return frame;
    }

    Box box;
    if (!InkBox(ink, side, box) || box.side <= 0.) {
        return frame;
    }

    const double cell = box.side / kMnistSide;
    for (int y = 0; y < kMnistSide; ++y) {
        const double y0 = box.top + y * cell;
        for (int x = 0; x < kMnistSide; ++x) {
            const double x0 = box.left + x * cell;
            frame[y * kMnistSide + x] = SampleCell(ink, side, x0, y0, x0 + cell, y0 + cell);
        }
    }

    CenterOfMassAlign(frame);
    return frame;
}

std::vector<double> InkToNetworkInput(const std::vector<float>& ink28) {
    std::vector<double> input(kMnistPixels, 1.);
    const std::size_t count = std::min<std::size_t>(ink28.size(), kMnistPixels);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = 1. - static_cast<double>(ink28[i]);
    }
    return input;
}

}  // namespace Digits
