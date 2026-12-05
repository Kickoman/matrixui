#pragma once

#include <cstddef>
#include <vector>

// Qt-free port of the desktop digit input pipeline. The original lives in
// gui/recognizer/digit_input_preprocess.{h,cpp} (QImage-based) plus the crop
// stage in gui/recognizer/digits_recognizer_mode_widget.cpp::handleUpdateTimer.
//
// Everything here works in "ink space": 0 = paper, 1 = full stroke. That is the
// desktop pipeline's post-invert space, which is what centerOfMassAlign() weighs
// by and what the letterbox padding (white paper before the invert) fills with.
namespace Digits {

inline constexpr int kMnistSide = 28;
inline constexpr int kMnistPixels = kMnistSide * kMnistSide;

// Per-side padding added around the tight ink bounding box before squaring,
// as a fraction of the box's longer side. reader::kCropMarginFractionOfMaxSide.
inline constexpr double kCropMarginFractionOfMaxSide = 4.0 / 20.0;

// Rasterised canvas -> 28x28 ink, cropped, squared, scaled and centre-of-mass
// aligned. `ink` is side*side floats, row-major. Returns an all-zero frame when
// the canvas carries no ink (the desktop bails out on an empty bounding rect).
std::vector<float> ToMnistInk(const float* ink, int side);

// 28x28 ink -> the 784 values the network is trained on: paper 1.0, stroke 0.0.
// The desktop reaches the same values by inverting the rendered canvas and then
// computing (255 - gray) / 255 in DigitsRecognizerModeController::processUpdates,
// which matches PngUtils::fromImage over a white-on-black MNIST frame.
std::vector<double> InkToNetworkInput(const std::vector<float>& ink28);

}  // namespace Digits
