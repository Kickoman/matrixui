#include "core/generator/trainer.h"
#include "core/lib/file_stream.h"
#include "core/nn/neural_network_applier.h"
#include "core/nn/neural_network_loader.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace MatrixGuiPython {
namespace {

Neural::NeuralNetwork LoadNetwork(const std::filesystem::path& path) {
    return Io::ReadFile(path, Neural::LoadNetwork, std::ios::binary);
}

class Classifier {
public:
    static Classifier Load(const std::filesystem::path& path) {
        return Classifier(LoadNetwork(path));
    }

    std::size_t inputSize() const { return network.getNeuralNetworkConfig().inputSize(); }
    std::size_t numClasses() const { return network.getNeuralNetworkConfig().outputSize(); }

    py::array_t<double> predict(const py::array_t<double, py::array::c_style | py::array::forcecast>& features) const {
        if (features.ndim() != 1 || static_cast<std::size_t>(features.size()) != inputSize()) {
            throw std::invalid_argument("Expected a one-dimensional array with "
                                        + std::to_string(inputSize()) + " features");
        }

        const auto* values = features.data();
        const Matrix input(1, inputSize(), [values](std::size_t, std::size_t i) { return values[i]; });
        Matrix scores;
        {
            py::gil_scoped_release release;
            scores = network.predict(input);
        }

        py::array_t<double> result(numClasses());
        auto* output = result.mutable_data();
        for (std::size_t i = 0; i < numClasses(); ++i) {
            output[i] = scores(0, i);
        }
        return result;
    }

private:
    explicit Classifier(Neural::NeuralNetwork network) : network(std::move(network)) {}

    Neural::NeuralNetworkApplier network;
};

class GanGenerator {
public:
    using ImageShape = std::pair<std::size_t, std::size_t>;

    GanGenerator(Neural::NeuralNetwork network, std::size_t numClasses, ImageShape imageShape)
        : network(std::move(network)), classes(numClasses), shape(imageShape) {
        const auto& config = this->network.getNeuralNetworkConfig();
        if (classes == 0 || classes >= config.inputSize()) {
            throw std::invalid_argument("num_classes must be positive and smaller than the generator input size");
        }
        const auto [height, width] = shape;
        if (height == 0 || width == 0 || config.outputSize() % height != 0 || config.outputSize() / height != width) {
            throw std::invalid_argument("image_shape must match the generator output size");
        }
    }

    std::size_t numClasses() const { return classes; }
    ImageShape imageShape() const { return shape; }

    py::array_t<double> generate(const std::size_t label, const std::optional<std::uint32_t> seed) {
        if (label >= classes) {
            throw std::invalid_argument("label must be smaller than num_classes");
        }

        Matrix flat;
        {
            py::gil_scoped_release release;
            std::mt19937 rng(seed ? *seed : std::random_device{}());
            const auto latentDim = network.getNeuralNetworkConfig().inputSize() - classes;
            // The Core generator stores the activations of each forward pass.
            const std::lock_guard lock(mutex);
            flat = Neural::GAN::Generate(network, classes, label, latentDim, rng);
        }

        const auto [height, width] = shape;
        py::array_t<double> result({static_cast<py::ssize_t>(height), static_cast<py::ssize_t>(width)});
        auto* pixels = result.mutable_data();
        for (std::size_t i = 0; i < flat.getCols(); ++i) {
            pixels[i] = flat(0, i);
        }
        return result;
    }

private:
    Neural::NeuralNetworkApplier network;
    std::size_t classes;
    ImageShape shape;
    std::mutex mutex;
};

}  // namespace

void BindNeural(py::module_& module) {
    using ReleaseGil = py::call_guard<py::gil_scoped_release>;

    py::class_<Classifier>(module, "Classifier")
        .def_static("load", &Classifier::Load, py::arg("path"), ReleaseGil())
        .def_property_readonly("input_size", &Classifier::inputSize)
        .def_property_readonly("num_classes", &Classifier::numClasses)
        .def("predict", &Classifier::predict, py::arg("features"));

    py::class_<GanGenerator>(module, "GanGenerator")
        .def_static("load", [](const std::filesystem::path& path, std::size_t numClasses,
                              GanGenerator::ImageShape shape) {
            return std::make_unique<GanGenerator>(LoadNetwork(path), numClasses, shape);
        }, py::arg("path"), py::kw_only(), py::arg("num_classes"), py::arg("image_shape"), ReleaseGil())
        .def_property_readonly("num_classes", &GanGenerator::numClasses)
        .def_property_readonly("image_shape", &GanGenerator::imageShape)
        .def("generate", &GanGenerator::generate, py::arg("label"), py::kw_only(), py::arg("seed") = py::none());
}

}  // namespace MatrixGuiPython
