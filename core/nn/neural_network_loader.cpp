#include "core/nn/neural_network_loader.h"
#include "core/nn/neural_network.h"
#include "core/nn/layers.h"
#include "core/lib/write.h"

#include <istream>
#include <limits>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <random>
#include <cmath>

namespace Neural {

namespace {


double StdDevByActivation(const ActivationType activation, const std::size_t inputSize) {
    switch (activation) {
        case ActivationType::ReLU:
        case ActivationType::LeakyReLU: return std::sqrt(2. / inputSize);  // He initialization
        case ActivationType::Sigmoid:   return std::sqrt(1. / inputSize);
        default:                        return std::sqrt(1. / inputSize);
    }
}

void PushActivationLayers(
    std::vector<LayerData>& stack,
    const NeuralNetworkConfiguration& config,
    const bool isLastLayer
) {
    if (!isLastLayer) {
        stack.push_back(ActivationLayer{config.hiddenActivation});
        stack.push_back(DropoutLayer{});
    } else if (config.outputActivation == ActivationType::Softmax) {
        stack.push_back(SoftmaxLayer{});
    } else {
        stack.push_back(ActivationLayer{config.outputActivation});
    }
}

}  // namespace


void SaveNetwork(std::ostream& out, const NeuralNetwork& network) {
    constexpr std::uint32_t version = 1;
    WriteBinaryLE(out, version);
    WriteBinaryLE(out, static_cast<std::uint8_t>(network.config.hiddenActivation));
    WriteBinaryLE(out, static_cast<std::uint8_t>(network.config.outputActivation));

    const auto numLayers = static_cast<std::uint32_t>(network.config.layersSizes.size());
    WriteBinaryLE(out, numLayers);
    for (auto size : network.config.layersSizes) {
        WriteBinaryLE(out, static_cast<std::uint64_t>(size));
    }

    for (const auto& layerData : network.layerStack) {
        if (const auto* dense = std::get_if<DenseLayer>(&layerData)) {
            const std::size_t rows = dense->weights.getRows();
            const std::size_t cols = dense->weights.getCols();

            std::vector<double> weightBuf(rows * cols);
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t col = 0; col < cols; ++col) {
                    weightBuf[row * cols + col] = dense->weights(row, col);
                }
            }
            WriteBulkLE(out, weightBuf);

            std::vector<double> biasBuf(cols);
            for (std::size_t col = 0; col < cols; ++col) {
                biasBuf[col] = dense->biases(0, col);
            }
            WriteBulkLE(out, biasBuf);
        }
    }
}

std::optional<NeuralNetworkConfiguration> LoadConfig(std::istream& in) {
    in.seekg(sizeof(std::uint32_t), std::ios::cur); // skip version

    NeuralNetworkConfiguration config;
    std::uint8_t hiddenActivation, outputActivation;
    ReadBinaryLE(in, hiddenActivation);
    ReadBinaryLE(in, outputActivation);
    config.hiddenActivation = static_cast<ActivationType>(hiddenActivation);
    config.outputActivation = static_cast<ActivationType>(outputActivation);

    try {
        std::uint32_t numLayers;
        ReadBinaryLE(in, numLayers);
        config.layersSizes.resize(numLayers);
        for (auto& layer : config.layersSizes) {
            std::uint64_t size;
            ReadBinaryLE(in, size);
            layer = static_cast<std::remove_reference_t<decltype(layer)>>(size);
        }
        return config;
    } catch (...) {
        return std::nullopt;
    }
}

NeuralNetwork LoadNetwork(std::istream& in) {
    std::uint32_t version{};
    ReadBinaryLE(in, version);
    if (!in) {
        throw std::runtime_error("Truncated network header");
    }
    if (version != 1) {
        throw std::runtime_error("Unsupported network version: " + std::to_string(version));
    }

    NeuralNetwork network;
    std::uint8_t hiddenActivation{}, outputActivation{};
    ReadBinaryLE(in, hiddenActivation);
    ReadBinaryLE(in, outputActivation);
    network.config.hiddenActivation = static_cast<ActivationType>(hiddenActivation);
    network.config.outputActivation = static_cast<ActivationType>(outputActivation);

    std::uint32_t numLayers{};
    ReadBinaryLE(in, numLayers);
    if (!in || numLayers < 2) {
        throw std::runtime_error("Missing or invalid network layer count");
    }
    for (std::uint32_t i = 0; i < numLayers; ++i) {
        std::uint64_t size{};
        ReadBinaryLE(in, size);
        if (!in || size == 0 || size > std::numeric_limits<Eigen::Index>::max()) {
            throw std::runtime_error("Missing or invalid network layer size");
        }
        network.config.layersSizes.push_back(static_cast<std::size_t>(size));
    }

    // Check declared sizes against the payload before allocating for a file.
    auto* buffer = in.rdbuf();
    const auto position = buffer->pubseekoff(0, std::ios::cur, std::ios::in);
    std::optional<std::uintmax_t> remainingBytes;
    if (position != std::streampos(-1)) {
        const auto end = buffer->pubseekoff(0, std::ios::end, std::ios::in);
        if (buffer->pubseekpos(position, std::ios::in) == std::streampos(-1)) {
            throw std::runtime_error("Could not read network weights");
        }
        if (end >= position) {
            remainingBytes = static_cast<std::uintmax_t>(end - position);
        }
    }

    const std::size_t numTransitions = numLayers - 1;
    for (std::size_t i = 0; i < numTransitions; ++i) {
        const std::size_t rows = network.config.layersSizes[i];
        const std::size_t cols = network.config.layersSizes[i + 1];
        const bool isLastLayer = (i == numTransitions - 1);
        const auto maxValues = static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())
                             / sizeof(double);
        if (cols > maxValues / (rows + 1)) {
            throw std::runtime_error("Network layer is too large");
        }
        const auto layerBytes = static_cast<std::uintmax_t>(rows + 1) * cols * sizeof(double);
        if (remainingBytes) {
            if (layerBytes > *remainingBytes) {
                throw std::runtime_error("Truncated network weights");
            }
            *remainingBytes -= layerBytes;
        }

        DenseLayer dense;
        dense.weights = Matrix(rows, cols);
        dense.biases = Matrix(1, cols);
        dense.gradientWeights = Matrix::zeros(rows, cols);
        dense.gradientBiases = Matrix::zeros(1, cols);

        std::vector<double> weightBuf(rows * cols);
        ReadBulkLE(in, weightBuf);
        if (!in) {
            throw std::runtime_error("Truncated network weights");
        }
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                dense.weights(row, col) = weightBuf[row * cols + col];
            }
        }

        std::vector<double> biasBuf(cols);
        ReadBulkLE(in, biasBuf);
        if (!in) {
            throw std::runtime_error("Truncated network biases");
        }
        for (std::size_t col = 0; col < cols; ++col) {
            dense.biases(0, col) = biasBuf[col];
        }

        network.layerStack.push_back(std::move(dense));
        PushActivationLayers(network.layerStack, network.config, isLastLayer);
    }

    return network;
}


NeuralNetwork CreateNetwork(const NeuralNetworkConfiguration& config) {
    NeuralNetwork network;
    network.config = config;

    std::mt19937 generator{std::random_device{}()};
    const std::size_t numTransitions = config.layersSizes.size() - 1;

    for (std::size_t i = 0; i < numTransitions; ++i) {
        const bool isLastLayer = (i == numTransitions - 1);
        const std::size_t inputSize = config.layersSizes[i];
        const std::size_t outputSize = config.layersSizes[i + 1];

        const ActivationType activation = isLastLayer ? config.outputActivation : config.hiddenActivation;
        const double stddev = StdDevByActivation(activation, inputSize);
        std::normal_distribution<double> dist(0., stddev);

        DenseLayer dense;
        dense.weights = Matrix(inputSize, outputSize);
        for (std::size_t row = 0; row < inputSize; ++row) {
            for (std::size_t col = 0; col < outputSize; ++col) {
                dense.weights(row, col) = dist(generator);
            }
        }
        dense.biases = Matrix(1, outputSize, 0.01);
        dense.gradientWeights = Matrix::zeros(inputSize, outputSize);
        dense.gradientBiases = Matrix::zeros(1, outputSize);

        network.layerStack.push_back(std::move(dense));
        PushActivationLayers(network.layerStack, config, isLastLayer);
    }

    return network;
}

}
