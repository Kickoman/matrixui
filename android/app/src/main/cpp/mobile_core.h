#pragma once

// The app's logic over the MatrixGui core, with no JNI in sight. The *_bridge.cpp
// files are thin marshalling wrappers around this, which is what lets
// hostcheck/bridge_e2e.cpp drive the real code paths against real models without
// an Android SDK.

#include "core/nn/neural_network_applier.h"
#include "core/functions/applier.h"
#include "core/words/data/vocabulary.h"
#include "core/words/query/similarity.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Mobile {

/** Ličby. Throws Io::Error when the file is missing or is not a 784-input net. */
class Recognizer {
public:
    static std::unique_ptr<Recognizer> Open(const std::string& path);

    const std::string& layers() const { return layerText; }
    std::size_t classes() const { return outputSize; }

    /**
     * @param ink the rasterised canvas, side*side, row-major, 0 = paper.
     * @param frame28 receives the 28x28 frame the network was handed.
     * @return one probability per class.
     */
    std::vector<float> predict(const float* ink, int side, std::vector<float>& frame28) const;

private:
    Neural::NeuralNetworkApplier applier;
    std::string layerText;
    std::size_t inputSize{0};
    std::size_t outputSize{0};
};

/** Słovy. Both files have to come from the same training run. */
class WordsModel {
public:
    enum class Mode : int {
        Neighbours = 0,
        Expression = 1,
        Axis = 2,
        OddOneOut = 3,
        Battery = 4,
    };

    static std::unique_ptr<WordsModel> Open(
        const std::string& vocabularyPath,
        const std::string& embeddingsPath
    );

    std::string info() const;

    /** A JSON envelope: { ok, message, caption, scale, rows[{word,score}], log }. */
    std::string query(Mode mode, const std::string& text, std::size_t count, std::size_t restrictTo) const;

    std::size_t words() const { return static_cast<std::size_t>(vocabulary.getSize()); }

private:
    Words::Vocabulary vocabulary;
    std::optional<Words::EmbeddingIndex> index;
};

/** Funkcyi. One session per set of points: the rank cache is keyed on them. */
class FunctionsSession {
public:
    struct Options {
        std::size_t population{2000};
        std::size_t tournament{5};
        std::string operators{"+-*/^"};
        std::size_t depth{4};
        std::size_t randomCount{200};
        std::uint64_t seed{0};
    };

    static std::unique_ptr<FunctionsSession> Create(
        const std::vector<double>& xs,
        const std::vector<double>& ys,
        const Options& options
    );

    /** Advances the search and reports the state as JSON. */
    std::string runEpochs(int epochs, std::size_t top, bool withLog);

    std::size_t epoch() const { return epochsRun; }

private:
    Genetizer::FunctionGenetizerApplier applier;
    std::unique_ptr<Genetizer::FunctionGenetizer> genetizer;
    std::vector<double> xs;
    std::vector<double> ys;
    std::size_t epochsRun{0};
};

}  // namespace Mobile
