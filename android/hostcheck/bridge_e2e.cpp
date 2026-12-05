// Drives Mobile::Recognizer / WordsModel / FunctionsSession — the very code the
// JNI bridge calls — against real models built with the core's own writers. This
// is what makes the native half verifiable without an Android SDK: only the JNI
// marshalling and the Compose UI are left untested.

#include "mobile_core.h"
#include "digit_preprocess.h"

#include "core/lib/file_stream.h"
#include "core/lib/random.h"
#include "core/nn/neural_network_loader.h"
#include "core/words/data/embeddings.h"
#include "core/words/data/vocabulary.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>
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

template <typename Fn>
void CheckThrows(Fn&& body, const std::string& what) {
    bool threw = false;
    std::string message;
    try {
        body();
    } catch (const std::exception& error) {
        threw = true;
        message = error.what();
    }
    Check(threw, what + (threw ? " (" + message.substr(0, 60) + ")" : ""));
}

std::filesystem::path Temp(const std::string& name) {
    static const std::filesystem::path root = [] {
        auto path = std::filesystem::temp_directory_path() / "matrixgui-e2e";
        std::filesystem::create_directories(path);
        return path;
    }();
    return root / name;
}

/** A canvas with a drawn "7", the same way the test for the preprocessor draws. */
std::vector<float> DrawSeven(const int side) {
    std::vector<float> ink(static_cast<std::size_t>(side) * side, 0.f);
    const double brush = side * 0.10;
    const auto dot = [&](const double cx, const double cy) {
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const double dx = x + 0.5 - cx;
                const double dy = y + 0.5 - cy;
                if (dx * dx + dy * dy <= (brush / 2) * (brush / 2)) {
                    ink[y * side + x] = 1.f;
                }
            }
        }
    };
    const auto line = [&](double x0, double y0, double x1, double y1) {
        for (int i = 0; i <= 300; ++i) {
            const double t = i / 300.;
            dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        }
    };
    line(side * 0.30, side * 0.32, side * 0.68, side * 0.32);
    line(side * 0.68, side * 0.32, side * 0.44, side * 0.74);
    return ink;
}

std::string MakeNetwork(const std::vector<std::size_t>& layers, const std::string& name) {
    Neural::NeuralNetworkConfiguration config;
    config.hiddenActivation = Neural::ActivationType::ReLU;
    config.outputActivation = Neural::ActivationType::Softmax;
    config.layersSizes = layers;
    const auto network = Neural::CreateNetwork(config);
    const auto path = Temp(name);
    Io::WriteFile(path, [&](std::ostream& out) { Neural::SaveNetwork(out, network); }, std::ios::binary);
    return path.string();
}

struct WordsFiles {
    std::string vocabulary;
    std::string embeddings;
    std::size_t words{0};
};

WordsFiles MakeWordsModel(const std::size_t dim, const std::string& suffix) {
    // Vocabulary::Build counts whitespace-separated tokens; every word here
    // appears often enough to survive the default minCount of 5.
    static const std::vector<std::string> lexicon = {
        "karol", "karaleva", "prynceca", "manarch", "prastoł",
        "kot", "pies", "vołk", "stoł", "dobry", "drenny", "mužčyna", "žančyna",
    };
    std::ostringstream dump;
    for (int repeat = 0; repeat < 8; ++repeat) {
        for (const auto& word : lexicon) {
            dump << word << ' ';
        }
    }
    std::istringstream stream(dump.str());
    const auto vocabulary = Words::Vocabulary::Build(stream);

    WordsFiles files;
    files.words = static_cast<std::size_t>(vocabulary.getSize());
    files.vocabulary = Temp("vocabulary-" + suffix + ".bin").string();
    files.embeddings = Temp("embeddings-" + suffix + ".bin").string();

    Io::WriteFile(
        files.vocabulary,
        [&](std::ostream& out) { Words::Vocabulary::Save(out, vocabulary); },
        std::ios::binary);

    Words::Embeddings embeddings(files.words, dim);
    XorShift rng(20260919);
    embeddings.initializeUniform(rng);
    Io::WriteFile(
        files.embeddings,
        [&](std::ostream& out) { Words::Embeddings::Save(out, embeddings); },
        std::ios::binary);

    return files;
}

void TestRecognizer() {
    std::printf("\n-- Ličby --\n");

    const auto path = MakeNetwork({784, 64, 10}, "digits.wgt");
    const auto recognizer = Mobile::Recognizer::Open(path);
    Check(recognizer->layers() == "784-64-10", "layers read back as 784-64-10");
    Check(recognizer->classes() == 10, "ten output classes");

    const int side = 240;
    const auto ink = DrawSeven(side);
    std::vector<float> frame;
    const auto probabilities = recognizer->predict(ink.data(), side, frame);

    Check(probabilities.size() == 10, "one probability per class");
    Check(frame.size() == static_cast<std::size_t>(Digits::kMnistPixels), "preview frame is 28x28");

    double sum = 0.;
    bool finite = true;
    for (const float value : probabilities) {
        sum += value;
        finite = finite && std::isfinite(value) && value >= 0.f && value <= 1.f;
    }
    Check(finite, "probabilities are finite and within [0,1]");
    Check(std::abs(sum - 1.) < 1e-5, "softmax sums to 1 (got " + std::to_string(sum) + ")");

    double frameMass = 0.;
    for (const float value : frame) {
        frameMass += value;
    }
    Check(frameMass > 10., "the drawn stroke reached the network (ink " + std::to_string(frameMass) + ")");

    // An empty canvas is not an error on the desktop either, just an empty frame.
    std::vector<float> blank(static_cast<std::size_t>(side) * side, 0.f);
    std::vector<float> blankFrame;
    const auto blankProbabilities = recognizer->predict(blank.data(), side, blankFrame);
    Check(blankProbabilities.size() == 10, "an empty canvas still predicts without throwing");

    CheckThrows(
        [] { Mobile::Recognizer::Open(Temp("does-not-exist.wgt").string()); },
        "a missing network file throws");
    CheckThrows(
        [] { Mobile::Recognizer::Open(MakeNetwork({100, 10}, "wrong-input.wgt")); },
        "a network with the wrong input size is refused");
}

void TestWords() {
    std::printf("\n-- Słovy --\n");

    const auto files = MakeWordsModel(16, "ok");
    const auto model = Mobile::WordsModel::Open(files.vocabulary, files.embeddings);
    Check(model->words() == files.words, "vocabulary size survives the round trip");
    Check(model->info().find("dim 16") != std::string::npos, "info reports the dimension");

    using Mode = Mobile::WordsModel::Mode;

    const auto neighbours = nlohmann::json::parse(model->query(Mode::Neighbours, "karaleva", 5, 0));
    Check(neighbours["ok"].get<bool>(), "neighbours query succeeds");
    Check(neighbours["rows"].size() == 5, "neighbours returns the requested row count");
    Check(!neighbours["log"].get<std::string>().empty(), "the CLI report text comes back for the Žurnał");
    bool scored = true;
    for (const auto& row = neighbours["rows"]; const auto& entry : row) {
        scored = scored && entry.contains("word") && entry.contains("score")
            && !entry["word"].get<std::string>().empty();
    }
    Check(scored, "every neighbour row carries a word and a score");

    const auto missing = nlohmann::json::parse(model->query(Mode::Neighbours, "niamanaslova", 5, 0));
    Check(!missing["ok"].get<bool>(), "an unknown word reports not-ok instead of throwing");
    Check(!missing["message"].get<std::string>().empty(), "and carries the core's message");

    const auto expression =
        nlohmann::json::parse(model->query(Mode::Expression, "karol - mužčyna + žančyna", 5, 0));
    Check(expression["ok"].get<bool>(), "expression query succeeds");
    Check(!expression["rows"].empty(), "expression query returns rows");

    const auto axis = nlohmann::json::parse(model->query(Mode::Axis, "dobry - drenny", 5, 100));
    Check(axis["ok"].get<bool>(), "axis query succeeds");
    Check(!axis["rows"].empty(), "axis query returns rows");

    const auto odd = nlohmann::json::parse(model->query(Mode::OddOneOut, "kot pies vołk stoł", 0, 0));
    Check(odd["ok"].get<bool>(), "odd-one-out query succeeds");
    Check(odd["caption"].get<std::string>().rfind("lišni:", 0) == 0, "odd-one-out names the outlier");

    // The battery asks for words this toy vocabulary does not have; it must
    // degrade rather than fail.
    const auto battery = nlohmann::json::parse(model->query(Mode::Battery, "", 0, 0));
    Check(battery["ok"].get<bool>(), "the standard battery runs on an unrelated vocabulary");

    const auto mismatched = MakeWordsModel(8, "mismatch");
    CheckThrows(
        [&] {
            // Same vocabulary, embeddings with a different row count.
            Words::Embeddings small(3, 8);
            XorShift rng(7);
            small.initializeUniform(rng);
            const auto path = Temp("embeddings-short.bin").string();
            Io::WriteFile(
                path,
                [&](std::ostream& out) { Words::Embeddings::Save(out, small); },
                std::ios::binary);
            Mobile::WordsModel::Open(mismatched.vocabulary, path);
        },
        "a vocabulary and embeddings from different runs are refused");

    CheckThrows(
        [&] { Mobile::WordsModel::Open(Temp("nope.bin").string(), files.embeddings); },
        "a missing vocabulary file throws");
}

void TestFunctions() {
    std::printf("\n-- Funkcyi --\n");

    std::vector<double> xs;
    std::vector<double> ys;
    for (const double x : {-7.5, -5.0, -2.5, 0.8, 3.2, 5.8, 8.0}) {
        xs.push_back(x);
        ys.push_back(x * std::sin(x));
    }

    Mobile::FunctionsSession::Options options;
    options.population = 400;
    options.tournament = 5;
    options.depth = 4;
    options.randomCount = 200;
    options.seed = 20260919;

    const auto session = Mobile::FunctionsSession::Create(xs, ys, options);

    const auto first = nlohmann::json::parse(session->runEpochs(1, 10, true));
    Check(first["epoch"].get<int>() == 1, "one epoch ran");
    Check(!first["top"].empty(), "the population reports its best expressions");
    Check(first["curve"].size() == 96, "the plot curve is sampled 96 times");
    Check(first["unique"].get<int>() > 0, "distinct expressions are counted");
    Check(!first["log"].get<std::string>().empty(), "PrintWorld text comes back for the Žurnał");
    Check(
        first["x0"].get<double>() < xs.front() && first["x1"].get<double>() > xs.back(),
        "the curve spans slightly past the points");

    const double firstError = first["top"][0]["err"].get<double>();
    Check(std::isfinite(firstError), "the best expression has a finite error");

    const auto later = nlohmann::json::parse(session->runEpochs(200, 10, false));
    Check(later["epoch"].get<int>() == 201, "epochs accumulate across batches");
    Check(later["log"].get<std::string>().empty(), "the log is omitted when not asked for");

    const double laterError = later["top"][0]["err"].get<double>();
    Check(std::isfinite(laterError) && laterError >= 0., "the error stays finite as it searches");
    // Evolution is stochastic, so this is the honest claim: 200 generations must
    // not have made the fit worse.
    Check(
        laterError <= firstError + 1e-9,
        "200 generations did not make the fit worse (" + std::to_string(firstError) + " -> "
            + std::to_string(laterError) + ")");

    bool expressionsParse = true;
    for (const auto& row : later["top"]) {
        expressionsParse = expressionsParse && !row["expr"].get<std::string>().empty();
    }
    Check(expressionsParse, "every reported expression has a printable form");

    CheckThrows(
        [&] {
            Mobile::FunctionsSession::Create({1.0}, {1.0}, options);
        },
        "a single point is refused");
    CheckThrows(
        [&] {
            auto broken = options;
            broken.operators.clear();
            Mobile::FunctionsSession::Create(xs, ys, broken);
        },
        "an empty operator set is refused");
}

}  // namespace

int main() {
    try {
        TestRecognizer();
        TestWords();
        TestFunctions();
    } catch (const std::exception& error) {
        std::printf("FAIL  unexpected exception: %s\n", error.what());
        ++failures;
    }

    std::printf("\n%s\n", failures == 0 ? "all end-to-end checks passed" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
