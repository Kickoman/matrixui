#include "mobile_core.h"

#include "digit_preprocess.h"

#include "core/lib/file_stream.h"
#include "core/matrix/matrix.h"
#include "core/nn/neural_network.h"
#include "core/nn/neural_network_loader.h"
#include "core/words/query/queries.h"
#include "core/words/report/query_report.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <ios>
#include <sstream>

namespace Mobile {
namespace {

constexpr int kCurveSamples = 96;

nlohmann::json RowsFromNeighbours(
    const Words::Vocabulary& vocabulary,
    const std::vector<Words::Neighbour>& neighbours
) {
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& neighbour : neighbours) {
        rows.push_back({{"word", vocabulary.getWord(neighbour.id)}, {"score", neighbour.similarity}});
    }
    return rows;
}

nlohmann::json RowsFromScored(
    const Words::Vocabulary& vocabulary,
    const std::vector<Words::ScoredWord>& scored
) {
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& word : scored) {
        rows.push_back({{"word", vocabulary.getWord(word.id)}, {"score", word.score}});
    }
    return rows;
}

std::string Answer(
    const bool ok,
    const std::string& message,
    const std::string& caption,
    const std::string& scale,
    nlohmann::json rows,
    const std::string& log
) {
    nlohmann::json answer = {
        {"ok", ok},
        {"message", message},
        {"caption", caption},
        {"scale", scale},
        {"rows", std::move(rows)},
        {"log", log},
    };
    return answer.dump();
}

double Evaluate(const Genetizer::Expression& expression, const double x) {
    Genetizer::VariableHolder variables;
    variables.setVariable("x", x);
    try {
        return expression.run(variables);
    } catch (const std::exception&) {
        return std::nan("");
    }
}

// The design shows a plain error next to each expression, not the internal
// fitness, so report the RMSE over the points the user placed.
double RootMeanSquareError(
    const Genetizer::Expression& expression,
    const std::vector<double>& xs,
    const std::vector<double>& ys
) {
    if (xs.empty()) {
        return std::nan("");
    }
    double sum = 0.;
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const double value = Evaluate(expression, xs[i]);
        if (!std::isfinite(value)) {
            return std::nan("");
        }
        const double error = value - ys[i];
        sum += error * error;
    }
    return std::sqrt(sum / xs.size());
}

}  // namespace

// ─────────────────────────────────────────────────────────────── Recognizer ──

std::unique_ptr<Recognizer> Recognizer::Open(const std::string& path) {
    auto loaded = Io::TryReadFile(
        path,
        [](std::istream& in) { return Neural::LoadNetwork(in); },
        std::ios::binary);
    if (!loaded.has_value()) {
        throw Io::Error("can't open the network file: " + path);
    }
    if (loaded->empty()) {
        throw Io::Error("the network file carries no layers: " + path);
    }
    if (loaded->inputSize() != static_cast<std::size_t>(Digits::kMnistPixels)) {
        throw Io::Error(
            "this mode needs a 784-input network, got " + std::to_string(loaded->inputSize()));
    }

    auto recognizer = std::unique_ptr<Recognizer>(new Recognizer());
    // The design's subtitle reads "digits.wgt · 784-128-10"; the core's own
    // LayersToTextRepresentation joins with ", " for its config dialogs, so the
    // dashed form is built here.
    for (const std::size_t layer : loaded->config.layersSizes) {
        if (!recognizer->layerText.empty()) {
            recognizer->layerText += '-';
        }
        recognizer->layerText += std::to_string(layer);
    }
    recognizer->inputSize = loaded->inputSize();
    recognizer->outputSize = loaded->outputSize();
    recognizer->applier.initializeNetwork(std::move(*loaded));
    return recognizer;
}

std::vector<float> Recognizer::predict(
    const float* ink,
    const int side,
    std::vector<float>& frame28
) const {
    if (!applier.isInitialized()) {
        throw Io::Error("no network is loaded");
    }
    if (ink == nullptr || side <= 0) {
        throw Io::Error("the canvas buffer is empty");
    }

    frame28 = Digits::ToMnistInk(ink, side);
    const std::vector<double> values = Digits::InkToNetworkInput(frame28);

    Matrix input(Digits::kMnistSide, Digits::kMnistSide);
    for (int y = 0; y < Digits::kMnistSide; ++y) {
        for (int x = 0; x < Digits::kMnistSide; ++x) {
            input(y, x) = values[y * Digits::kMnistSide + x];
        }
    }
    input = input.transform(1, Digits::kMnistPixels);

    const Matrix output = applier.predict(input);
    std::vector<float> probabilities(output.getCols());
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        probabilities[i] = static_cast<float>(output(0, i));
    }
    return probabilities;
}

// ─────────────────────────────────────────────────────────────── WordsModel ──

std::unique_ptr<WordsModel> WordsModel::Open(
    const std::string& vocabularyPath,
    const std::string& embeddingsPath
) {
    auto model = std::unique_ptr<WordsModel>(new WordsModel());
    model->vocabulary = Io::ReadFile(
        vocabularyPath,
        [](std::istream& in) { return Words::Vocabulary::Load(in); },
        std::ios::binary);
    model->index.emplace(Io::ReadFile(
        embeddingsPath,
        [](std::istream& in) { return Words::EmbeddingIndex::Load(in); },
        std::ios::binary));

    // RequireMatchingVocabulary in cli/words/commands.cpp — a vocabulary and an
    // embedding table from different runs silently produce nonsense.
    if (model->index->getWords() != static_cast<std::size_t>(model->vocabulary.getSize())) {
        throw Io::Error(
            "the vocabulary holds " + std::to_string(model->vocabulary.getSize())
            + " words and the embeddings hold " + std::to_string(model->index->getWords())
            + " — they are not from the same model");
    }
    return model;
}

std::string WordsModel::info() const {
    if (!index.has_value()) {
        return {};
    }
    std::ostringstream text;
    text << vocabulary.getSize() << " słovaŭ · dim " << index->getDim();
    return text.str();
}

std::string WordsModel::query(
    const Mode mode,
    const std::string& text,
    const std::size_t count,
    const std::size_t restrictTo
) const {
    if (!index.has_value()) {
        throw Io::Error("no embeddings are loaded");
    }
    const auto& embeddings = *index;
    const auto wanted = count > 0 ? count : 10;

    std::ostringstream log;
    switch (mode) {
        case Mode::Neighbours: {
            const auto report = Words::QueryNeighbours(vocabulary, embeddings, text, wanted);
            Words::PrintNeighbourReport(log, vocabulary, report);
            return Answer(
                report.status.ok,
                report.status.message,
                std::to_string(report.neighbours.size()) + " najbližejšych",
                "kasinusnaje padabienstva",
                RowsFromNeighbours(vocabulary, report.neighbours),
                log.str());
        }
        case Mode::Expression: {
            const auto report = Words::QueryExpression(vocabulary, embeddings, text, wanted);
            Words::PrintExpressionReport(log, vocabulary, report);
            return Answer(
                report.status.ok,
                report.status.message,
                report.expression,
                "cos-add",
                RowsFromNeighbours(vocabulary, report.cosAdd),
                log.str());
        }
        case Mode::Axis: {
            const auto report = Words::QueryAxis(
                vocabulary,
                embeddings,
                text,
                std::string{},
                restrictTo > 0 ? restrictTo : 20000,
                wanted);
            Words::PrintAxisReport(log, vocabulary, report);
            const auto& rows = !report.ranked.empty() ? report.ranked : report.positive;
            return Answer(
                report.status.ok,
                report.status.message,
                report.axis,
                "prajekcyja na vość",
                RowsFromScored(vocabulary, rows),
                log.str());
        }
        case Mode::OddOneOut: {
            const auto report = Words::QueryOddOneOut(vocabulary, embeddings, text);
            Words::PrintOddOneOutReport(log, vocabulary, report);
            std::string caption = "padabienstva da centra";
            if (report.status.ok && !report.scored.empty()) {
                caption = "lišni: " + vocabulary.getWord(report.oddOne);
            }
            return Answer(
                report.status.ok,
                report.status.message,
                caption,
                "padabienstva da centra",
                RowsFromScored(vocabulary, report.scored),
                log.str());
        }
        case Mode::Battery: {
            const auto report = Words::RunDefaultBattery(vocabulary, embeddings);
            Words::PrintBatteryReport(log, vocabulary, report);
            nlohmann::json rows = nlohmann::json::array();
            for (const auto& neighbours : report.neighbours) {
                if (!neighbours.status.ok || neighbours.neighbours.empty()) {
                    continue;
                }
                rows.push_back({
                    {"word",
                     neighbours.word + " → " + vocabulary.getWord(neighbours.neighbours.front().id)},
                    {"score", neighbours.neighbours.front().similarity},
                });
            }
            return Answer(
                true,
                std::string{},
                "standartnaja batareja",
                "najbližejšy susied",
                std::move(rows),
                log.str());
        }
    }
    throw Io::Error("unknown query mode: " + std::to_string(static_cast<int>(mode)));
}

// ────────────────────────────────────────────────────────── FunctionsSession ──

std::unique_ptr<FunctionsSession> FunctionsSession::Create(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const Options& options
) {
    if (xs.size() != ys.size()) {
        throw Io::Error("the x and y buffers have different lengths");
    }
    if (xs.size() < 2) {
        throw Io::Error("place at least two points first");
    }
    if (options.operators.empty()) {
        throw Io::Error("at least one operator has to stay enabled");
    }

    auto session = std::unique_ptr<FunctionsSession>(new FunctionsSession());
    session->xs = xs;
    session->ys = ys;

    if (options.seed != 0) {
        Genetizer::FunctionGenetizerApplier::SeedThreadRng(options.seed);
    }
    session->applier.setMutationOptions(
        {options.operators.begin(), options.operators.end()},
        Genetizer::AllFunctionNames(),
        5.0);
    session->applier.setFitnessOptions({});
    session->applier.resetExpected();
    for (std::size_t i = 0; i < xs.size(); ++i) {
        std::vector<Genetizer::Variable> variables{{"x", xs[i]}};
        session->applier.addExpected(std::move(variables), ys[i]);
    }

    session->genetizer = std::make_unique<Genetizer::FunctionGenetizer>(
        session->applier.getRankFunction(),
        session->applier.getMutateFunction(),
        session->applier.getCrossoverFunction());

    genetyka::GenetizerConfig config;
    config.maxPopulation = options.population > 0 ? options.population : 2000;
    config.tournamentSize = options.tournament > 0 ? options.tournament : 5;
    session->genetizer->setConfig(config);
    if (options.seed != 0) {
        session->genetizer->setSeed(options.seed + 1);
    }

    session->applier.seedRandom(
        *session->genetizer,
        options.randomCount > 0 ? options.randomCount : 200,
        options.depth > 0 ? options.depth : 4);
    session->genetizer->rankPopulation();

    return session;
}

std::string FunctionsSession::runEpochs(const int epochs, const std::size_t top, const bool withLog) {
    if (genetizer == nullptr) {
        throw Io::Error("no regression session is running");
    }

    for (int i = 0; i < epochs; ++i) {
        genetizer->runEpoch();
        ++epochsRun;
    }

    const auto wanted = top > 0 ? top : 10;
    const auto& world = genetizer->getWorld();
    const auto distinct = Genetizer::FunctionGenetizerApplier::CollectDistinct(world, wanted);

    nlohmann::json rows = nlohmann::json::array();
    for (const auto& row : distinct.rows) {
        if (row.representative == nullptr) {
            continue;
        }
        const auto& organism = row.representative->organism;
        const double error = RootMeanSquareError(organism.expression, xs, ys);
        rows.push_back({
            {"expr", organism.getPresentation()},
            {"err", std::isfinite(error) ? error : -1.},
            {"rank", row.representative->rank},
            {"birth", row.birth},
            {"copies", row.copies},
        });
    }

    double x0 = xs.front();
    double x1 = xs.front();
    for (const double x : xs) {
        x0 = std::min(x0, x);
        x1 = std::max(x1, x);
    }
    const double span = x1 - x0;
    x0 -= span * 0.1;
    x1 += span * 0.1;

    nlohmann::json curve = nlohmann::json::array();
    if (!world.empty()) {
        const auto& best = world.front().organism.expression;
        for (int i = 0; i < kCurveSamples; ++i) {
            const double x = x0 + (x1 - x0) * i / (kCurveSamples - 1);
            const double y = Evaluate(best, x);
            // A gap in the curve (division by zero, a negative root) is null, so
            // the plot can break the line instead of drawing through it.
            if (std::isfinite(y)) {
                curve.push_back(nlohmann::json(y));
            } else {
                curve.push_back(nlohmann::json(nullptr));
            }
        }
    }

    std::string log;
    if (withLog) {
        std::ostringstream text;
        text << "Epoch " << epochsRun << ":\n"
             << Genetizer::FunctionGenetizerApplier::PrintWorld(world, wanted);
        log = text.str();
    }

    nlohmann::json answer = {
        {"epoch", epochsRun},
        {"unique", distinct.uniqueCount},
        {"total", distinct.totalCount},
        {"top", std::move(rows)},
        {"x0", x0},
        {"x1", x1},
        {"curve", std::move(curve)},
        {"log", log},
    };
    return answer.dump();
}

}  // namespace Mobile
