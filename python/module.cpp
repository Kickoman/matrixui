#include "core/functions/applier.h"
#include "core/lib/file_stream.h"
#include "core/lib/random.h"
#include "core/words/data/text_profile.h"
#include "core/words/error.h"
#include "core/words/markov/model.h"
#include "core/words/report/markov_report.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace MatrixGuiPython {

void BindEmbeddings(py::module_& module);
void BindNeural(py::module_& module);

namespace {

std::vector<std::string> RussianLemmas(const std::string& word) {
    std::istringstream input(word);
    Words::TextTokenReader tokens(input, Words::TextProfile::RussianSurface);
    std::string surface;
    std::string extra;
    if (!tokens.next(surface) || tokens.next(extra)) {
        throw std::invalid_argument("russian_lemmas expects one token");
    }

    std::vector<std::string> lemmas;
    for (auto& analysis : Words::AnalyzeRussian(surface)) {
        if (std::ranges::find(lemmas, analysis.lemma) == lemmas.end()) {
            lemmas.push_back(std::move(analysis.lemma));
        }
    }
    return lemmas;
}

Words::MarkovGenerationReport GenerateMarkov(
    const Words::MarkovModel& model, const std::uint64_t seed, const std::size_t maxTokens,
    const std::optional<std::string>& start, const std::string& startAt, const bool trace
) {
    Words::MarkovGenerationConfig config;
    config.start = start.value_or("");
    config.maxTokens = maxTokens;
    config.trace = trace;
    if (startAt == "sentence") {
        config.startMode = Words::MarkovStartMode::Sentence;
    } else if (startAt != "random") {
        throw std::invalid_argument("start_at must be 'random' or 'sentence'");
    }

    try {
        XorShift rng(seed);
        auto result = Words::GenerateMarkov(model, rng, config);
        if (!result.status.ok) {
            throw std::invalid_argument(result.status.message);
        }
        return result;
    } catch (const Words::ConfigError& error) {
        throw std::invalid_argument(error.what());
    }
}

void BindMarkov(py::module_& module) {
    py::enum_<Words::MarkovStopReason>(module, "MarkovStopReason")
        .value("TOKEN_LIMIT", Words::MarkovStopReason::TokenLimit)
        .value("NO_CONTINUATION", Words::MarkovStopReason::NoContinuation);

    py::class_<Words::MarkovCandidate>(module, "MarkovCandidate")
        .def_readonly("token", &Words::MarkovCandidate::token)
        .def_readonly("count", &Words::MarkovCandidate::count);

    py::class_<Words::MarkovStep>(module, "MarkovStep")
        .def_readonly("context", &Words::MarkovStep::context)
        .def_readonly("candidates", &Words::MarkovStep::candidates)
        .def_readonly("selected", &Words::MarkovStep::selected);

    py::class_<Words::MarkovGenerationReport>(module, "MarkovResult")
        .def_property_readonly("text", [](const Words::MarkovGenerationReport& report) {
            return Words::FormatMarkovText(report.tokens);
        })
        .def_readonly("tokens", &Words::MarkovGenerationReport::tokens)
        .def_readonly("stop_reason", &Words::MarkovGenerationReport::stopReason)
        .def_readonly("steps", &Words::MarkovGenerationReport::steps);

    py::class_<Words::MarkovModel>(module, "MarkovModel")
        .def_static("load", [](const std::filesystem::path& path) {
            return Io::ReadFile(path, Words::MarkovModel::Load, std::ios::binary);
        }, py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("order", &Words::MarkovModel::getOrder)
        .def("generate", &GenerateMarkov, py::kw_only(),
             py::arg("seed") = 1, py::arg("max_tokens") = 40, py::arg("start") = py::none(),
             py::arg("start_at") = "random", py::arg("trace") = false,
             py::call_guard<py::gil_scoped_release>());
}

void BindFunctions(py::module_& module) {
    using Variables = std::unordered_map<std::string, double>;

    py::class_<Genetizer::Expression>(module, "Expression")
        .def(py::init([](const std::string& text) {
            try {
                return Genetizer::Expression(text);
            } catch (const std::runtime_error& error) {
                throw std::invalid_argument(error.what());
            }
        }), py::arg("text"))
        .def("evaluate", [](const Genetizer::Expression& expression, const Variables& values) {
            Genetizer::VariableHolder variables;
            for (const auto& [name, value] : values) {
                variables.setVariable(name, value);
            }
            return expression.run(variables);
        }, py::arg("variables") = Variables{});
}

}  // namespace
}  // namespace MatrixGuiPython

PYBIND11_MODULE(_core, module) {
    module.doc() = "Native MatrixUI inference and Russian morphology.";
    py::register_local_exception<Io::Error>(module, "ModelLoadError", PyExc_OSError);
    module.def("russian_lemmas", &MatrixGuiPython::RussianLemmas, py::arg("word"),
               "Return the distinct dictionary lemmas of one Russian word.",
               py::call_guard<py::gil_scoped_release>());

    MatrixGuiPython::BindMarkov(module);
    MatrixGuiPython::BindEmbeddings(module);
    MatrixGuiPython::BindNeural(module);
    MatrixGuiPython::BindFunctions(module);
}
