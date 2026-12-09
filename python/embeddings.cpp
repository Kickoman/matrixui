#include "core/lib/file_stream.h"
#include "core/words/data/vocabulary.h"
#include "core/words/query/queries.h"
#include "core/words/query/word_lookup.h"
#include "core/words/error.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace MatrixGuiPython {
namespace {

using NamedScores = std::vector<std::pair<std::string, double>>;

struct EmbeddingExpressionResult {
    NamedScores cosAdd;
    NamedScores cosMul;
};

class EmbeddingModel {
public:
    static EmbeddingModel Load(
        const std::filesystem::path& vocabularyPath, const std::filesystem::path& embeddingsPath,
        const std::optional<std::filesystem::path>& subwordsPath, const std::string& morphology
    ) {
        auto vocabulary = Io::ReadFile(vocabularyPath, Words::Vocabulary::Load, std::ios::binary);
        auto index = Io::ReadFile(embeddingsPath, Words::EmbeddingIndex::Load, std::ios::binary);
        if (vocabulary.getSize() != index.getWords()) {
            throw Io::Error("Embeddings and vocabulary have a different number of rows");
        }

        bool useRussianMorphology = false;
        try {
            useRussianMorphology = Words::ParseQueryMorphology(morphology);
            Words::RequireQueryMorphology(vocabulary, useRussianMorphology);
        } catch (const Words::ConfigError& error) {
            throw std::invalid_argument(error.what());
        }

        std::optional<Words::SubwordVectors> subwords;
        if (subwordsPath) {
            subwords = Io::ReadFile(*subwordsPath, Words::SubwordVectors::Load, std::ios::binary);
            if (subwords->getDim() != index.getDim()) {
                throw Io::Error("Subword vectors and embeddings have different dimensions");
            }
        }

        return EmbeddingModel(std::move(vocabulary), std::move(index), std::move(subwords),
                              useRussianMorphology);
    }

    std::size_t dimension() const { return index.getDim(); }
    std::size_t vocabularySize() const { return vocabulary.getSize(); }
    bool hasSubwords() const { return subwords.has_value(); }

    py::array_t<Words::TFloat> vector(const std::string& word) const {
        const auto resolved = Words::ResolveQueryWord(vocabulary, word, useRussianMorphology);
        std::vector<Words::TFloat> composed;
        std::span<const Words::TFloat> values;
        if (resolved.id) {
            values = {index.getNormalized().row(*resolved.id), dimension()};
        } else if (subwords && resolved.subwordToken) {
            composed = Words::Normalized(subwords->compose(*resolved.subwordToken));
            values = composed;
        }
        if (values.empty()) {
            throw std::invalid_argument("No embedding available for '" + word + "'");
        }

        py::array_t<Words::TFloat> result(values.size());
        std::ranges::copy(values, result.mutable_data());
        return result;
    }

    NamedScores nearest(const std::string& word, const std::size_t topK) const {
        const auto report = Words::QueryNeighbours(vocabulary, index, word, topK, useRussianMorphology);
        if (!report.status.ok && subwords && report.subwordToken) {
            const auto oov = Words::QuerySubwordNeighbours(index, *subwords, *report.subwordToken, topK);
            return namedNeighbours(oov.status, oov.neighbours);
        }
        return namedNeighbours(report.status, report.neighbours);
    }

    NamedScores analogy(
        const std::string& a, const std::string& b, const std::string& c, const std::size_t topK
    ) const {
        const auto report = Words::QueryAnalogy(vocabulary, index, a, b, c, topK, useRussianMorphology);
        return namedNeighbours(report.status, report.neighbours);
    }

    EmbeddingExpressionResult expression(const std::string& text, const std::size_t topK) const {
        const auto report = Words::QueryExpression(vocabulary, index, text, topK, useRussianMorphology);
        EmbeddingExpressionResult result;
        result.cosAdd = namedNeighbours(report.status, report.cosAdd);
        result.cosMul.reserve(report.cosMul.size());
        for (const auto& match : report.cosMul) {
            result.cosMul.emplace_back(vocabulary.getWord(match.id), match.score);
        }
        return result;
    }

private:
    EmbeddingModel(
        Words::Vocabulary vocabulary, Words::EmbeddingIndex index, std::optional<Words::SubwordVectors> subwords,
        bool useRussianMorphology
    ) : vocabulary(std::move(vocabulary)), index(std::move(index)), subwords(std::move(subwords)),
        useRussianMorphology(useRussianMorphology) {}

    NamedScores namedNeighbours(
        const Words::QueryStatus& status, const std::vector<Words::Neighbour>& neighbours
    ) const {
        if (!status.ok) {
            throw std::invalid_argument(status.message);
        }
        NamedScores scores;
        scores.reserve(neighbours.size());
        for (const auto& neighbour : neighbours) {
            scores.emplace_back(vocabulary.getWord(neighbour.id), neighbour.similarity);
        }
        return scores;
    }

    Words::Vocabulary vocabulary;
    Words::EmbeddingIndex index;
    std::optional<Words::SubwordVectors> subwords;
    bool useRussianMorphology;
};

}  // namespace

void BindEmbeddings(py::module_& module) {
    using ReleaseGil = py::call_guard<py::gil_scoped_release>;

    py::class_<EmbeddingExpressionResult>(module, "EmbeddingExpressionResult")
        .def_readonly("cos_add", &EmbeddingExpressionResult::cosAdd)
        .def_readonly("cos_mul", &EmbeddingExpressionResult::cosMul);

    py::class_<EmbeddingModel>(module, "EmbeddingModel")
        .def_static("load", &EmbeddingModel::Load, py::arg("vocabulary"), py::arg("embeddings"),
                    py::kw_only(), py::arg("subwords") = py::none(),
                    py::arg("morphology") = "auto", ReleaseGil())
        .def_property_readonly("dimension", &EmbeddingModel::dimension)
        .def_property_readonly("vocabulary_size", &EmbeddingModel::vocabularySize)
        .def_property_readonly("has_subwords", &EmbeddingModel::hasSubwords)
        .def("vector", &EmbeddingModel::vector, py::arg("word"),
             "Return a normalized float32 NumPy vector for a word.")
        .def("nearest", &EmbeddingModel::nearest, py::arg("word"), py::kw_only(),
             py::arg("top_k") = 10, ReleaseGil())
        .def("analogy", &EmbeddingModel::analogy, py::arg("a"), py::arg("b"), py::arg("c"),
             py::kw_only(), py::arg("top_k") = 10, ReleaseGil())
        .def("expression", &EmbeddingModel::expression, py::arg("text"), py::kw_only(),
             py::arg("top_k") = 10, ReleaseGil());
}

}  // namespace MatrixGuiPython
