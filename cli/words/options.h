#pragma once

#include "core/words/config.h"
#include "core/words/data/vocabulary.h"
#include "core/words/markov/model.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace WordsCli {

struct BuildVocabularyOptions {
    std::filesystem::path input;
    std::filesystem::path output;
    std::size_t minCount{5};
    std::size_t pruneThreshold{Words::Vocabulary::DefaultPruneThreshold};
    std::string textProfile{"raw"};
    std::size_t threads{1};
    bool progress{false};
};

struct InspectOptions {
    std::filesystem::path input;
    std::size_t topN{15};
    std::string textProfile{"raw"};
};

struct LoadVocabularyOptions {
    std::filesystem::path input;
};

struct BuildCorpusOptions {
    std::filesystem::path input;
    std::filesystem::path output;
    std::filesystem::path vocabulary;
    std::size_t threads{1};
    bool progress{false};
};

struct LoadCorpusOptions {
    std::filesystem::path input;
};

struct TrainOptions {
    std::filesystem::path vocabulary;
    std::filesystem::path corpus;
    std::filesystem::path output;
    std::filesystem::path subwords;
    std::string corpusStorage{"auto"};
    Words::WordsConfig config;
};

struct NeighboursOptions {
    std::filesystem::path vocabulary;
    std::filesystem::path embeddings;
    std::filesystem::path subwords;
    std::string word;
    std::size_t count{10};
    std::string morphology{"auto"};
};

struct MarkovSourceOptions {
    std::filesystem::path input;
    std::filesystem::path vocabulary;
    std::filesystem::path corpus;
    std::optional<std::size_t> order;
};

struct BuildMarkovOptions {
    MarkovSourceOptions source;
    std::filesystem::path output;
};

struct MarkovOptions {
    MarkovSourceOptions source;
    std::filesystem::path model;
    Words::MarkovGenerationConfig generation;
    std::size_t count{5};
    std::uint64_t seed{1};
};

struct EvaluateOptions {
    std::filesystem::path vocabulary;
    std::filesystem::path embeddings;
    std::filesystem::path analogies;
    std::filesystem::path similarity;
    std::size_t scoreColumn{2};
    std::size_t restrictTo{30000};
    std::size_t threads{0};
};

struct ExpressionOptions {
    std::filesystem::path vocabulary;
    std::filesystem::path embeddings;
    std::string expression;
    std::size_t count{10};
    std::string morphology{"auto"};
};

struct OddOneOptions {
    std::filesystem::path vocabulary;
    std::filesystem::path embeddings;
    std::string words;
    std::string morphology{"auto"};
};

struct AxisOptions {
    std::filesystem::path vocabulary;
    std::filesystem::path embeddings;
    std::string axis;
    std::string words;
    std::size_t restrictTo{30000};
    std::size_t count{10};
    std::string morphology{"auto"};
};

}  // namespace WordsCli
