#pragma once

#include "core/words/data/types.h"
#include "core/words/query/status.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

class XorShift;

namespace Words {

class Corpus;
class Vocabulary;

struct MarkovBuildConfig {
    std::size_t order{2};
};

enum class MarkovStartMode { Random, Sentence };

struct MarkovGenerationConfig {
    std::string start;
    std::size_t maxTokens{40};
    bool trace{false};
    MarkovStartMode startMode{MarkovStartMode::Random};
};

enum class MarkovStopReason { TokenLimit, NoContinuation };

struct MarkovCandidate {
    std::string token;
    std::uint64_t count;
};

struct MarkovStep {
    std::vector<std::string> context;
    std::vector<MarkovCandidate> candidates;
    std::string selected;
};

struct MarkovGenerationReport {
    QueryStatus status;
    std::vector<std::string> tokens;
    std::optional<MarkovStopReason> stopReason;
    std::vector<MarkovStep> steps;
};

class MarkovModel {
public:
    static MarkovModel Build(std::istream& text, const MarkovBuildConfig& config = {});
    static MarkovModel Build(const Corpus& corpus, const Vocabulary& vocabulary,
                             const MarkovBuildConfig& config = {});
    static void Save(std::ostream& out, const MarkovModel& model);
    static MarkovModel Load(std::istream& in);

    std::size_t getOrder() const { return order; }

private:
    MarkovModel() = default;

    struct Transition {
        TWordId next;
        std::uint64_t count;
    };

    struct Row {
        std::vector<TWordId> context;
        std::vector<Transition> transitions;
        std::uint64_t total{0};
    };

    const Row* findRow(const std::vector<TWordId>& context) const;

    std::size_t order{0};
    std::vector<std::string> tokens;
    std::unordered_map<std::string, TWordId> tokenIds;
    std::vector<Row> rows;

    friend class MarkovBuilder;
    friend class MarkovGenerator;
};

class MarkovGenerator {
public:
    // The model must outlive the generator and its prepared start contexts.
    explicit MarkovGenerator(const MarkovModel& model, const MarkovGenerationConfig& config = {});
    MarkovGenerator(const MarkovModel&&, const MarkovGenerationConfig& = {}) = delete;

    MarkovGenerationReport generate(XorShift& rng) const;

private:
    void prepareSentenceStarts();

    const MarkovModel& model;
    std::size_t maxTokens;
    bool trace;
    QueryStatus startStatus;
    const MarkovModel::Row* explicitStart{nullptr};
    std::vector<std::size_t> sentenceStarts;
};

MarkovGenerationReport GenerateMarkov(
    const MarkovModel& model, XorShift& rng, const MarkovGenerationConfig& config = {});

}  // namespace Words
