#pragma once

#include "core/words/data/types.h"
#include "core/words/query/status.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <span>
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

    struct Continuations {
        std::span<const TWordId> ids;
        std::span<const std::uint64_t> cumulativeCounts;

        std::uint64_t count(std::size_t index) const;
    };

    std::span<const TWordId> contextAt(std::size_t row) const;
    Continuations continuationsAt(std::size_t row) const;
    std::optional<std::size_t> findRow(std::span<const TWordId> context) const;

    std::size_t order{0};
    std::vector<std::string> tokens;
    std::unordered_map<std::string, TWordId> tokenIds;
    std::vector<TWordId> contextIds;
    std::vector<std::size_t> rowEnds;
    std::vector<TWordId> nextIds;
    std::vector<std::uint64_t> cumulativeCounts;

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
    std::optional<std::size_t> explicitStart;
    std::vector<std::size_t> sentenceStarts;
};

MarkovGenerationReport GenerateMarkov(
    const MarkovModel& model, XorShift& rng, const MarkovGenerationConfig& config = {});

}  // namespace Words
