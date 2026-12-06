#include "core/words/markov/model.h"

#include "core/lib/random.h"
#include "core/words/data/corpus.h"
#include "core/words/data/vocabulary.h"
#include "core/words/error.h"
#include "core/words/markov/tokenization.h"

#include <algorithm>
#include <istream>
#include <limits>
#include <map>
#include <ranges>
#include <sstream>
#include <string_view>
#include <utility>

namespace Words {

namespace {

void ShiftContext(std::vector<TWordId>& context, const TWordId next) {
    std::rotate(context.begin(), context.begin() + 1, context.end());
    context.back() = next;
}

std::uint64_t SampleBelow(XorShift& rng, const std::uint64_t bound) {
    // XorShift produces nonzero values. Reject the incomplete final interval.
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    const auto last = max - max % bound;
    auto value = rng.nextInteger();
    while (value > last) {
        value = rng.nextInteger();
    }
    return (value - 1) % bound;
}

}  // namespace

class MarkovBuilder {
public:
    explicit MarkovBuilder(const MarkovBuildConfig& config) {
        if (config.order == 0) {
            throw ConfigError("Markov order must be positive");
        }
        model.order = config.order;
    }

    TWordId intern(const std::string_view token) {
        std::string key(token);
        const auto found = model.tokenIds.find(key);
        if (found != model.tokenIds.end()) {
            return found->second;
        }
        if (model.tokens.size() >= std::numeric_limits<TWordId>::max()) {
            throw VocabularyError("too many Markov tokens");
        }
        const auto id = static_cast<TWordId>(model.tokens.size());
        model.tokens.push_back(key);
        model.tokenIds.emplace(std::move(key), id);
        return id;
    }

    void add(const TWordId id) {
        if (context.size() < model.order) {
            context.push_back(id);
            return;
        }
        ++counts[context][id];
        ShiftContext(context, id);
    }

    MarkovModel finish() && {
        if (counts.empty()) {
            throw Error("Markov corpus needs more tokens than the order");
        }
        const auto rowCount = counts.size();
        if (rowCount > model.contextIds.max_size() / model.order ||
            rowCount > model.rowEnds.max_size()) {
            throw Error("too many Markov contexts");
        }
        const auto maxTransitions = std::min(model.nextIds.max_size(), model.cumulativeCounts.max_size());
        std::size_t transitionCount = 0;
        for (const auto& [key, transitions] : counts) {
            if (transitions.size() > maxTransitions - transitionCount) {
                throw Error("too many Markov transitions");
            }
            transitionCount += transitions.size();
        }
        model.contextIds.reserve(rowCount * model.order);
        model.rowEnds.reserve(rowCount);
        model.nextIds.reserve(transitionCount);
        model.cumulativeCounts.reserve(transitionCount);
        while (!counts.empty()) {
            auto node = counts.extract(counts.begin());
            const auto& key = node.key();
            model.contextIds.insert(model.contextIds.end(), key.begin(), key.end());

            std::uint64_t total = 0;
            for (const auto& [id, count] : node.mapped()) {
                total += count;
                model.nextIds.push_back(id);
                model.cumulativeCounts.push_back(total);
            }
            model.rowEnds.push_back(model.nextIds.size());
        }
        return std::move(model);
    }

private:
    MarkovModel model;
    std::vector<TWordId> context;
    std::map<std::vector<TWordId>, std::map<TWordId, std::uint64_t>> counts;
};

MarkovModel MarkovModel::Build(std::istream& text, const MarkovBuildConfig& config) {
    MarkovBuilder builder(config);
    for (std::string fragment; text >> fragment;) {
        for (const auto token : MarkovDetail::SplitPunctuation(fragment)) {
            builder.add(builder.intern(token));
        }
    }
    if (text.bad() || !text.eof()) {
        throw IoError("failed to read Markov corpus");
    }
    return std::move(builder).finish();
}

MarkovModel MarkovModel::Build(
    const Corpus& corpus, const Vocabulary& vocabulary, const MarkovBuildConfig& config) {
    MarkovBuilder builder(config);
    std::unordered_map<TWordId, std::vector<TWordId>> tokenizedWords;
    for (std::size_t i = 0; i < corpus.size(); ++i) {
        const auto wordId = corpus[i];
        if (wordId >= vocabulary.getSize()) {
            throw VocabularyError("Markov corpus contains an ID outside the vocabulary");
        }
        auto [word, inserted] = tokenizedWords.try_emplace(wordId);
        if (inserted) {
            for (const auto token : MarkovDetail::SplitPunctuation(vocabulary.getWord(wordId))) {
                word->second.push_back(builder.intern(token));
            }
        }
        for (const auto tokenId : word->second) {
            builder.add(tokenId);
        }
    }
    return std::move(builder).finish();
}

std::uint64_t MarkovModel::Continuations::count(const std::size_t index) const {
    return cumulativeCounts[index] - (index == 0 ? 0 : cumulativeCounts[index - 1]);
}

std::span<const TWordId> MarkovModel::contextAt(const std::size_t row) const {
    return std::span(contextIds).subspan(row * order, order);
}

MarkovModel::Continuations MarkovModel::continuationsAt(const std::size_t row) const {
    const auto start = row == 0 ? 0 : rowEnds[row - 1];
    const auto length = rowEnds[row] - start;
    return {std::span(nextIds).subspan(start, length),
            std::span(cumulativeCounts).subspan(start, length)};
}

std::optional<std::size_t> MarkovModel::findRow(const std::span<const TWordId> context) const {
    const auto rows = std::views::iota(std::size_t{0}, rowEnds.size());
    const auto found = std::ranges::lower_bound(
        rows, context, [](const auto lhs, const auto rhs) {
            return std::ranges::lexicographical_compare(lhs, rhs);
        }, [this](const auto row) { return contextAt(row); });
    if (found != rows.end() && std::ranges::equal(contextAt(*found), context)) {
        return *found;
    }
    return std::nullopt;
}

MarkovGenerator::MarkovGenerator(const MarkovModel& model, const MarkovGenerationConfig& config)
    : model(model), maxTokens(config.maxTokens), trace(config.trace) {
    if (maxTokens <= model.order) {
        throw ConfigError("Markov token limit must be greater than the order");
    }

    if (config.startMode == MarkovStartMode::Sentence) {
        if (!config.start.empty()) {
            startStatus = {false, "--start-at sentence cannot be combined with --start"};
        } else {
            prepareSentenceStarts();
            if (sentenceStarts.empty()) {
                startStatus = {false, "no sentence start with a continuation in the Markov model"};
            }
        }
        return;
    }

    if (config.start.empty()) {
        return;
    }
    std::vector<TWordId> start;
    std::istringstream input(config.start);
    for (std::string fragment; input >> fragment;) {
        for (const auto token : MarkovDetail::SplitPunctuation(fragment)) {
            const auto id = model.tokenIds.find(std::string(token));
            if (id == model.tokenIds.end()) {
                startStatus = {false, "unknown Markov start token: " + std::string(token)};
                return;
            }
            start.push_back(id->second);
        }
    }
    if (start.size() != model.order) {
        startStatus = {false, "Markov start must contain exactly "
                              + std::to_string(model.order) + " tokens"};
        return;
    }
    explicitStart = model.findRow(start);
    if (!explicitStart) {
        startStatus = {false, "Markov start has no continuation in the corpus"};
    }
}

void MarkovGenerator::prepareSentenceStarts() {
    for (const auto* mark : {".", "!", "?", "...", "…"}) {
        const auto id = model.tokenIds.find(mark);
        if (id == model.tokenIds.end()) {
            continue;
        }
        const auto rows = std::views::iota(std::size_t{0}, model.rowEnds.size());
        const auto matching = std::ranges::equal_range(
            rows, id->second, {}, [this](const auto row) { return model.contextAt(row).front(); });
        for (const auto boundary : matching) {
            const auto boundaryContext = model.contextAt(boundary);
            const auto continuations = model.continuationsAt(boundary).ids;
            std::vector<TWordId> context(boundaryContext.begin(), boundaryContext.end());
            // Shift off the punctuation. Each edge supplies the last token of an observed start.
            ShiftContext(context, continuations.front());
            for (const auto next : continuations) {
                context.back() = next;
                if (MarkovDetail::GetPunctuationSpacing(model.tokens[context.front()])
                    != MarkovDetail::Spacing::Regular) {
                    continue;
                }
                if (const auto start = model.findRow(context)) {
                    sentenceStarts.push_back(*start);
                }
            }
        }
    }
    std::ranges::sort(sentenceStarts);
    const auto duplicates = std::ranges::unique(sentenceStarts);
    sentenceStarts.erase(duplicates.begin(), duplicates.end());
}

MarkovGenerationReport MarkovGenerator::generate(XorShift& rng) const {
    MarkovGenerationReport report;
    if (!startStatus.ok) {
        report.status = startStatus;
        return report;
    }

    auto row = explicitStart;
    if (!sentenceStarts.empty()) {
        row = sentenceStarts[SampleBelow(rng, sentenceStarts.size())];
    } else if (!row) {
        row = SampleBelow(rng, model.rowEnds.size());
    }

    const auto initialContext = model.contextAt(*row);
    std::vector<TWordId> context(initialContext.begin(), initialContext.end());
    for (const auto id : context) {
        report.tokens.push_back(model.tokens[id]);
    }

    while (row && report.tokens.size() < maxTokens) {
        const auto continuations = model.continuationsAt(*row);
        const auto counts = continuations.cumulativeCounts;
        const auto roll = SampleBelow(rng, counts.back());
        const auto chosen = std::ranges::upper_bound(counts, roll) - counts.begin();
        const auto next = continuations.ids[chosen];
        if (trace) {
            auto& step = report.steps.emplace_back();
            step.context.reserve(context.size());
            for (const auto id : context) {
                step.context.push_back(model.tokens[id]);
            }
            step.candidates.reserve(continuations.ids.size());
            for (std::size_t i = 0; i < continuations.ids.size(); ++i) {
                step.candidates.push_back({model.tokens[continuations.ids[i]], continuations.count(i)});
            }
            step.selected = model.tokens[next];
        }
        report.tokens.push_back(model.tokens[next]);
        ShiftContext(context, next);
        row = model.findRow(context);
    }

    report.stopReason = report.tokens.size() == maxTokens
        ? MarkovStopReason::TokenLimit : MarkovStopReason::NoContinuation;
    return report;
}

MarkovGenerationReport GenerateMarkov(
    const MarkovModel& model, XorShift& rng, const MarkovGenerationConfig& config) {
    return MarkovGenerator(model, config).generate(rng);
}

}  // namespace Words
