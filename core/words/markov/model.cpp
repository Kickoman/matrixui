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
        model.rows.reserve(counts.size());
        while (!counts.empty()) {
            auto node = counts.extract(counts.begin());
            MarkovModel::Row row;
            row.context = std::move(node.key());
            row.transitions.reserve(node.mapped().size());
            for (const auto& [id, count] : node.mapped()) {
                row.transitions.push_back({id, count});
                row.total += count;
            }
            model.rows.push_back(std::move(row));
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

const MarkovModel::Row* MarkovModel::findRow(const std::vector<TWordId>& context) const {
    const auto row = std::ranges::lower_bound(rows, context, {}, &Row::context);
    return row != rows.end() && row->context == context ? &*row : nullptr;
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
    if (explicitStart == nullptr) {
        startStatus = {false, "Markov start has no continuation in the corpus"};
    }
}

void MarkovGenerator::prepareSentenceStarts() {
    for (const auto* mark : {".", "!", "?", "...", "…"}) {
        const auto id = model.tokenIds.find(mark);
        if (id == model.tokenIds.end()) {
            continue;
        }
        const auto matching = std::ranges::equal_range(
            model.rows, id->second, {}, [](const auto& row) { return row.context.front(); });
        for (const auto& boundary : matching) {
            auto context = boundary.context;
            // Shift off the punctuation. Each edge supplies the last token of an observed start.
            ShiftContext(context, boundary.transitions.front().next);
            for (const auto& transition : boundary.transitions) {
                context.back() = transition.next;
                if (MarkovDetail::GetPunctuationSpacing(model.tokens[context.front()])
                    != MarkovDetail::Spacing::Regular) {
                    continue;
                }
                if (const auto* start = model.findRow(context)) {
                    sentenceStarts.push_back(static_cast<std::size_t>(start - model.rows.data()));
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

    const auto* row = explicitStart;
    if (!sentenceStarts.empty()) {
        row = &model.rows[sentenceStarts[SampleBelow(rng, sentenceStarts.size())]];
    } else if (row == nullptr) {
        row = &model.rows[SampleBelow(rng, model.rows.size())];
    }

    auto context = row->context;
    for (const auto id : context) {
        report.tokens.push_back(model.tokens[id]);
    }

    while (row != nullptr && report.tokens.size() < maxTokens) {
        auto roll = SampleBelow(rng, row->total);
        auto chosen = row->transitions.begin();
        while (roll >= chosen->count) {
            roll -= chosen->count;
            ++chosen;
        }
        const auto next = chosen->next;
        if (trace) {
            auto& step = report.steps.emplace_back();
            step.context.reserve(context.size());
            for (const auto id : context) {
                step.context.push_back(model.tokens[id]);
            }
            step.candidates.reserve(row->transitions.size());
            for (const auto& candidate : row->transitions) {
                step.candidates.push_back({model.tokens[candidate.next], candidate.count});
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
