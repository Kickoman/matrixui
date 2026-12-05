#include <doctest/doctest.h>

#include "core/lib/random.h"
#include "core/words/data/corpus.h"
#include "core/words/data/vocabulary.h"
#include "core/words/error.h"
#include "core/words/markov/model.h"
#include "core/words/report/markov_report.h"

#include <sstream>

namespace {

Words::MarkovModel Build(const std::string& text, const std::size_t order) {
    std::istringstream input(text);
    return Words::MarkovModel::Build(input, {.order = order});
}

std::string Print(const Words::MarkovGenerationReport& report) {
    std::ostringstream out;
    Words::PrintMarkovReport(out, report);
    return out.str();
}

}  // namespace

TEST_CASE("Markov learns transitions around punctuation and across newlines") {
    const std::string text = "чай.\nУтро чай. Утро кофе. Вечер";
    XorShift rng(42);

    const auto firstOrder = Build(text, 1);
    const auto first = Words::GenerateMarkov(
        firstOrder, rng, {.start = ".", .maxTokens = 2, .trace = true});
    REQUIRE(first.status.ok);
    REQUIRE(first.steps.size() == 1);
    const auto& candidates = first.steps.front().candidates;
    REQUIRE(candidates.size() == 2);
    CHECK(candidates[0].token == "Утро");
    CHECK(candidates[0].count == 2);
    CHECK(candidates[1].token == "Вечер");
    CHECK(candidates[1].count == 1);
    CHECK(first.steps.front().selected == first.tokens.back());

    const auto secondOrder = Build(text, 2);
    const auto second = Words::GenerateMarkov(
        secondOrder, rng, {.start = "чай.", .maxTokens = 3, .trace = true});
    REQUIRE(second.status.ok);
    CHECK(second.tokens == std::vector<std::string>{"чай", ".", "Утро"});
    REQUIRE(second.steps.size() == 1);
    REQUIRE(second.steps.front().candidates.size() == 1);
    CHECK(second.steps.front().candidates.front().count == 2);
}

TEST_CASE("Markov formats UTF-8 punctuation and keeps numbers and hyphenated words whole") {
    const std::string text = "Сказал: «[по-русски 3,14]…» — потом 1.5... Финал?!";
    const auto model = Build(text, 2);
    XorShift rng(42);
    const auto report = Words::GenerateMarkov(model, rng, {.start = "Сказал:"});

    REQUIRE(report.status.ok);
    CHECK(report.tokens == std::vector<std::string>{
        "Сказал", ":", "«", "[", "по-русски", "3,14", "]", "…", "»", "—",
        "потом", "1.5", "...", "Финал", "?", "!",
    });
    CHECK(Words::FormatMarkovText(report.tokens) == text);
    CHECK(report.stopReason == Words::MarkovStopReason::NoContinuation);
    CHECK(report.steps.empty());
}

TEST_CASE("Markov models from text and an unfiltered encoded corpus give the same reports") {
    const std::string text = "чай.\nУтро чай. Утро кофе. Вечер";
    const auto raw = Build(text, 2);
    const auto encoded = [&] {
        std::istringstream vocabularyInput(text);
        const auto vocabulary = Words::Vocabulary::Build(vocabularyInput, 1, 0);
        std::istringstream corpusInput(text);
        const Words::Corpus corpus(Words::EncodeCorpus(corpusInput, vocabulary));
        return Words::MarkovModel::Build(corpus, vocabulary);
    }();

    XorShift rawRng(42);
    XorShift encodedRng(42);
    const Words::MarkovGenerationConfig config{.start = {}, .maxTokens = 10, .trace = true};
    for (int i = 0; i < 5; ++i) {
        CHECK(Print(Words::GenerateMarkov(raw, rawRng, config))
              == Print(Words::GenerateMarkov(encoded, encodedRng, config)));
    }
}

TEST_CASE("Markov stops on a cycle at the token limit and rejects invalid starts") {
    const auto model = Build("a b a b a b", 2);
    XorShift rng(42);
    const auto report = Words::GenerateMarkov(
        model, rng, {.start = "a b", .maxTokens = 5, .trace = true});
    REQUIRE(report.status.ok);
    CHECK(report.tokens == std::vector<std::string>{"a", "b", "a", "b", "a"});
    CHECK(report.steps.size() == 3);
    CHECK(report.stopReason == Words::MarkovStopReason::TokenLimit);

    CHECK_FALSE(Words::GenerateMarkov(model, rng, {.start = "a"}).status.ok);
    CHECK_FALSE(Words::GenerateMarkov(model, rng, {.start = "a x"}).status.ok);
    CHECK_FALSE(Words::GenerateMarkov(model, rng, {.start = "a a"}).status.ok);
    CHECK_THROWS_AS(Words::GenerateMarkov(model, rng, {.start = {}, .maxTokens = 2}),
                    Words::ConfigError);
}

TEST_CASE("Markov rejects a short input and invalid corpus IDs") {
    CHECK_THROWS_AS(Build("", 2), Words::Error);
    CHECK_THROWS_AS(Build("a b", 2), Words::Error);
    CHECK_THROWS_AS(Build("a b", 0), Words::ConfigError);

    std::istringstream input("a b");
    const auto vocabulary = Words::Vocabulary::Build(input, 1, 0);
    const Words::Corpus corpus(Words::TCorpus{0, 1, 2});
    CHECK_THROWS_AS(Words::MarkovModel::Build(corpus, vocabulary), Words::VocabularyError);
}
