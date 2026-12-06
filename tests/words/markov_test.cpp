#include <doctest/doctest.h>

#include "core/lib/random.h"
#include "core/lib/write.h"
#include "core/words/data/corpus.h"
#include "core/words/data/vocabulary.h"
#include "core/words/error.h"
#include "core/words/markov/model.h"
#include "core/words/report/markov_report.h"

#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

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

TEST_CASE("Markov sentence starts use observed contexts at orders one and three") {
    const std::string text = "Она ушла. Вечером пью чай... Утром читаю книгу?! "
                             "Вечером пью чай! Ночью смотрю фильм… Днём гуляю сам. "
                             "«Цитата» Потом иду домой.";
    const std::set<std::string> expected{"Вечером", "Утром", "Ночью", "Днём"};
    for (const std::size_t order : {1, 3}) {
        const auto model = Build(text, order);
        const Words::MarkovGenerator generator(model, {
            .start = {}, .maxTokens = order + 1, .trace = true,
            .startMode = Words::MarkovStartMode::Sentence,
        });
        XorShift rng(42);
        XorShift repeatedRng(42);
        std::set<std::string> seen;
        for (int i = 0; i < 40; ++i) {
            const auto report = generator.generate(rng);
            REQUIRE(report.status.ok);
            REQUIRE(report.tokens.size() == order + 1);
            REQUIRE(report.steps.size() == 1);
            CHECK(report.steps.front().context
                  == std::vector<std::string>(report.tokens.begin(), report.tokens.begin() + order));
            CHECK(Print(report) == Print(generator.generate(repeatedRng)));
            seen.insert(report.tokens.front());
        }
        CHECK(seen == expected);
    }
}

TEST_CASE("Markov sentence starts report missing continuations and conflicting starts") {
    XorShift rng(42);
    const Words::MarkovGenerationConfig config{
        .start = {}, .startMode = Words::MarkovStartMode::Sentence,
    };
    for (const std::string text : {"Она ушла домой", "Она ушла. Последнее"}) {
        const auto report = Words::GenerateMarkov(Build(text, 1), rng, config);
        CHECK_FALSE(report.status.ok);
        CHECK(report.status.message == "no sentence start with a continuation in the Markov model");
        CHECK(report.tokens.empty());
    }

    auto conflict = config;
    conflict.start = "Она";
    const auto report = Words::GenerateMarkov(Build("Она ушла. Потом вернулась.", 1), rng, conflict);
    CHECK_FALSE(report.status.ok);
    CHECK(report.status.message == "--start-at sentence cannot be combined with --start");
}

TEST_CASE("A loaded Markov model reproduces explicit and random starts and their traces") {
    const auto model = Build("чай. Утро чай. Утро чай. Вечер", 2);
    std::stringstream file;
    Words::MarkovModel::Save(file, model);
    const auto loaded = Words::MarkovModel::Load(file);
    CHECK(loaded.getOrder() == 2);

    for (const std::string start : {"", "чай."}) {
        const Words::MarkovGenerationConfig config{.start = start, .trace = true};
        XorShift originalRng(42);
        XorShift loadedRng(42);
        for (int i = 0; i < 5; ++i) {
            const auto original = Words::GenerateMarkov(model, originalRng, config);
            const auto restored = Words::GenerateMarkov(loaded, loadedRng, config);
            REQUIRE(restored.status.ok);
            CHECK(restored.stopReason == original.stopReason);
            CHECK(Print(restored) == Print(original));
        }
    }

    const Words::MarkovGenerationConfig sentence{
        .start = {}, .trace = true, .startMode = Words::MarkovStartMode::Sentence,
    };
    XorShift originalRng(42);
    XorShift loadedRng(42);
    const auto restored = Words::GenerateMarkov(loaded, loadedRng, sentence);
    REQUIRE(restored.status.ok);
    CHECK(Print(restored) == Print(Words::GenerateMarkov(model, originalRng, sentence)));

    std::ostream broken(nullptr);
    CHECK_THROWS_AS(Words::MarkovModel::Save(broken, model), Words::IoError);
}

TEST_CASE("Markov v1 files retain their bytes on seekable and non-seekable streams") {
    std::ostringstream legacy;
    legacy.write("WMRK", 4);
    WriteBinaryLE(legacy, std::uint32_t{1});
    WriteBinaryLE(legacy, std::uint64_t{1}); // order
    WriteBinaryLE(legacy, std::uint64_t{3}); // tokens
    WriteBinaryLE(legacy, std::uint64_t{3}); // rows
    for (const char token : {'a', 'b', 'c'}) {
        WriteBinaryLE(legacy, std::uint64_t{1});
        legacy.put(token);
    }
    const auto writeRow = [&](const std::uint32_t context,
                              const std::initializer_list<std::pair<std::uint32_t, std::uint64_t>> edges) {
        WriteBinaryLE(legacy, context);
        WriteBinaryLE(legacy, static_cast<std::uint64_t>(edges.size()));
        for (const auto& [next, count] : edges) {
            WriteBinaryLE(legacy, next);
            WriteBinaryLE(legacy, count);
        }
    };
    writeRow(0, {{1, 2}, {2, 1}});
    writeRow(1, {{0, 1}});
    writeRow(2, {{0, 1}});
    const auto bytes = legacy.str();

    const auto verify = [&](std::istream& in) {
        const auto model = Words::MarkovModel::Load(in);
        XorShift rng(42);
        const auto report = Words::GenerateMarkov(model, rng, {.start = "a", .maxTokens = 2, .trace = true});
        REQUIRE(report.status.ok);
        REQUIRE(report.steps.size() == 1);
        const auto& candidates = report.steps.front().candidates;
        REQUIRE(candidates.size() == 2);
        CHECK(candidates[0].token == "b");
        CHECK(candidates[0].count == 2);
        CHECK(candidates[1].token == "c");
        CHECK(candidates[1].count == 1);

        std::ostringstream saved;
        Words::MarkovModel::Save(saved, model);
        CHECK(saved.str() == bytes);
    };

    std::istringstream seekable("prefix" + bytes);
    seekable.seekg(6);
    verify(seekable);

    class NonSeekableBuffer : public std::stringbuf {
    public:
        using std::stringbuf::stringbuf;
    private:
        pos_type seekoff(off_type, std::ios::seekdir, std::ios::openmode) override {
            return pos_type(off_type(-1));
        }
    };
    NonSeekableBuffer buffer(bytes);
    std::istream streaming(&buffer);
    verify(streaming);

    std::ostringstream built;
    Words::MarkovModel::Save(built, Build("a b a c a b", 1));
    CHECK(built.str() == bytes);
}

TEST_CASE("Markov counts rehashed contexts of arbitrary order in canonical v1 order") {
    constexpr Words::TWordId tokenCount = 64;
    std::vector<Words::TWordId> tokens;
    for (Words::TWordId id = 0; id < tokenCount; ++id) {
        tokens.push_back(id);
    }
    XorShift rng(42);
    for (std::size_t i = 0; i < 2048; ++i) {
        tokens.push_back(static_cast<Words::TWordId>(rng.nextInteger(tokenCount)));
    }
    const auto sample = tokens;
    tokens.insert(tokens.end(), sample.begin(), sample.end());

    std::ostringstream text;
    for (const auto id : tokens) {
        text << 'w' << id << ' ';
    }
    std::istringstream vocabularyInput(text.str());
    const auto vocabulary = Words::Vocabulary::Build(vocabularyInput, 1, 0);
    std::istringstream corpusInput(text.str());
    const Words::Corpus corpus(Words::EncodeCorpus(corpusInput, vocabulary));

    for (const std::size_t order : {4, 17}) {
        CAPTURE(order);
        std::map<std::vector<Words::TWordId>, std::map<Words::TWordId, std::uint64_t>> expected;
        for (std::size_t i = order; i < tokens.size(); ++i) {
            ++expected[{tokens.begin() + i - order, tokens.begin() + i}][tokens[i]];
        }

        std::ostringstream legacy;
        legacy.write("WMRK", 4);
        WriteBinaryLE(legacy, std::uint32_t{1});
        WriteBinaryLE(legacy, static_cast<std::uint64_t>(order));
        WriteBinaryLE(legacy, static_cast<std::uint64_t>(tokenCount));
        WriteBinaryLE(legacy, static_cast<std::uint64_t>(expected.size()));
        for (Words::TWordId id = 0; id < tokenCount; ++id) {
            const auto token = "w" + std::to_string(id);
            WriteBinaryLE(legacy, static_cast<std::uint64_t>(token.size()));
            legacy << token;
        }
        for (const auto& [context, edges] : expected) {
            for (const auto id : context) {
                WriteBinaryLE(legacy, id);
            }
            WriteBinaryLE(legacy, static_cast<std::uint64_t>(edges.size()));
            for (const auto& [id, count] : edges) {
                WriteBinaryLE(legacy, id);
                WriteBinaryLE(legacy, count);
            }
        }

        std::ostringstream raw;
        Words::MarkovModel::Save(raw, Build(text.str(), order));
        CHECK(raw.str() == legacy.str());
        std::ostringstream encoded;
        Words::MarkovModel::Save(encoded, Words::MarkovModel::Build(corpus, vocabulary, {.order = order}));
        CHECK(encoded.str() == legacy.str());
    }
}

TEST_CASE("Markov model loading rejects malformed or truncated files") {
    std::stringstream file;
    Words::MarkovModel::Save(file, Build("a b a c", 1));
    const auto bytes = file.str();
    REQUIRE(bytes.starts_with("WMRK"));
    for (std::size_t length = 0; length < bytes.size(); ++length) {
        std::istringstream input(bytes.substr(0, length));
        CHECK_THROWS_AS(Words::MarkovModel::Load(input), Words::IoError);
    }

    const auto reject = [&]<typename T>(const std::size_t offset, const T value) {
        std::stringstream corrupted(bytes);
        corrupted.seekp(offset);
        WriteBinaryLE(corrupted, value);
        CHECK_THROWS_AS(Words::MarkovModel::Load(corrupted), Words::IoError);
    };

    constexpr std::size_t headerSize = 32;
    constexpr std::size_t tokenSize = 9;
    constexpr std::size_t firstRow = headerSize + 3 * tokenSize;
    constexpr std::size_t firstContinuation = firstRow + 4 + 8;
    constexpr std::size_t secondContinuation = firstContinuation + 4 + 8;
    constexpr std::size_t secondRow = secondContinuation + 4 + 8;
    reject(4, std::uint32_t{2});                            // version
    reject(8, std::uint64_t{0});                            // order
    reject(headerSize, std::uint64_t{1} << 30);             // truncation inside a token
    reject(headerSize + tokenSize + 8, 'a');                // duplicate token
    reject(firstRow, std::uint32_t{3});                     // context ID
    reject(secondRow, std::uint32_t{0});                    // duplicate context
    reject(firstContinuation, std::uint32_t{3});            // continuation ID
    reject(secondContinuation, std::uint32_t{1});           // duplicate continuation
    reject(firstContinuation + 4, std::uint64_t{0});         // zero frequency
    reject(firstContinuation + 4, std::numeric_limits<std::uint64_t>::max());

    std::istringstream trailing(bytes + "x");
    CHECK_THROWS_AS(Words::MarkovModel::Load(trailing), Words::IoError);
}
