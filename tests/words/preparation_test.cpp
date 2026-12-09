#include <doctest/doctest.h>

#include "core/words/data/corpus.h"
#include "core/words/data/prepare_text.h"
#include "core/words/data/vocabulary.h"

#include <sstream>

using namespace Words;

namespace {

std::string SavedVocabulary(const Vocabulary& vocabulary) {
    std::ostringstream file;
    Vocabulary::Save(file, vocabulary);
    return file.str();
}

class NonSeekableText : public std::stringbuf {
public:
    using std::stringbuf::stringbuf;

    pos_type seekoff(off_type, std::ios::seekdir, std::ios::openmode) override {
        return pos_type(off_type(-1));
    }
};

}  // namespace

TEST_CASE("Preparation yields identical artifacts with multiple workers and across fragment boundaries") {
    std::string source = "\xef\xbb\xbf«МАШИНАМИ», машина машина. ";
    for (int i = 0; i < 2500; ++i) {
        source += "всё стали машинами\xc2\xa0машиной 3,14 по-русски " + std::to_string(i) + "\r\n";
    }
    source += std::string(300 * 1024, 'x');
    source += " \xef\xbb\xbfмашина машину...";

    for (const auto profile : {TextProfile::Raw, TextProfile::RussianSurface, TextProfile::RussianLemma}) {
        if (profile == TextProfile::RussianLemma && !RussianMorphologyAvailable()) {
            continue;
        }
        for (const std::size_t prune : {0, 100}) {
            CAPTURE(TextProfileName(profile));
            CAPTURE(prune);
            VocabularyBuildStats expectedStats;
            std::istringstream input(source);
            const auto expected = Vocabulary::Build(input, 2, prune, &expectedStats, profile);
            if (prune) {
                CHECK(expectedStats.pruneRuns > 0);
            }
            std::istringstream corpusText(source + " entirely-unknown");
            std::ostringstream expectedCorpus;
            SaveCorpus(expectedCorpus, EncodeCorpus(corpusText, expected));

            for (const std::size_t threads : {1, 2, 4}) {
                CAPTURE(threads);
                std::vector<PreparationProgress> events;
                const PreparationOptions options{threads, source.size(), [&](const auto& event) {
                    events.push_back(event);
                }};
                VocabularyBuildStats actualStats;
                std::istringstream actualInput(source);
                const auto actual = Vocabulary::Build(actualInput, 2, prune, &actualStats, profile, options);
                CHECK(SavedVocabulary(actual) == SavedVocabulary(expected));
                CHECK(actualStats.pruneRuns == expectedStats.pruneRuns);
                CHECK(actualStats.finalMinReduce == expectedStats.finalMinReduce);
                REQUIRE(events.size() >= 2);
                CHECK(events.front().percent() == 0);
                CHECK(events.back().phase == PreparationPhase::FormingVocabulary);
                CHECK(events.back().bytesProcessed == source.size());
                CHECK(events.back().tokensProcessed == expected.getRawTokens());
                for (std::size_t i = 1; i < events.size(); ++i) {
                    CHECK(events[i].bytesProcessed >= events[i - 1].bytesProcessed);
                    CHECK(events[i].tokensProcessed >= events[i - 1].tokensProcessed);
                }

                events.clear();
                std::istringstream actualCorpusText(source + " entirely-unknown");
                std::stringstream actualCorpus;
                CHECK(EncodeCorpusToStream(actualCorpusText, actual, actualCorpus, 7, options)
                      <= expected.getRawTokens());
                CHECK(actualCorpus.str() == expectedCorpus.str());
                CHECK(events.back().phase == PreparationPhase::FinalizingCorpus);
            }
        }
    }
}

TEST_CASE("Preparation reports tokens for non-seekable input and handles an empty corpus") {
    std::istringstream words("a b");
    const auto vocabulary = Vocabulary::Build(words, 1);
    for (const std::size_t threads : {1, 2}) {
        NonSeekableText buffer("a z b");
        std::istream input(&buffer);
        std::vector<PreparationProgress> events;
        const PreparationOptions options{threads, 5, [&](const auto& event) { events.push_back(event); }};
        std::stringstream out;
        CHECK(EncodeCorpusToStream(input, vocabulary, out, 1, options) == 2);
        REQUIRE(events.size() >= 2);
        CHECK_FALSE(events.front().percent().has_value());
        CHECK(events.back().tokensProcessed == 3);

        std::istringstream empty;
        std::stringstream emptyOut;
        CHECK(EncodeCorpusToStream(empty, vocabulary, emptyOut, 1, options) == 0);
        CHECK(LoadCorpus(emptyOut).empty());
    }
}

TEST_CASE("Preparation joins its workers after processing and writing failures") {
    std::istringstream input("a b");
    const PreparationOptions options{2, std::nullopt, {}};
    PreparationReporter reporter(options);
    CHECK_THROWS_WITH(
        PreparationDetail::ProcessTextBlocks<TCorpus>(input, TextProfile::Raw, 2, reporter,
            [](auto&, auto&) { throw Error("worker failed"); }, [](const auto&) {}),
        "worker failed");

    std::istringstream words("a b");
    auto vocabulary = Vocabulary::Build(words, 1);
    std::istringstream corpus("a b");
    std::ostringstream broken;
    broken.setstate(std::ios::badbit);
    CHECK_THROWS_AS(EncodeCorpusToStream(corpus, vocabulary, broken, 1, options), IoError);
    CHECK_THROWS_AS(ResolvePreparationThreads(MaxPreparationThreads + 1), ConfigError);
    CHECK(ResolvePreparationThreads(0) >= 1);
    CHECK(ResolvePreparationThreads(0) <= 8);
}
