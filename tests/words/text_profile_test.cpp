#include <doctest/doctest.h>

#include "core/words/data/corpus.h"
#include "core/words/data/inspect.h"
#include "core/words/data/vocabulary.h"
#include "core/words/error.h"
#include "core/words/query/queries.h"
#include "core/words/query/word_lookup.h"

#include <sstream>

using namespace Words;

TEST_CASE("Russian surface preparation handles UTF-8 punctuation and keeps the original word forms") {
    const std::string source = "\xef\xbb\xbf«МАШИНАМИ»,\"ЁЛКИ\"\xc2\xa0ПО-РУССКИ — Cloud 3,14.";
    std::istringstream dump(source);
    auto vocabulary = Vocabulary::Build(dump, 1, 0, nullptr, TextProfile::RussianSurface);
    CHECK(vocabulary.getSize() == 5);
    for (const auto* word : {"машинами", "ёлки", "по-русски", "Cloud", "3,14"}) {
        CHECK(vocabulary.getId(word).has_value());
    }

    std::stringstream file;
    Vocabulary::Save(file, vocabulary);
    auto loaded = Vocabulary::Load(file);
    CHECK(loaded.getTextProfile() == TextProfile::RussianSurface);
    CHECK(ResolveQueryWord(loaded, "«МАШИНАМИ»").id == loaded.getId("машинами"));
    CHECK_FALSE(ResolveQueryWord(loaded, "ёлки Cloud").subwordToken.has_value());

    std::istringstream raw("«МАШИНАМИ»");
    auto legacy = Vocabulary::Build(raw, 1, 0);
    std::stringstream legacyFile;
    Vocabulary::Save(legacyFile, legacy);
    auto legacyLoaded = Vocabulary::Load(legacyFile);
    CHECK(legacyLoaded.getTextProfile() == TextProfile::Raw);
    CHECK(legacyLoaded.getId("«МАШИНАМИ»").has_value());
    CHECK_FALSE(ResolveQueryWord(legacyLoaded, "машинами").id.has_value());
}

TEST_CASE("Russian lemmas aggregate counts before pruning and agree across corpus encoders") {
    if (!RussianMorphologyAvailable()) {
        std::istringstream dump("машинами");
        CHECK_THROWS_AS(Vocabulary::Build(dump, 1, 0, nullptr, TextProfile::RussianLemma), ConfigError);
        CHECK_THROWS_AS(AnalyzeRussian("машинами"), ConfigError);
        return;
    }

    const std::string source = "МАШИНАМИ, Машиной машина стали стали замку замку "
                               "ёлками ёлками квантотостерами квантотостерами";
    std::istringstream dump(source);
    const auto vocabulary = Vocabulary::Build(dump, 2, 0, nullptr, TextProfile::RussianLemma);
    REQUIRE(vocabulary.getId("машина"));
    CHECK(vocabulary.getCount(*vocabulary.getId("машина")) == 3);
    CHECK(vocabulary.getSize() == 5);
    CHECK(vocabulary.getId("елка").has_value());
    CHECK(vocabulary.getId("квантотостерами").has_value());
    CHECK(vocabulary.getId("замку").has_value());
    CHECK_FALSE(vocabulary.getId("сталь").has_value());
    CHECK_FALSE(vocabulary.getId("стать").has_value());
    REQUIRE(AnalyzeRussian("стали").size() == 2);
    std::string longRussian;
    for (int i = 0; i < 100; ++i) {
        longRussian += "я";
    }
    CHECK(AnalyzeRussian(longRussian).empty());
    std::istringstream longInput(longRussian);
    TextTokenReader longTokens(longInput, TextProfile::RussianLemma);
    std::string longToken;
    CHECK(longTokens.next(longToken));
    CHECK(longToken == longRussian);

    std::stringstream file;
    Vocabulary::Save(file, vocabulary);
    auto loaded = Vocabulary::Load(file);
    CHECK(loaded.getTextProfile() == TextProfile::RussianLemma);
    std::istringstream loadedInput(source);
    const auto corpus = EncodeCorpus(loadedInput, loaded);
    REQUIRE(corpus.size() == vocabulary.getKeptTokens());
    CHECK(corpus.front() == *vocabulary.getId("машина"));
    std::istringstream streamedInput(source);
    std::stringstream streamed;
    CHECK(EncodeCorpusToStream(streamedInput, loaded, streamed, 2) == corpus.size());
    CHECK(LoadCorpus(streamed) == corpus);
    std::istringstream inspectInput(source);
    CHECK(InspectDump(inspectInput, 5, TextProfile::RussianLemma).uniqueWords == loaded.getSize());

    auto changedRevision = file.str();
    changedRevision[16] ^= 1;
    std::istringstream mismatchedFile(changedRevision);
    auto mismatched = Vocabulary::Load(mismatchedFile);
    CHECK_THROWS_AS(ResolveQueryWord(mismatched, "машина"), ConfigError);
    CHECK_THROWS_AS(EncodeCorpus(loadedInput, mismatched), ConfigError);
}

TEST_CASE("Russian lookup uses exact matches first and then an unambiguous in-vocabulary lemma") {
    if (!RussianMorphologyAvailable()) {
        return;
    }
    std::istringstream dump("машина машиной сталь");
    const auto vocabulary = Vocabulary::Build(dump, 1, 0);
    CHECK_FALSE(ResolveQueryWord(vocabulary, "машинами").id.has_value());
    CHECK(ResolveQueryWord(vocabulary, "машинами", true).id == vocabulary.getId("машина"));
    CHECK(ResolveQueryWord(vocabulary, "машиной", true).id == vocabulary.getId("машиной"));
    CHECK_FALSE(ResolveQueryWord(vocabulary, "стали", true).id.has_value());

    Embeddings vectors(vocabulary.getSize(), 2);
    vectors.initializeZero();
    const EmbeddingIndex index(std::move(vectors));
    CHECK(QueryNeighbours(vocabulary, index, "машинами", 1, true).id == *vocabulary.getId("машина"));
    CHECK(QueryExpression(vocabulary, index, "машинами + сталь", 1, true).status.ok);
    CHECK(QueryAnalogy(vocabulary, index, "сталь", "машинами", "машиной", 1, true).status.ok);
    CHECK(QueryOddOneOut(vocabulary, index, "машинами машиной сталь", true).status.ok);
    CHECK(QueryAxis(vocabulary, index, "машинами", "сталь машиной", 0, 1, true).status.ok);

    std::istringstream lemmaDump("сталь");
    const auto lemmaVocabulary = Vocabulary::Build(lemmaDump, 1, 0, nullptr, TextProfile::RussianLemma);
    const auto oov = ResolveQueryWord(lemmaVocabulary, "машинами");
    CHECK_FALSE(oov.id.has_value());
    CHECK(oov.subwordToken.value_or("") == "машина");
}
