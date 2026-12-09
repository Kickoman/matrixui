#include "core/words/query/word_lookup.h"

#include "core/words/data/vocabulary.h"
#include "core/words/error.h"

#include <sstream>

namespace Words {

bool ParseQueryMorphology(std::string_view mode) {
    if (mode == "auto") {
        return false;
    }
    if (mode == "ru") {
        return true;
    }
    throw ConfigError("unknown query morphology: " + std::string(mode) + " (expected auto or ru)");
}

void RequireQueryMorphology(const Vocabulary& vocabulary, bool useRussianMorphology) {
    vocabulary.requireTextProfile();
    if (useRussianMorphology) {
        RequireRussianMorphology();
    }
}

ResolvedQueryWord ResolveQueryWord(const Vocabulary& vocabulary, const std::string& word,
                                   bool useRussianMorphology) {
    RequireQueryMorphology(vocabulary, useRussianMorphology);
    const auto profile = vocabulary.getTextProfile();
    const auto exact = vocabulary.getId(word);
    if (exact) {
        return {exact, std::nullopt};
    }
    if (profile == TextProfile::Raw && !useRussianMorphology) {
        return {std::nullopt, word};
    }

    std::istringstream input(word);
    TextTokenReader tokens(input, TextProfile::RussianSurface);
    std::string surface;
    std::string extra;
    if (!tokens.next(surface) || tokens.next(extra)) {
        if (profile == TextProfile::Raw) {
            return {std::nullopt, word};
        }
        return {};
    }
    if (const auto id = vocabulary.getId(surface)) {
        return {id, std::nullopt};
    }

    auto subwordToken = profile == TextProfile::Raw ? word : surface;
    if (profile == TextProfile::RussianLemma || useRussianMorphology) {
        auto lemma = RussianLemmaOrSurface(surface);
        if (const auto id = vocabulary.getId(lemma)) {
            return {id, std::nullopt};
        }
        if (profile == TextProfile::RussianLemma) {
            subwordToken = std::move(lemma);
        }
    }
    return {std::nullopt, std::move(subwordToken)};
}

}  // namespace Words
