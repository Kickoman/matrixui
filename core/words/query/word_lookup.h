#pragma once

#include "core/words/data/types.h"

#include <optional>
#include <string>
#include <string_view>

namespace Words {

class Vocabulary;

bool ParseQueryMorphology(std::string_view mode);
void RequireQueryMorphology(const Vocabulary& vocabulary, bool useRussianMorphology);

struct ResolvedQueryWord {
    std::optional<TWordId> id;
    std::optional<std::string> subwordToken;
};

ResolvedQueryWord ResolveQueryWord(const Vocabulary& vocabulary, const std::string& word,
                                   bool useRussianMorphology = false);

}  // namespace Words
