#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Words {

enum class TextProfile : std::uint32_t { Raw = 0, RussianSurface = 1, RussianLemma = 2 };

TextProfile ParseTextProfile(std::string_view name);
std::string_view TextProfileName(TextProfile profile);
std::uint64_t RussianDictionaryRevision();
bool RussianMorphologyAvailable();
void RequireRussianMorphology();

struct RussianGrammar {
    std::uint16_t wordInfo;
    std::uint8_t formId;
    std::uint16_t grammar;
    std::uint8_t flags;
};

struct RussianAnalysis {
    std::uint32_t lexemeId;
    std::string lemma;
    std::vector<RussianGrammar> grammar;
};

std::vector<RussianAnalysis> AnalyzeRussian(std::string_view word);
std::string RussianLemmaOrSurface(const std::string& surface);

class TextTokenReader {
public:
    TextTokenReader(std::istream& input, TextProfile profile);
    TextTokenReader(const TextTokenReader&) = delete;
    TextTokenReader& operator=(const TextTokenReader&) = delete;
    bool next(std::string& word);

private:
    std::istream& input;
    TextProfile profile;
    std::string fragment;
    std::vector<std::string_view> tokens;
    std::size_t nextToken{0};
    std::unordered_map<std::string, std::string> lemmas;
    bool firstFragment{true};
};

}  // namespace Words
