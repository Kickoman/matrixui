#include "core/words/data/text_profile.h"

#include "core/words/error.h"
#include "core/words/markov/tokenization.h"

#include <algorithm>
#include <array>
#include <istream>

#ifdef MATRIXGUI_HAVE_RUS_MORPH
#include <rus.h>
#endif

namespace Words {
namespace {

std::uint16_t RussianLetter(std::string_view text, std::size_t offset) {
    if (text.size() - offset < 2) {
        return 0;
    }
    const auto first = static_cast<unsigned char>(text[offset]);
    const auto second = static_cast<unsigned char>(text[offset + 1]);
    if ((first != 0xd0 && first != 0xd1) || (second & 0xc0) != 0x80) {
        return 0;
    }
    const auto letter = ((first & 0x1f) << 6) | (second & 0x3f);
    return (letter >= 0x410 && letter <= 0x44f) || letter == 0x401 || letter == 0x451
        ? letter : 0;
}

std::string LowerRussian(std::string_view text) {
    std::string result(text);
    for (std::size_t i = 0; i < text.size(); ++i) {
        auto letter = RussianLetter(text, i);
        if (letter == 0) {
            continue;
        }
        if (letter >= 0x410 && letter <= 0x42f) {
            letter += 0x20;
        } else if (letter == 0x401) {
            letter = 0x451;
        }
        result[i] = static_cast<char>(0xc0 | (letter >> 6));
        result[++i] = static_cast<char>(0x80 | (letter & 0x3f));
    }
    return result;
}

#ifdef MATRIXGUI_HAVE_RUS_MORPH
bool IsDictionaryWord(std::string_view word) {
    // At most 48 characters fit into the upstream word buffer.
    if (word.empty() || word.size() > 96) {
        return false;
    }
    bool afterLetter = false;
    for (std::size_t i = 0; i < word.size();) {
        if (word[i] == '-' && afterLetter) {
            afterLetter = false;
            ++i;
        } else if (RussianLetter(word, i) != 0) {
            afterLetter = true;
            i += 2;
        } else {
            return false;
        }
    }
    return afterLetter;
}

IMlmaMb& RussianAnalyzer() {
    struct Analyzer {
        IMlmaMb* api;
        Analyzer() {
            void* handle = nullptr;
            if (mlmaruGetAPI(LIBMORPH_API_4_MAGIC ":utf-8", &handle) != 0 || !handle) {
                throw ConfigError("cannot initialize the Russian libmorph dictionary");
            }
            api = static_cast<IMlmaMb*>(handle);
        }
        ~Analyzer() { api->Detach(); }
    };
    static const Analyzer analyzer;
    return *analyzer.api;
}
#endif

void SplitRussianFragment(std::string_view fragment, std::vector<std::string_view>& tokens) {
    tokens.clear();
    // Split whitespace and quotes that the Markov punctuation rules don't handle.
    while (!fragment.empty()) {
        auto end = fragment.find_first_of("\"'");
        const auto nbsp = fragment.find("\xc2\xa0");
        if (nbsp < end) {
            end = nbsp;
        }
        for (const auto token : MarkovDetail::SplitPunctuation(fragment.substr(0, end))) {
            if (MarkovDetail::GetPunctuationSpacing(token) == MarkovDetail::Spacing::Regular) {
                tokens.push_back(token);
            }
        }
        if (end == std::string_view::npos) {
            break;
        }
        fragment.remove_prefix(end + (end == nbsp ? 2 : 1));
    }
}

}  // namespace

TextProfile ParseTextProfile(std::string_view name) {
    for (const auto profile : {TextProfile::Raw, TextProfile::RussianSurface, TextProfile::RussianLemma}) {
        if (name == TextProfileName(profile)) {
            return profile;
        }
    }
    throw ConfigError("unknown text profile: " + std::string(name));
}

std::string_view TextProfileName(TextProfile profile) {
    switch (profile) {
        case TextProfile::Raw: return "raw";
        case TextProfile::RussianSurface: return "ru-surface-v1";
        case TextProfile::RussianLemma: return "ru-lemma-v1";
    }
    throw ConfigError("unknown text profile");
}

std::uint64_t RussianDictionaryRevision() {
    return 0x90a5a1a95d0edf69ULL;
}

bool RussianMorphologyAvailable() {
#ifdef MATRIXGUI_HAVE_RUS_MORPH
    return true;
#else
    return false;
#endif
}

void RequireRussianMorphology() {
    if (!RussianMorphologyAvailable()) {
        throw ConfigError("Russian morphology requires a build with BUILD_RUS_MORPH=ON");
    }
}

std::vector<RussianAnalysis> AnalyzeRussian(std::string_view word) {
    RequireRussianMorphology();
#ifdef MATRIXGUI_HAVE_RUS_MORPH
    if (!IsDictionaryWord(word)) {
        return {};
    }
    std::array<SLemmInfoA, 128> candidates;
    std::array<char, 8192> forms;
    std::array<SGramInfo, 1024> grams;
    const auto count = RussianAnalyzer().Lemmatize(
        word.data(), word.size(), candidates.data(), candidates.size(),
        forms.data(), forms.size(), grams.data(), grams.size(), sfIgnoreCapitals);
    if (count < 0 && count != WORDBUFF_FAILED) {
        throw Error("Russian dictionary analysis failed for '" + std::string(word) + "'");
    }
    std::vector<RussianAnalysis> analyses;
    for (int i = 0; i < count; ++i) {
        const auto& candidate = candidates[i];
        RussianAnalysis analysis{candidate.nlexid, candidate.plemma, {}};
        for (unsigned j = 0; j < candidate.ngrams; ++j) {
            const auto& gram = candidate.pgrams[j];
            analysis.grammar.push_back({gram.wdInfo, gram.idForm, gram.grInfo, gram.bFlags});
        }
        analyses.push_back(std::move(analysis));
    }
    return analyses;
#else
    (void)word;
    return {};
#endif
}

std::string RussianLemmaOrSurface(const std::string& surface) {
    const auto analyses = AnalyzeRussian(surface);
    if (!analyses.empty() && std::ranges::all_of(analyses, [&](const auto& analysis) {
        return analysis.lexemeId == analyses.front().lexemeId;
    })) {
        return LowerRussian(analyses.front().lemma);
    }
    return surface;
}

TextFragmentTokenizer::TextFragmentTokenizer(TextProfile profile, std::size_t cacheLimit)
    : profile(profile), cacheLimit(cacheLimit) {
    if (profile == TextProfile::RussianLemma) {
        RequireRussianMorphology();
    }
}

void TextFragmentTokenizer::reset(std::string_view fragment, bool firstFragment) {
    nextToken = 0;
    if (profile == TextProfile::Raw) {
        tokens.assign(1, fragment);
        return;
    }
    if (firstFragment && fragment.starts_with("\xef\xbb\xbf")) {
        fragment.remove_prefix(3);
    }
    SplitRussianFragment(fragment, tokens);
}

bool TextFragmentTokenizer::next(std::string& word) {
    if (nextToken == tokens.size()) {
        return false;
    }
    const auto token = tokens[nextToken++];
    word = profile == TextProfile::Raw ? std::string(token) : LowerRussian(token);
    if (profile == TextProfile::RussianLemma && word.size() <= 96) {
        if (const auto known = lemmas.find(word); known != lemmas.end()) {
            word = known->second;
        } else {
            auto lemma = RussianLemmaOrSurface(word);
            if (lemmas.size() < cacheLimit) {
                lemmas.emplace(word, lemma);
            }
            word = std::move(lemma);
        }
    }
    return true;
}

TextTokenReader::TextTokenReader(std::istream& input, TextProfile profile)
    : input(input), profile(profile), tokenizer(profile) {}

bool TextTokenReader::next(std::string& word) {
    if (profile == TextProfile::Raw) {
        return static_cast<bool>(input >> word);
    }
    while (!tokenizer.next(word)) {
        if (!(input >> fragment)) {
            if (input.bad() || !input.eof()) {
                throw IoError("Failed while reading the text corpus");
            }
            return false;
        }
        tokenizer.reset(fragment, firstFragment);
        firstFragment = false;
    }
    return true;
}

}  // namespace Words
