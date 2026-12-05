#include "core/words/markov/tokenization.h"

#include "core/lib/text.h"

#include <algorithm>
#include <string_view>

namespace Words::MarkovDetail {

namespace {

bool IsDigit(const char ch) {
    return ch >= '0' && ch <= '9';
}

}  // namespace

Spacing GetPunctuationSpacing(const std::string_view token) {
    using namespace std::string_view_literals;
    constexpr std::string_view opening[] = {"«", "“", "(", "[", "{"};
    constexpr std::string_view closing[] = {
        ".", ",", "!", "?", ":", ";", "...", "…", "»", "”", ")", "]", "}",
    };

    if (std::ranges::find(opening, token) != std::end(opening)) {
        return Spacing::Opening;
    }
    if (std::ranges::find(closing, token) != std::end(closing)) {
        return Spacing::Closing;
    }
    if (token == "—"sv || token == "–"sv) {
        return Spacing::Dash;
    }
    return Spacing::Regular;
}

std::vector<std::string_view> SplitPunctuation(const std::string_view fragment) {
    const auto offsets = Text::Utf8CharacterOffsets(fragment);
    std::vector<std::string_view> tokens;
    std::size_t wordStart = 0;
    for (std::size_t i = 0; i + 1 < offsets.size(); ++i) {
        const auto start = offsets[i];
        auto end = offsets[i + 1];
        auto symbol = fragment.substr(start, end - start);
        if (GetPunctuationSpacing(symbol) == Spacing::Regular) {
            continue;
        }
        if ((symbol == "." || symbol == ",") && start > 0 && end < fragment.size()
            && IsDigit(fragment[start - 1]) && IsDigit(fragment[end])) {
            continue;
        }
        if (symbol == "." && fragment.substr(start).starts_with("...")) {
            i += 2;
            end = offsets[i + 1];
            symbol = fragment.substr(start, end - start);
        }
        if (wordStart < start) {
            tokens.push_back(fragment.substr(wordStart, start - wordStart));
        }
        tokens.push_back(symbol);
        wordStart = end;
    }
    if (wordStart < fragment.size()) {
        tokens.push_back(fragment.substr(wordStart));
    }
    return tokens;
}

}  // namespace Words::MarkovDetail
