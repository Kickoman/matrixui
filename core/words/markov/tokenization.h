#pragma once

#include <string_view>
#include <vector>

namespace Words::MarkovDetail {

enum class Spacing { Regular, Opening, Closing, Dash };

Spacing GetPunctuationSpacing(std::string_view token);

// Each returned view points into the supplied whitespace-delimited fragment.
std::vector<std::string_view> SplitPunctuation(std::string_view fragment);

}  // namespace Words::MarkovDetail
