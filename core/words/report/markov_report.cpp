#include "core/words/report/markov_report.h"

#include "core/words/markov/model.h"
#include "core/words/markov/tokenization.h"

#include <iomanip>
#include <ostream>

namespace Words {

std::string FormatMarkovText(const std::span<const std::string> tokens) {
    using MarkovDetail::Spacing;
    std::string result;
    auto previous = Spacing::Regular;
    for (const auto& token : tokens) {
        const auto current = MarkovDetail::GetPunctuationSpacing(token);
        if (!result.empty() && previous != Spacing::Opening && current != Spacing::Closing) {
            result += ' ';
        }
        result += token;
        previous = current;
    }
    return result;
}

void PrintMarkovReport(std::ostream& out, const MarkovGenerationReport& report) {
    if (!report.status.ok) {
        out << report.status.message << '\n';
        return;
    }
    out << FormatMarkovText(report.tokens) << '\n';
    for (const auto& step : report.steps) {
        out << "  [";
        const char* separator = "";
        for (const auto& token : step.context) {
            out << separator << std::quoted(token);
            separator = ", ";
        }
        out << "] -> " << std::quoted(step.selected) << " (";
        separator = "";
        for (const auto& candidate : step.candidates) {
            out << separator << std::quoted(candidate.token) << ": " << candidate.count;
            separator = ", ";
        }
        out << ")\n";
    }
    if (report.stopReason == MarkovStopReason::NoContinuation) {
        out << "  stopped: no continuation\n";
    }
}

}  // namespace Words
