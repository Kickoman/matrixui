#pragma once

#include <iosfwd>
#include <span>
#include <string>

namespace Words {

struct MarkovGenerationReport;

std::string FormatMarkovText(std::span<const std::string> tokens);
void PrintMarkovReport(std::ostream& out, const MarkovGenerationReport& report);

}  // namespace Words
