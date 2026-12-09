#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string_view>

namespace Words {

enum class PreparationPhase {
    ProcessingText, FormingVocabulary, WritingVocabulary, FinalizingCorpus, OpeningCorpus, Complete,
};

struct PreparationProgress {
    PreparationPhase phase;
    std::uint64_t tokensProcessed = 0;
    std::optional<std::uint64_t> bytesProcessed;
    std::optional<std::uint64_t> inputBytes;

    std::optional<int> percent() const;
};

using PreparationCallback = std::function<void(const PreparationProgress&)>;

inline constexpr std::size_t MaxPreparationThreads = 256;

struct PreparationOptions {
    std::size_t threads = 1;
    std::optional<std::uint64_t> inputBytes;
    PreparationCallback onProgress;
};

std::string_view PreparationPhaseName(PreparationPhase phase);
std::size_t ResolvePreparationThreads(std::size_t threads);

// Called by the coordinator after consuming data in input order.
class PreparationReporter {
public:
    explicit PreparationReporter(const PreparationOptions& options);
    std::optional<std::uint64_t> position(std::istream& input) const;
    void processed(std::uint64_t tokens, std::optional<std::uint64_t> position, bool last = false);
    void phase(PreparationPhase phase) const;

private:
    const PreparationOptions& options;
    PreparationProgress progress;
    std::chrono::steady_clock::time_point lastUpdate{};
};

}  // namespace Words
