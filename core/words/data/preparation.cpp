#include "core/words/data/preparation.h"

#include "core/words/error.h"

#include <algorithm>
#include <istream>
#include <thread>

namespace Words {

std::optional<int> PreparationProgress::percent() const {
    if (phase != PreparationPhase::ProcessingText || !inputBytes || !bytesProcessed) {
        return std::nullopt;
    }
    if (*bytesProcessed >= *inputBytes) {
        return 100;
    }
    return static_cast<int>(100.0 * *bytesProcessed / *inputBytes);
}

std::string_view PreparationPhaseName(PreparationPhase phase) {
    switch (phase) {
        case PreparationPhase::ProcessingText: return "Processing text";
        case PreparationPhase::FormingVocabulary: return "Forming vocabulary";
        case PreparationPhase::WritingVocabulary: return "Writing vocabulary";
        case PreparationPhase::FinalizingCorpus: return "Finalizing corpus";
        case PreparationPhase::OpeningCorpus: return "Opening corpus";
        case PreparationPhase::Complete: return "Complete";
    }
    return {};
}

std::size_t ResolvePreparationThreads(std::size_t threads) {
    if (threads > MaxPreparationThreads) {
        throw ConfigError("preparation threads must be between 0 and 256");
    }
    return threads == 0 ? std::clamp(std::thread::hardware_concurrency(), 1u, 8u) : threads;
}

PreparationReporter::PreparationReporter(const PreparationOptions& options)
    : options(options), progress{PreparationPhase::ProcessingText, 0, std::nullopt, options.inputBytes} {}

std::optional<std::uint64_t> PreparationReporter::position(std::istream& input) const {
    auto* buffer = input.rdbuf();
    if (!options.onProgress || !options.inputBytes || !buffer || input.bad()) {
        return std::nullopt;
    }
    // Query the buffer so probing a non-seekable input leaves the stream state alone.
    const std::streamoff offset = buffer->pubseekoff(0, std::ios::cur, std::ios::in);
    if (offset >= 0) {
        return std::min(static_cast<std::uint64_t>(offset), *options.inputBytes);
    }
    return std::nullopt;
}

void PreparationReporter::processed(std::uint64_t tokens, std::optional<std::uint64_t> position,
                                    bool last) {
    if (!options.onProgress) {
        return;
    }
    progress.tokensProcessed = tokens;
    if (position) {
        progress.bytesProcessed = std::max(*position, progress.bytesProcessed.value_or(0));
    }
    if (last && progress.bytesProcessed && progress.inputBytes) {
        progress.bytesProcessed = progress.inputBytes;
    }
    const auto now = std::chrono::steady_clock::now();
    if (last || now - lastUpdate >= std::chrono::milliseconds(250)) {
        lastUpdate = now;
        options.onProgress(progress);
    }
}

void PreparationReporter::phase(PreparationPhase phase) const {
    if (options.onProgress) {
        auto event = progress;
        event.phase = phase;
        options.onProgress(event);
    }
}

}  // namespace Words
