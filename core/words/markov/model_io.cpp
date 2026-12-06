#include "core/words/markov/model.h"

#include "core/lib/write.h"
#include "core/words/error.h"

#include <algorithm>
#include <array>
#include <istream>
#include <limits>
#include <optional>
#include <ostream>
#include <utility>

namespace Words {

namespace {

constexpr std::array<char, 4> Magic{'W', 'M', 'R', 'K'};
constexpr std::uint32_t Version = 1;

template<typename T>
T ReadValue(std::istream& in) {
    T value{};
    ReadBinaryLE(in, value);
    if (!in) {
        throw IoError("Markov model is truncated");
    }
    return value;
}

std::string ReadToken(std::istream& in) {
    auto remaining = ReadValue<std::uint64_t>(in);
    std::string token;
    if (remaining == 0 || remaining > token.max_size()) {
        throw IoError("Invalid Markov token length");
    }
    // Grow only when bytes are present, including on non-seekable streams.
    std::array<char, 4096> buffer;
    while (remaining > 0) {
        const auto size = std::min<std::uint64_t>(remaining, buffer.size());
        if (!in.read(buffer.data(), static_cast<std::streamsize>(size))) {
            throw IoError("Markov model is truncated inside a token");
        }
        token.append(buffer.data(), static_cast<std::size_t>(size));
        remaining -= size;
    }
    return token;
}

std::optional<std::uint64_t> RemainingBytes(std::istream& in) {
    auto* buffer = in.rdbuf();
    const auto unavailable = std::streampos(-1);
    const auto start = buffer->pubseekoff(0, std::ios::cur, std::ios::in);
    if (start == unavailable) {
        return std::nullopt;
    }
    const auto end = buffer->pubseekoff(0, std::ios::end, std::ios::in);
    if (end == unavailable) {
        return std::nullopt;
    }
    if (buffer->pubseekpos(start, std::ios::in) == unavailable || end < start) {
        throw IoError("Cannot determine Markov model size");
    }
    return static_cast<std::uint64_t>(end - start);
}

TWordId ReadId(std::istream& in, const std::uint64_t tokenCount) {
    const auto id = ReadValue<TWordId>(in);
    if (id >= tokenCount) {
        throw IoError("Markov model contains an ID outside the token dictionary");
    }
    return id;
}

}  // namespace

void MarkovModel::Save(std::ostream& out, const MarkovModel& model) {
    out.write(Magic.data(), Magic.size());
    WriteBinaryLE(out, Version);
    WriteBinaryLE(out, static_cast<std::uint64_t>(model.order));
    WriteBinaryLE(out, static_cast<std::uint64_t>(model.tokens.size()));
    WriteBinaryLE(out, static_cast<std::uint64_t>(model.rowEnds.size()));

    for (const auto& token : model.tokens) {
        WriteBinaryLE(out, static_cast<std::uint64_t>(token.size()));
        out.write(token.data(), static_cast<std::streamsize>(token.size()));
        if (!out) {
            throw IoError("Failed while writing Markov model tokens");
        }
    }
    for (std::size_t row = 0; row < model.rowEnds.size(); ++row) {
        WriteBulkLE(out, model.contextAt(row));
        const auto continuations = model.continuationsAt(row);
        WriteBinaryLE(out, static_cast<std::uint64_t>(continuations.ids.size()));
        for (std::size_t i = 0; i < continuations.ids.size(); ++i) {
            WriteBinaryLE(out, continuations.ids[i]);
            WriteBinaryLE(out, continuations.count(i));
        }
        if (!out) {
            throw IoError("Failed while writing Markov model transitions");
        }
    }
    if (!out.flush()) {
        throw IoError("Failed while flushing the Markov model");
    }
}

MarkovModel MarkovModel::Load(std::istream& in) {
    std::array<char, Magic.size()> magic{};
    if (!in.read(magic.data(), magic.size()) || magic != Magic) {
        throw IoError("Not a Markov model file");
    }
    if (ReadValue<std::uint32_t>(in) != Version) {
        throw IoError("Unsupported Markov model version");
    }

    const auto order = ReadValue<std::uint64_t>(in);
    const auto tokenCount = ReadValue<std::uint64_t>(in);
    const auto rowCount = ReadValue<std::uint64_t>(in);
    MarkovModel model;
    if (order == 0 || rowCount == 0 || rowCount > model.contextIds.max_size() / order ||
        rowCount > model.rowEnds.max_size() || tokenCount == 0 ||
        tokenCount > std::numeric_limits<TWordId>::max() || tokenCount > model.tokens.max_size()) {
        throw IoError("Invalid Markov model dimensions");
    }
    model.order = static_cast<std::size_t>(order);

    constexpr std::uint64_t minTokenBytes = sizeof(std::uint64_t) + 1;
    constexpr std::uint64_t transitionBytes = sizeof(TWordId) + sizeof(std::uint64_t);
    const auto rowHeaderBytes = order * sizeof(TWordId) + sizeof(std::uint64_t);
    const auto available = RemainingBytes(in);
    if (available) {
        if (tokenCount > *available / minTokenBytes ||
            rowCount > (*available - tokenCount * minTokenBytes) / (rowHeaderBytes + transitionBytes)) {
            throw IoError("Markov model is truncated");
        }
        model.tokens.reserve(tokenCount);
        model.tokenIds.reserve(tokenCount);
    }

    for (std::uint64_t i = 0; i < tokenCount; ++i) {
        auto token = ReadToken(in);
        if (!model.tokenIds.emplace(token, static_cast<TWordId>(i)).second) {
            throw IoError("Duplicate token in the Markov model");
        }
        model.tokens.push_back(std::move(token));
    }
    const auto maxTransitions = std::min(model.nextIds.max_size(), model.cumulativeCounts.max_size());
    std::optional<std::uint64_t> edgeCount;
    if (const auto remaining = RemainingBytes(in)) {
        if (rowCount > *remaining / (rowHeaderBytes + transitionBytes)) {
            throw IoError("Markov model is truncated");
        }
        // The size of the v1 row headers is fixed. The rest are packed edges.
        const auto bytes = *remaining - rowCount * rowHeaderBytes;
        if (bytes % transitionBytes != 0) {
            throw IoError("Invalid Markov model size");
        }
        edgeCount = bytes / transitionBytes;
        if (*edgeCount > maxTransitions) {
            throw IoError("Invalid Markov transition count");
        }
        model.contextIds.reserve(rowCount * order);
        model.rowEnds.reserve(rowCount);
        model.nextIds.reserve(*edgeCount);
        model.cumulativeCounts.reserve(*edgeCount);
    }

    for (std::size_t row = 0; row < rowCount; ++row) {
        for (std::size_t j = 0; j < model.order; ++j) {
            model.contextIds.push_back(ReadId(in, tokenCount));
        }
        if (row != 0 && !std::ranges::lexicographical_compare(model.contextAt(row - 1), model.contextAt(row))) {
            throw IoError("Markov model contexts are not strictly ordered");
        }

        const auto transitionCount = ReadValue<std::uint64_t>(in);
        const auto limit = edgeCount.value_or(maxTransitions);
        if (transitionCount == 0 || transitionCount > tokenCount ||
            transitionCount > limit - model.nextIds.size()) {
            throw IoError("Invalid Markov transition count");
        }
        std::uint64_t total = 0;
        TWordId previous = 0;
        for (std::uint64_t j = 0; j < transitionCount; ++j) {
            const auto next = ReadId(in, tokenCount);
            const auto count = ReadValue<std::uint64_t>(in);
            if (j != 0 && previous >= next) {
                throw IoError("Markov model continuations are not strictly ordered");
            }
            if (count == 0 || count > std::numeric_limits<std::uint64_t>::max() - total) {
                throw IoError("Invalid Markov transition frequency");
            }
            previous = next;
            total += count;
            model.nextIds.push_back(next);
            model.cumulativeCounts.push_back(total);
        }
        model.rowEnds.push_back(model.nextIds.size());
    }
    if (in.peek() != std::char_traits<char>::eof() || !in.eof() || in.bad()) {
        throw IoError("Unexpected data after the Markov model");
    }
    return model;
}

}  // namespace Words
