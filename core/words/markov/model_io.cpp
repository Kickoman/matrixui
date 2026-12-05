#include "core/words/markov/model.h"

#include "core/lib/write.h"
#include "core/words/error.h"

#include <algorithm>
#include <array>
#include <istream>
#include <limits>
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
    WriteBinaryLE(out, static_cast<std::uint64_t>(model.rows.size()));

    for (const auto& token : model.tokens) {
        WriteBinaryLE(out, static_cast<std::uint64_t>(token.size()));
        out.write(token.data(), static_cast<std::streamsize>(token.size()));
        if (!out) {
            throw IoError("Failed while writing Markov model tokens");
        }
    }
    for (const auto& row : model.rows) {
        WriteBulkLE(out, row.context);
        WriteBinaryLE(out, static_cast<std::uint64_t>(row.transitions.size()));
        for (const auto& transition : row.transitions) {
            WriteBinaryLE(out, transition.next);
            WriteBinaryLE(out, transition.count);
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
    if (order == 0 || order > std::vector<TWordId>{}.max_size() ||
        tokenCount == 0 || tokenCount > std::numeric_limits<TWordId>::max() ||
        tokenCount > model.tokens.max_size() ||
        rowCount == 0 || rowCount > model.rows.max_size()) {
        throw IoError("Invalid Markov model dimensions");
    }
    model.order = static_cast<std::size_t>(order);

    for (std::uint64_t i = 0; i < tokenCount; ++i) {
        auto token = ReadToken(in);
        if (!model.tokenIds.emplace(token, static_cast<TWordId>(i)).second) {
            throw IoError("Duplicate token in the Markov model");
        }
        model.tokens.push_back(std::move(token));
    }
    for (std::uint64_t i = 0; i < rowCount; ++i) {
        Row row;
        for (std::size_t j = 0; j < model.order; ++j) {
            row.context.push_back(ReadId(in, tokenCount));
        }
        if (!model.rows.empty() && model.rows.back().context >= row.context) {
            throw IoError("Markov model contexts are not strictly ordered");
        }

        const auto transitionCount = ReadValue<std::uint64_t>(in);
        if (transitionCount == 0 || transitionCount > tokenCount ||
            transitionCount > row.transitions.max_size()) {
            throw IoError("Invalid Markov transition count");
        }
        for (std::uint64_t j = 0; j < transitionCount; ++j) {
            const auto next = ReadId(in, tokenCount);
            const auto count = ReadValue<std::uint64_t>(in);
            if (!row.transitions.empty() && row.transitions.back().next >= next) {
                throw IoError("Markov model continuations are not strictly ordered");
            }
            if (count == 0 || count > std::numeric_limits<std::uint64_t>::max() - row.total) {
                throw IoError("Invalid Markov transition frequency");
            }
            row.transitions.push_back({next, count});
            row.total += count;
        }
        model.rows.push_back(std::move(row));
    }
    if (in.peek() != std::char_traits<char>::eof() || !in.eof() || in.bad()) {
        throw IoError("Unexpected data after the Markov model");
    }
    return model;
}

}  // namespace Words
