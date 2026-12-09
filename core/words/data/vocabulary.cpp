#include "core/words/error.h"
#include "core/words/data/vocabulary.h"
#include "core/words/data/prepare_text.h"
#include "core/lib/write.h"

#include <istream>
#include <ostream>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace Words {
namespace {

constexpr std::uint64_t ProfiledVocabularyMagic = 0x434f56495558544dULL;
constexpr std::uint32_t ProfiledVocabularyVersion = 1;

}  // namespace

Vocabulary Vocabulary::Build(std::istream &dump, const std::size_t minCount,
                             const std::size_t pruneThreshold, VocabularyBuildStats* stats,
                             TextProfile profile) {
    return Build(dump, minCount, pruneThreshold, stats, profile, {});
}

Vocabulary Vocabulary::Build(std::istream& dump, std::size_t minCount,
                             std::size_t pruneThreshold, VocabularyBuildStats* stats,
                             TextProfile profile, const PreparationOptions& options) {
    using Frequencies = std::unordered_map<std::string, std::size_t>;
    const auto threads = ResolvePreparationThreads(options.threads);
    PreparationReporter reporter(options);
    Frequencies frequencies;
    frequencies.reserve(1 << 20);

    std::size_t rawTokens = 0;
    std::size_t minReduce = 1;
    std::size_t pruneRuns = 0;
    const auto count = [&](const std::string& word) {
        ++frequencies[word];
        ++rawTokens;
        if (pruneThreshold > 0 && frequencies.size() > pruneThreshold) {
            std::erase_if(frequencies, [minReduce](const auto& entry) {
                return entry.second <= minReduce;
            });
            ++minReduce;
            ++pruneRuns;
        }
    };

    if (threads == 1) {
        PreparationDetail::ScanText(dump, profile, reporter, bool(options.onProgress), count);
    } else if (pruneThreshold == 0) {
        PreparationDetail::ProcessTextBlocks<Frequencies>(dump, profile, threads, reporter,
            [](auto& block, auto& word) { ++block[std::move(word)]; },
            [&](const auto& block) {
                for (const auto& [word, occurrences] : block) {
                    frequencies[word] += occurrences;
                    rawTokens += occurrences;
                }
            });
    } else {
        PreparationDetail::ProcessTextBlocks<std::vector<std::string>>(dump, profile, threads, reporter,
            [](auto& block, auto& word) { block.push_back(std::move(word)); },
            [&](const auto& block) {
                for (const auto& word : block) {
                    count(word);
                }
            });
    }
    reporter.phase(PreparationPhase::FormingVocabulary);

    if (stats != nullptr) {
        stats->pruneRuns = pruneRuns;
        stats->finalMinReduce = pruneRuns > 0 ? minReduce - 1 : 0;
    }

    struct WordInfo {
        std::string word;
        std::size_t occurrences;
    };
    std::vector<WordInfo> kept;
    kept.reserve(frequencies.size());
    for (auto& [word, count] : frequencies) {
        if (count >= minCount) {
            kept.emplace_back(std::move(word), count);
        }
    }

    std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
        return a.occurrences != b.occurrences ? a.occurrences > b.occurrences : a.word < b.word;
    });

    if (kept.size() > std::numeric_limits<TWordId>::max()) {
        throw VocabularyError("vocabulary too large for TWordId");
    }

    Vocabulary vocabulary;
    vocabulary.id2word.reserve(kept.size());
    vocabulary.counts.reserve(kept.size());
    vocabulary.word2id.reserve(kept.size());

    for (TWordId i = 0; i < kept.size(); ++i) {
        auto& info = kept[i];
        vocabulary.word2id.emplace(info.word, i);
        vocabulary.id2word.push_back(std::move(info.word));
        vocabulary.counts.push_back(info.occurrences);
        vocabulary.keptTokens += info.occurrences;
    }
    vocabulary.rawTokens = rawTokens;
    vocabulary.textProfile = profile;
    if (profile == TextProfile::RussianLemma) {
        vocabulary.dictionaryRevision = RussianDictionaryRevision();
    }
    return vocabulary;
}

std::optional<TWordId> Vocabulary::getId(const std::string& word) const {
    const auto it = word2id.find(word);
    if (it == word2id.end()) {
        return std::nullopt;
    }
    return it->second;
}

double Vocabulary::getFrequency(const TWordId id) const {
    return 1. * counts[id] / keptTokens;
}

void Vocabulary::requireTextProfile() const {
    if (textProfile == TextProfile::RussianLemma) {
        RequireRussianMorphology();
        if (dictionaryRevision != RussianDictionaryRevision()) {
            throw ConfigError("Russian dictionary revision differs from the vocabulary; "
                              "rebuild the vocabulary and model, or use the matching MatrixUI build");
        }
    }
}

Vocabulary Vocabulary::Load(std::istream &in) {
    std::uint64_t size = 0;
    std::size_t raw = 0;
    std::size_t kept = 0;

    Vocabulary vocabulary;
    ReadBinaryLE(in, size);
    if (size == ProfiledVocabularyMagic) {
        std::uint32_t version = 0;
        std::uint32_t profile = 0;
        ReadBinaryLE(in, version);
        ReadBinaryLE(in, profile);
        ReadBinaryLE(in, vocabulary.dictionaryRevision);
        ReadBinaryLE(in, size);
        if (!in) {
            throw IoError("Profiled vocabulary header is truncated");
        }
        if (version != ProfiledVocabularyVersion) {
            throw IoError("Unsupported vocabulary version");
        }
        vocabulary.textProfile = static_cast<TextProfile>(profile);
        if (vocabulary.textProfile != TextProfile::RussianSurface
            && vocabulary.textProfile != TextProfile::RussianLemma) {
            throw IoError("Unsupported vocabulary text profile");
        }
    }
    ReadBinaryLE(in, raw);
    ReadBinaryLE(in, kept);

    if (!in) {
        throw IoError("Not a vocabulary file (header is truncated)");
    }
    if (size == 0) {
        throw VocabularyError("Vocabulary file contains no words");
    }
    if (size > std::numeric_limits<TWordId>::max()) {
        throw VocabularyError("vocabulary too large for TWordId");
    }

    vocabulary.rawTokens = raw;
    vocabulary.keptTokens = kept;
    vocabulary.id2word.reserve(size);
    vocabulary.counts.reserve(size);
    vocabulary.word2id.reserve(size);

    for (TWordId i = 0; i < size; ++i) {
        std::size_t length = 0;
        ReadBinaryLE(in, length);
        std::string word(length, '\0');
        in.read(word.data(), length);
        std::size_t count = 0;
        ReadBinaryLE(in, count);

        if (!in) {
            throw IoError("Vocabulary file is truncated");
        }

        vocabulary.word2id.emplace(word, i);
        vocabulary.id2word.emplace_back(std::move(word));
        vocabulary.counts.push_back(count);
    }
    return vocabulary;
}

void Vocabulary::Save(std::ostream &out, const Vocabulary &vocabulary) {
    if (vocabulary.textProfile != TextProfile::Raw) {
        WriteBinaryLE(out, ProfiledVocabularyMagic);
        WriteBinaryLE(out, ProfiledVocabularyVersion);
        WriteBinaryLE(out, static_cast<std::uint32_t>(vocabulary.textProfile));
        WriteBinaryLE(out, vocabulary.dictionaryRevision);
    }
    WriteBinaryLE(out, static_cast<std::uint64_t>(vocabulary.getSize()));
    WriteBinaryLE(out, vocabulary.rawTokens);
    WriteBinaryLE(out, vocabulary.keptTokens);
    for (TWordId i = 0; i < vocabulary.getSize(); ++i) {
        WriteBinaryLE(out, vocabulary.id2word[i].size());
        out.write(vocabulary.id2word[i].data(), vocabulary.id2word[i].size());
        WriteBinaryLE(out, vocabulary.counts[i]);
    }

    out.flush();
    if (!out) {
        throw IoError("Failed while writing the vocabulary");
    }
}

}
