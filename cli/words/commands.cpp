#include "cli/words/commands.h"

#include "core/lib/file_stream.h"
#include "core/lib/staged_output.h"
#include "core/lib/random.h"

#include "core/words/error.h"

#include "core/words/data/corpus.h"
#include "core/words/data/embeddings.h"
#include "core/words/data/subwords.h"
#include "core/words/markov/model.h"
#include "core/words/query/evaluate.h"
#include "core/words/query/queries.h"
#include "core/words/query/word_lookup.h"
#include "core/words/report/evaluate_report.h"
#include "core/words/report/inspect_report.h"
#include "core/words/report/markov_report.h"
#include "core/words/report/query_report.h"
#include "core/words/query/similarity.h"
#include "core/words/data/inspect.h"
#include "core/words/train/trainer.h"
#include "core/words/data/vocabulary.h"

#include <algorithm>
#include <exception>
#include <memory>
#include <ostream>
#include <random>
#include <sstream>

namespace WordsCli {

namespace {

void PrintVocabularyInfo(std::ostream& out, const Words::Vocabulary& vocabulary) {
    out << "Size: " << vocabulary.getSize() << std::endl;
    if (vocabulary.getTextProfile() != Words::TextProfile::Raw) {
        out << "Text profile: " << Words::TextProfileName(vocabulary.getTextProfile()) << '\n';
    }
    out << "First 10 ids:" << std::endl;
    for (Words::TWordId id = 0; id < std::min<Words::TWordId>(10, vocabulary.getSize()); ++id) {
        out << "  - " << vocabulary.getWord(id) << std::endl;
    }
}

void PrintCorpusInfo(std::ostream& out, const Words::Corpus& corpus) {
    out << "Corpus size: " << corpus.size() << std::endl;
    out << "First 10 tokens: ";
    for (std::size_t i = 0; i < std::min<std::size_t>(10, corpus.size()); ++i) {
        out << corpus[i] << " ";
    }
    out << std::endl;
}

Words::CorpusStorage ParseCorpusStorage(const std::string& name) {
    if (name == "auto") {
        return Words::CorpusStorage::Auto;
    }
    if (name == "mmap") {
        return Words::CorpusStorage::Mapped;
    }
    if (name == "load") {
        return Words::CorpusStorage::Loaded;
    }
    throw Words::ConfigError("unknown corpus storage -- expected auto, mmap or load: " + name);
}

Words::Vocabulary ReadVocabulary(const std::filesystem::path& path) {
    return Io::ReadFile(path, [](std::istream& in) { return Words::Vocabulary::Load(in); },
                        std::ios::binary);
}

Words::EmbeddingIndex ReadEmbeddings(const std::filesystem::path& path) {
    return Io::ReadFile(path, [](std::istream& in) { return Words::EmbeddingIndex::Load(in); },
                        std::ios::binary);
}

Words::SubwordVectors ReadSubwords(const std::filesystem::path& path) {
    return Io::ReadFile(path, [](std::istream& in) { return Words::SubwordVectors::Load(in); },
                        std::ios::binary);
}

void RequireMatchingVocabulary(
    const Words::EmbeddingIndex& index, const Words::Vocabulary& vocabulary) {
    if (index.getWords() != vocabulary.getSize()) {
        throw Words::IoError(
            "embeddings hold " + std::to_string(index.getWords())
            + " rows but the vocabulary has " + std::to_string(vocabulary.getSize()) + " words");
    }
}

}  // namespace

namespace {

void RunInspect(std::ostream& out, const InspectOptions& options) {
    const auto statistics = Io::ReadFile(options.input, [&](std::istream& in) {
        return Words::InspectDump(in, options.topN, Words::ParseTextProfile(options.textProfile));
    });
    Words::PrintCorpusStatistics(out, options.input.string(), statistics);
}

Words::PreparationOptions MakePreparationOptions(
    const std::filesystem::path& input, std::size_t threads, bool progress, std::ostream& err
) {
    Words::PreparationOptions options;
    options.threads = threads;
    if (progress) {
        options.inputBytes = Io::RegularFileSize(input);
        options.onProgress = [&err](const Words::PreparationProgress& event) {
            err << Words::PreparationPhaseName(event.phase);
            if (const auto percent = event.percent()) {
                err << ' ' << *percent << '%';
            } else if (event.phase == Words::PreparationPhase::ProcessingText) {
                err << " (" << event.tokensProcessed << " tokens)";
            }
            err << '\n';
        };
    }
    return options;
}

void RunBuildVocabulary(std::ostream& out, std::ostream& err, const BuildVocabularyOptions& options) {
    const auto preparation = MakePreparationOptions(options.input, options.threads, options.progress, err);
    const Io::StagedOutput staged(options.output, {options.input});
    Words::VocabularyBuildStats stats;
    const auto vocabulary = Io::ReadFile(options.input, [&](std::istream& in) {
        return Words::Vocabulary::Build(in, options.minCount, options.pruneThreshold, &stats,
                                        Words::ParseTextProfile(options.textProfile), preparation);
    });
    const Words::PreparationReporter reporter(preparation);
    reporter.phase(Words::PreparationPhase::WritingVocabulary);
    Io::WriteClosedFile(staged.path(), [&](std::ostream& file) {
        Words::Vocabulary::Save(file, vocabulary);
    }, std::ios::binary);
    staged.publish();

    PrintVocabularyInfo(out, vocabulary);
    if (stats.pruneRuns > 0) {
        out << "Pruned " << stats.pruneRuns << " times (final min-reduce "
            << stats.finalMinReduce << ")" << std::endl;
    }
    reporter.phase(Words::PreparationPhase::Complete);
}

void RunLoadVocabulary(std::ostream& out, const LoadVocabularyOptions& options) {
    PrintVocabularyInfo(out, ReadVocabulary(options.input));
}

void RunBuildCorpus(std::ostream& out, std::ostream& err, const BuildCorpusOptions& options) {
    const auto preparation = MakePreparationOptions(options.input, options.threads, options.progress, err);
    const auto vocabulary = ReadVocabulary(options.vocabulary);
    vocabulary.requireTextProfile();
    const Io::StagedOutput staged(options.output, {options.input, options.vocabulary});
    Io::WriteClosedFile(staged.path(), [&](std::ostream& file) {
        Io::ReadFile(options.input, [&](std::istream& in) {
            Words::EncodeCorpusToStream(in, vocabulary, file, Words::DefaultCorpusBufferTokens, preparation);
        });
    }, std::ios::binary);
    const Words::PreparationReporter reporter(preparation);
    reporter.phase(Words::PreparationPhase::OpeningCorpus);
    const auto corpus = Words::Corpus::Open(staged.path());
    staged.publish();
    PrintCorpusInfo(out, corpus);
    reporter.phase(Words::PreparationPhase::Complete);
}

void RunLoadCorpus(std::ostream& out, const LoadCorpusOptions& options) {
    PrintCorpusInfo(out, Words::Corpus::Open(options.input));
}

void RunTrain(std::ostream& out, const TrainOptions& options) {
    const auto requested = ParseCorpusStorage(options.corpusStorage);
    auto vocabulary = std::make_shared<const Words::Vocabulary>(ReadVocabulary(options.vocabulary));
    auto corpus = std::make_shared<const Words::Corpus>(
        Words::Corpus::Open(options.corpus, requested));

    out << "corpus storage: " << Words::CorpusStorageName(corpus->getStorage()) << '\n';
    if (requested == Words::CorpusStorage::Mapped &&
        corpus->getStorage() == Words::CorpusStorage::Loaded) {
        out << "mmap is not supported here -- fell back to loading the corpus\n";
    }

    Words::Trainer trainer;
    trainer.setVocabulary(vocabulary);
    trainer.setCorpus(corpus);
    trainer.setModelConfig(options.config.model);
    trainer.setSamplingConfig(options.config.sampling);
    trainer.setOutputStream(&out);

    const auto& model = options.config.model;
    const std::size_t rows = 2 * vocabulary->getSize() + model.buckets;

    out << "vocab " << vocabulary->getSize()
        << ", corpus " << corpus->size()
        << ", model "
        << rows * model.dim * sizeof(Words::TFloat) / (1024 * 1024)
        << " MB\n";
    if (model.buckets > 0) {
        out << "subwords: n " << model.minN << ".." << model.maxN
            << ", " << model.buckets << " buckets\n";
    }

    trainer.train(options.config.train);

    Io::WriteFile(options.output,
                  [&](std::ostream& file) {
                      Words::Embeddings::Save(file, trainer.getWordEmbeddings());
                  },
                  std::ios::binary);
    out << "saved embeddings to " << options.output << '\n';

    if (model.buckets > 0) {
        const auto subwordPath = options.subwords.empty()
            ? std::filesystem::path(options.output.string() + ".sub")
            : options.subwords;
        Io::WriteFile(subwordPath,
                      [&](std::ostream& file) {
                          Words::SubwordVectors::Save(
                              file, trainer.getModel()->getSubwordInput(),
                              model.minN, model.maxN, model.buckets);
                      },
                      std::ios::binary);
        out << "saved subword vectors to " << subwordPath << '\n';
    }
}

void ValidateMarkovSource(const MarkovSourceOptions& options) {
    const bool hasText = !options.input.empty();
    const bool hasVocabulary = !options.vocabulary.empty();
    const bool hasCorpus = !options.corpus.empty();
    if (hasVocabulary != hasCorpus || hasText == hasCorpus) {
        throw Words::ConfigError("provide --input-file or both --vocabulary and --corpus");
    }
}

Words::MarkovModel BuildMarkovFromSource(const MarkovSourceOptions& options) {
    Words::MarkovBuildConfig config;
    config.order = options.order.value_or(config.order);
    if (!options.input.empty()) {
        return Io::ReadFile(options.input, [&](std::istream& file) {
            return Words::MarkovModel::Build(file, config);
        });
    }

    const auto vocabulary = ReadVocabulary(options.vocabulary);
    const auto corpus = Words::Corpus::Open(options.corpus);
    return Words::MarkovModel::Build(corpus, vocabulary, config);
}

void RequireSeparateMarkovOutput(const BuildMarkovOptions& options) {
    if (options.output.empty()) {
        throw Words::ConfigError("provide --output-file");
    }

    std::error_code error;
    const bool outputExists = std::filesystem::exists(options.output, error);
    if (error) {
        throw Io::Error("Can't check Markov output path: " + options.output.string() + ": " + error.message());
    }
    if (!outputExists) {
        return;
    }

    for (const auto* input : {&options.source.input, &options.source.vocabulary, &options.source.corpus}) {
        if (input->empty()) {
            continue;
        }
        if (std::filesystem::equivalent(*input, options.output, error)) {
            throw Words::ConfigError("Markov output file is also an input: " + options.output.string());
        }
        if (error) {
            throw Io::Error("Can't compare Markov input " + input->string() + " with "
                            + options.output.string() + ": " + error.message());
        }
    }
}

class MarkovStagingDirectory {
public:
    explicit MarkovStagingDirectory(const std::filesystem::path& output) {
        std::random_device random;
        for (int attempt = 0; attempt < 32; ++attempt) {
            auto candidate = output.parent_path() / (".markov-" + std::to_string(random()));
            std::error_code error;
            if (std::filesystem::create_directory(candidate, error)) {
                path = std::move(candidate);
                return;
            }
            if (error && error != std::errc::file_exists) {
                throw Io::Error("Can't create staging directory for " + output.string() + ": " + error.message());
            }
        }
        throw Io::Error("Can't reserve a staging directory for " + output.string());
    }

    ~MarkovStagingDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }

    MarkovStagingDirectory(const MarkovStagingDirectory&) = delete;
    MarkovStagingDirectory& operator=(const MarkovStagingDirectory&) = delete;

    std::filesystem::path modelPath() const { return path / "model"; }

private:
    std::filesystem::path path;
};

void RunBuildMarkov(std::ostream& out, const BuildMarkovOptions& options) {
    ValidateMarkovSource(options.source);
    RequireSeparateMarkovOutput(options);
    const MarkovStagingDirectory staging(options.output);
    const auto model = BuildMarkovFromSource(options.source);
    const auto stagedModel = staging.modelPath();
    try {
        Io::WriteFile(stagedModel, [&](std::ofstream& file) {
            Words::MarkovModel::Save(file, model);
            file.close();
            if (!file) {
                throw Io::Error("Failed while closing the Markov model");
            }
        }, std::ios::binary);
    } catch (const Io::Error& error) {
        throw Io::Error("Can't save Markov model to " + options.output.string() + ": " + error.what());
    }
    std::error_code error;
    std::filesystem::rename(stagedModel, options.output, error);
    if (error) {
        throw Io::Error("Can't publish Markov model to " + options.output.string() + ": " + error.message());
    }
    out << "saved Markov model to " << options.output << '\n';
}

Words::MarkovModel ResolveMarkovModel(const MarkovOptions& options) {
    if (options.model.empty()) {
        ValidateMarkovSource(options.source);
        const auto order = options.source.order.value_or(Words::MarkovBuildConfig{}.order);
        if (options.generation.maxTokens <= order) {
            throw Words::ConfigError("Markov token limit must be greater than the order");
        }
        return BuildMarkovFromSource(options.source);
    }
    if (!options.source.input.empty() || !options.source.vocabulary.empty() ||
        !options.source.corpus.empty() || options.source.order.has_value()) {
        throw Words::ConfigError("--model cannot be combined with --input-file, --vocabulary, --corpus or --order");
    }
    return Io::ReadFile(options.model, Words::MarkovModel::Load, std::ios::binary);
}

void RunMarkov(std::ostream& out, const MarkovOptions& options) {
    if (options.count == 0) {
        throw Words::ConfigError("Markov count must be positive");
    }
    const auto model = ResolveMarkovModel(options);
    const Words::MarkovGenerator generator(model, options.generation);
    XorShift rng(options.seed);
    for (std::size_t i = 0; i < options.count; ++i) {
        const auto report = generator.generate(rng);
        if (!report.status.ok) {
            throw Words::Error(report.status.message);
        }
        Words::PrintMarkovReport(out, report);
    }
}

void RunNeighbours(std::ostream& out, const NeighboursOptions& options) {
    const auto vocabulary = ReadVocabulary(options.vocabulary);
    const auto index = ReadEmbeddings(options.embeddings);
    RequireMatchingVocabulary(index, vocabulary);

    out << "words " << index.getWords() << ", dim " << index.getDim() << "\n\n";

    const auto morphology = Words::ParseQueryMorphology(options.morphology);
    if (options.word.empty()) {
        Words::PrintBatteryReport(out, vocabulary, Words::RunDefaultBattery(vocabulary, index, morphology));
        return;
    }

    const auto report = Words::QueryNeighbours(vocabulary, index, options.word, options.count, morphology);
    if (!report.status.ok && !options.subwords.empty() && report.subwordToken) {
        const auto subwords = ReadSubwords(options.subwords);
        Words::PrintSubwordNeighbourReport(out, vocabulary,
            Words::QuerySubwordNeighbours(index, subwords, *report.subwordToken, options.count));
        return;
    }

    Words::PrintNeighbourReport(out, vocabulary, report);
}

void RunEvaluate(std::ostream& out, const EvaluateOptions& options) {
    const auto vocabulary = ReadVocabulary(options.vocabulary);
    const auto index = ReadEmbeddings(options.embeddings);
    RequireMatchingVocabulary(index, vocabulary);

    out << "words " << index.getWords() << ", dim " << index.getDim() << '\n';

    if (!options.analogies.empty()) {
        out << "\n=== Analogies ===\n";
        Words::PrintAnalogyReport(
            out,
            Io::ReadFile(options.analogies, [&](std::istream& in) {
                return Words::EvaluateAnalogies(
                    vocabulary, index, in, options.restrictTo, options.threads);
            }));
    }

    if (!options.similarity.empty()) {
        out << "\n=== Similarity ===\n";
        Words::PrintSimilarityReport(
            out,
            options.similarity.filename().string(),
            Io::ReadFile(options.similarity, [&](std::istream& in) {
                return Words::EvaluateSimilarity(vocabulary, index, in, options.scoreColumn);
            }));
    }
}

void RunExpression(std::ostream& out, const ExpressionOptions& options) {
    const auto vocabulary = ReadVocabulary(options.vocabulary);
    const auto index = ReadEmbeddings(options.embeddings);
    RequireMatchingVocabulary(index, vocabulary);

    Words::PrintExpressionReport(
        out, vocabulary,
        Words::QueryExpression(vocabulary, index, options.expression, options.count,
                               Words::ParseQueryMorphology(options.morphology)));
}

void RunOddOne(std::ostream& out, const OddOneOptions& options) {
    const auto vocabulary = ReadVocabulary(options.vocabulary);
    const auto index = ReadEmbeddings(options.embeddings);
    RequireMatchingVocabulary(index, vocabulary);

    Words::PrintOddOneOutReport(
        out, vocabulary, Words::QueryOddOneOut(vocabulary, index, options.words,
                                                               Words::ParseQueryMorphology(options.morphology)));
}

void RunAxis(std::ostream& out, const AxisOptions& options) {
    const auto vocabulary = ReadVocabulary(options.vocabulary);
    const auto index = ReadEmbeddings(options.embeddings);
    RequireMatchingVocabulary(index, vocabulary);

    Words::PrintAxisReport(
        out, vocabulary,
        Words::QueryAxis(vocabulary, index, options.axis, options.words,
                         options.restrictTo, options.count, Words::ParseQueryMorphology(options.morphology)));
}

template <typename Body>
int Guarded(std::ostream& err, Body&& body) {
    try {
        body();
        return kSuccess;
    } catch (const Io::Error& error) {
        err << "error: " << error.what() << '\n';
        return kFailure;
    } catch (const Words::Error& error) {
        err << "error: " << error.what() << '\n';
        return kFailure;
    } catch (const std::exception& error) {
        err << "internal error: " << error.what() << '\n';
        return kInternalError;
    }
}

}  // namespace

int Analyze(std::ostream& out, std::ostream& err, const std::string& word) {
    return Guarded(err, [&] {
        std::istringstream input(word);
        Words::TextTokenReader tokens(input, Words::TextProfile::RussianSurface);
        std::string surface;
        std::string extra;
        if (!tokens.next(surface) || tokens.next(extra)) {
            throw Words::ConfigError("analyze expects one token");
        }
        const auto analyses = Words::AnalyzeRussian(surface);
        out << "Token: " << Words::RussianLemmaOrSurface(surface) << '\n';
        out << "Dictionary analyses: " << analyses.size() << '\n';
        for (const auto& analysis : analyses) {
            out << "  " << analysis.lemma << " (lexeme " << analysis.lexemeId << ")\n";
            for (const auto& gram : analysis.grammar) {
                out << "    pos=" << (gram.wordInfo & 0x3f) << " form=" << unsigned(gram.formId)
                    << " word-info=" << gram.wordInfo << " grammar=" << gram.grammar
                    << " flags=" << unsigned(gram.flags) << '\n';
            }
        }
    });
}

int Inspect(std::ostream& out, std::ostream& err, const InspectOptions& options) {
    return Guarded(err, [&] { RunInspect(out, options); });
}

int BuildVocabulary(std::ostream& out, std::ostream& err, const BuildVocabularyOptions& options) {
    return Guarded(err, [&] { RunBuildVocabulary(out, err, options); });
}

int LoadVocabulary(std::ostream& out, std::ostream& err, const LoadVocabularyOptions& options) {
    return Guarded(err, [&] { RunLoadVocabulary(out, options); });
}

int BuildCorpus(std::ostream& out, std::ostream& err, const BuildCorpusOptions& options) {
    return Guarded(err, [&] { RunBuildCorpus(out, err, options); });
}

int LoadCorpus(std::ostream& out, std::ostream& err, const LoadCorpusOptions& options) {
    return Guarded(err, [&] { RunLoadCorpus(out, options); });
}

int Train(std::ostream& out, std::ostream& err, const TrainOptions& options) {
    return Guarded(err, [&] { RunTrain(out, options); });
}

int BuildMarkov(std::ostream& out, std::ostream& err, const BuildMarkovOptions& options) {
    return Guarded(err, [&] { RunBuildMarkov(out, options); });
}

int Markov(std::ostream& out, std::ostream& err, const MarkovOptions& options) {
    return Guarded(err, [&] { RunMarkov(out, options); });
}

int Neighbours(std::ostream& out, std::ostream& err, const NeighboursOptions& options) {
    return Guarded(err, [&] { RunNeighbours(out, options); });
}

int Evaluate(std::ostream& out, std::ostream& err, const EvaluateOptions& options) {
    return Guarded(err, [&] { RunEvaluate(out, options); });
}

int Expression(std::ostream& out, std::ostream& err, const ExpressionOptions& options) {
    return Guarded(err, [&] { RunExpression(out, options); });
}

int OddOne(std::ostream& out, std::ostream& err, const OddOneOptions& options) {
    return Guarded(err, [&] { RunOddOne(out, options); });
}

int Axis(std::ostream& out, std::ostream& err, const AxisOptions& options) {
    return Guarded(err, [&] { RunAxis(out, options); });
}

}  // namespace WordsCli
