#include "gui/words/words_controller.h"

#include "core/lib/file_stream.h"
#include "core/lib/staged_output.h"
#include "core/words/config_json.h"
#include "core/words/error.h"
#include "core/words/data/subwords.h"
#include "core/words/query/evaluate.h"
#include "core/words/query/queries.h"
#include "core/words/report/evaluate_report.h"
#include "core/words/report/inspect_report.h"
#include "core/words/report/query_report.h"
#include "core/words/data/inspect.h"

#include <QFileInfo>

#include <iostream>
#include <utility>

namespace {

std::string SubwordPathFor(const std::string& embeddingsPath)
{
    return embeddingsPath + ".sub";
}

Words::CorpusStorage CorpusStorageFromName(const QString& name)
{
    if (name == "mapped") {
        return Words::CorpusStorage::Mapped;
    }
    if (name == "loaded") {
        return Words::CorpusStorage::Loaded;
    }
    return Words::CorpusStorage::Auto;
}

}  // namespace

WordsController::WordsController(QObject* parent)
    : ModeController(parent)
    , settings("words")
{
    // The core invokes this on the training thread; hop to the GUI thread so
    // connections to the widget stay direct.
    trainer.setProgressCallback([this](const Words::TrainProgress& progress) {
        QMetaObject::invokeMethod(this, [this, progress] {
            emit trainProgressed(progress);
        });
    });
}

WordsController::~WordsController()
{
    requestStop();
    waitUntilFinished();
}

WordsController::Info WordsController::getInfo() const
{
    Info info;
    info.busy = busyFlag.load(std::memory_order_relaxed);
    info.training = trainingFlag.load(std::memory_order_relaxed);
    info.busyLabel = busyLabel;
    info.preparationProgress = preparationProgress;

    info.hasVocabulary = vocabulary != nullptr;
    info.hasCorpus = corpus != nullptr;
    info.hasEmbeddings = embeddings != nullptr;
    info.hasIndex = index != nullptr;
    info.hasSubwords = subwords != nullptr;

    if (vocabulary) {
        info.vocabularySize = vocabulary->getSize();
        info.vocabularyTextProfile = vocabulary->getTextProfile();
        info.rawTokens = vocabulary->getRawTokens();
        info.keptTokens = vocabulary->getKeptTokens();
    }
    if (corpus) {
        info.corpusTokens = corpus->size();
    }
    if (embeddings) {
        info.embeddingDim = embeddings->getDim();
    }
    if (subwords) {
        info.subwordBuckets = subwords->getBuckets();
        info.subwordMinN = subwords->getMinN();
        info.subwordMaxN = subwords->getMaxN();
    }

    info.dumpPath = dumpPath;
    info.vocabularyPath = vocabularyPath;
    info.corpusPath = corpusPath;
    info.embeddingsPath = embeddingsPath;
    info.analogiesPath = analogiesPath;
    info.similarityPath = similarityPath;

    info.minCount = minCount;
    info.preparationThreads = preparationThreads;
    info.corpusStorage = corpusStorage;
    info.config = config;
    info.scoreColumn = scoreColumn;
    info.restrictTo = restrictTo;
    info.evaluateThreads = evaluateThreads;
    return info;
}

void WordsController::waitUntilFinished()
{
    if (!internalRunner || !internalRunner->isRunning()) {
        return;
    }
    internalRunner->quit();
    internalRunner->wait();
}

void WordsController::setLogger(std::ostream* stream)
{
    logger = stream;
}

std::ostream& WordsController::out()
{
    if (logger) {
        return *logger << "[controller] ";
    }
    return std::cerr << "[controller] ";
}


void WordsController::loadSettings()
{
    dumpPath = settings.getValue("dump_path", {}).toString();
    vocabularyPath = settings.getValue("vocabulary_path", {}).toString();
    corpusPath = settings.getValue("corpus_path", {}).toString();
    embeddingsPath = settings.getValue("embeddings_path", {}).toString();
    analogiesPath = settings.getValue("analogies_path", {}).toString();
    similarityPath = settings.getValue("similarity_path", {}).toString();

    minCount = settings.getValue("min_count", 5).toULongLong();
    bool validThreads = false;
    const auto threads = settings.getValue("preparation_threads", 1).toULongLong(&validThreads);
    preparationThreads = validThreads && threads <= Words::MaxPreparationThreads ? threads : 1;
    corpusStorage = CorpusStorageFromName(settings.getValue("corpus_storage", "auto").toString());
    scoreColumn = settings.getValue("score_column", 2).toULongLong();
    restrictTo = settings.getValue("restrict_to", 30000).toULongLong();
    evaluateThreads = settings.getValue("evaluate_threads", 0).toULongLong();

    if (const auto raw = settings.getValue("words_config"); !raw.isNull()) {
        try {
            config = nlohmann::json::parse(raw.toString().toStdString()).get<Words::WordsConfig>();
        } catch (const nlohmann::json::exception& error) {
            out() << "Ignoring the stored configuration (" << error.what()
                  << "), using defaults." << std::endl;
            config = Words::WordsConfig{};
        }
    }

    emit infoUpdated();
}

void WordsController::saveSettings()
{
    settings.setValue("dump_path", dumpPath);
    settings.setValue("vocabulary_path", vocabularyPath);
    settings.setValue("corpus_path", corpusPath);
    settings.setValue("embeddings_path", embeddingsPath);
    settings.setValue("analogies_path", analogiesPath);
    settings.setValue("similarity_path", similarityPath);

    settings.setValue("min_count", static_cast<quint64>(minCount));
    settings.setValue("preparation_threads", static_cast<quint64>(preparationThreads));
    settings.setValue("corpus_storage",
                      QString::fromUtf8(Words::CorpusStorageName(corpusStorage).data(),
                                        Words::CorpusStorageName(corpusStorage).size()));
    settings.setValue("score_column", static_cast<quint64>(scoreColumn));
    settings.setValue("restrict_to", static_cast<quint64>(restrictTo));
    settings.setValue("evaluate_threads", static_cast<quint64>(evaluateThreads));

    settings.setValue("words_config", QString::fromStdString(nlohmann::json(config).dump()));
}


void WordsController::setConfig(const Words::WordsConfig& value) { config = value; }
void WordsController::setMinCount(const std::size_t value) { minCount = value; }
void WordsController::setPreparationThreads(const std::size_t value) { preparationThreads = value; }

void WordsController::setCorpusStorage(const Words::CorpusStorage value) { corpusStorage = value; }

void WordsController::setEvaluateParams(
    const std::size_t newScoreColumn, const std::size_t newRestrictTo, const std::size_t threads)
{
    scoreColumn = newScoreColumn;
    restrictTo = newRestrictTo;
    evaluateThreads = threads;
}

void WordsController::setDumpPath(const QString& path) { dumpPath = path; emit infoUpdated(); }
void WordsController::setVocabularyPath(const QString& path) { vocabularyPath = path; emit infoUpdated(); }
void WordsController::setCorpusPath(const QString& path) { corpusPath = path; emit infoUpdated(); }
void WordsController::setEmbeddingsPath(const QString& path) { embeddingsPath = path; emit infoUpdated(); }
void WordsController::setAnalogiesPath(const QString& path) { analogiesPath = path; emit infoUpdated(); }
void WordsController::setSimilarityPath(const QString& path) { similarityPath = path; emit infoUpdated(); }


void WordsController::runTask(const QString& label, const bool isTraining, std::function<void()> task)
{
    if (busyFlag.load(std::memory_order_relaxed)) {
        out() << "Busy (" << busyLabel.toStdString() << "), ignoring: "
              << label.toStdString() << std::endl;
        return;
    }

    // Set on the GUI thread BEFORE the thread starts, so a double click cannot
    // slip through the gap.
    busyFlag.store(true, std::memory_order_relaxed);
    trainingFlag.store(isTraining, std::memory_order_relaxed);
    busyLabel = label;
    const auto generation = ++taskGeneration;
    preparationProgress.reset();
    emit infoUpdated();

    internalRunner = new QThread(this);
    connect(internalRunner, &QThread::finished, internalRunner, &QObject::deleteLater);
    connect(internalRunner, &QThread::finished, this, &WordsController::infoUpdated);
    connect(internalRunner, &QThread::started, [this, label, generation, task = std::move(task)] {
        try {
            task();
        } catch (const Words::Error& error) {
            out() << label.toStdString() << " failed: " << error.what() << std::endl;
        } catch (const std::exception& error) {
            out() << label.toStdString() << " failed: " << error.what() << std::endl;
        }
        trainingFlag.store(false, std::memory_order_relaxed);
        busyFlag.store(false, std::memory_order_relaxed);
        QMetaObject::invokeMethod(this, [this, generation] {
            if (taskGeneration == generation) {
                busyLabel.clear();
                preparationProgress.reset();
            }
        });
        QThread::currentThread()->quit();
    });
    internalRunner->start();
}

Words::PreparationCallback WordsController::nextPreparationCallback()
{
    const auto generation = taskGeneration + 1;
    return [this, generation](const Words::PreparationProgress& event) {
        QMetaObject::invokeMethod(this, [this, generation, event] {
            if (taskGeneration == generation) {
                preparationProgress = event;
                emit infoUpdated();
            }
        });
    };
}


void WordsController::requestStop()
{
    trainer.requestStop();
}


void WordsController::inspectDump(const Words::TextProfile profile)
{
    if (dumpPath.isEmpty()) {
        out() << "No text dump selected." << std::endl;
        return;
    }
    const auto path = dumpPath.toStdString();
    runTask("Inspecting dump", false, [this, path, profile] {
        const auto statistics = Io::ReadFile(path, [profile](std::istream& in) {
            return Words::InspectDump(in, 15, profile);
        });
        if (logger) {
            Words::PrintCorpusStatistics(*logger, path, statistics);
        }
    });
}

void WordsController::buildVocabulary(const Words::TextProfile profile)
{
    if (dumpPath.isEmpty() || vocabularyPath.isEmpty()) {
        out() << "Need a text dump and a vocabulary path." << std::endl;
        return;
    }
    const auto dump = dumpPath.toStdString();
    const auto target = vocabularyPath.toStdString();
    const auto count = minCount;
    const auto threads = preparationThreads;
    const auto progress = nextPreparationCallback();
    runTask("Building vocabulary", false, [this, dump, target, count, profile, threads, progress] {
        const Words::PreparationOptions options{threads, Io::RegularFileSize(dump), progress};
        const Io::StagedOutput staged(target, {dump});
        auto built = std::make_shared<const Words::Vocabulary>(
            Io::ReadFile(dump, [&](std::istream& in) {
                return Words::Vocabulary::Build(in, count, Words::Vocabulary::DefaultPruneThreshold,
                                                nullptr, profile, options);
            }));
        const Words::PreparationReporter reporter(options);
        reporter.phase(Words::PreparationPhase::WritingVocabulary);
        Io::WriteClosedFile(staged.path(), [&built](std::ostream& file) {
            Words::Vocabulary::Save(file, *built);
        }, std::ios::binary);
        staged.publish();
        reporter.phase(Words::PreparationPhase::Complete);
        out() << "Vocabulary: " << built->getSize() << " words, kept "
              << built->getKeptTokens() << " of " << built->getRawTokens()
              << " tokens; saved to " << target << std::endl;
        QMetaObject::invokeMethod(this, [this, built, target] {
            vocabulary = built;
            vocabularySourcePath = QString::fromStdString(target);
            if (corpus) {
                corpus.reset();
                out() << "The corpus was encoded with the previous vocabulary -- "
                         "rebuild or reload it." << std::endl;
            }
            emit infoUpdated();
        });
    });
}

void WordsController::loadVocabulary()
{
    if (vocabularyPath.isEmpty()) {
        out() << "No vocabulary file selected." << std::endl;
        return;
    }
    const auto path = vocabularyPath.toStdString();
    runTask("Loading vocabulary", false, [this, path] {
        auto loaded = std::make_shared<const Words::Vocabulary>(
            Io::ReadFile(path, [](std::istream& in) { return Words::Vocabulary::Load(in); },
                         std::ios::binary));
        out() << "Vocabulary: " << loaded->getSize() << " words." << std::endl;
        QMetaObject::invokeMethod(this, [this, loaded, path] {
            vocabulary = loaded;
            vocabularySourcePath = QString::fromStdString(path);
            if (corpus) {
                corpus.reset();
                out() << "The corpus may not match the newly loaded vocabulary -- "
                         "rebuild or reload it." << std::endl;
            }
            emit infoUpdated();
        });
    });
}

void WordsController::buildCorpus()
{
    if (dumpPath.isEmpty() || corpusPath.isEmpty() || !vocabulary) {
        out() << "Need a text dump, a corpus path and a vocabulary." << std::endl;
        return;
    }
    const auto dump = dumpPath.toStdString();
    const auto target = corpusPath.toStdString();
    auto vocab = vocabulary;
    const auto storage = corpusStorage;
    const auto threads = preparationThreads;
    const auto vocabularySource = vocabularySourcePath.toStdString();
    const auto progress = nextPreparationCallback();
    runTask("Building corpus", false, [this, dump, target, vocab, vocabularySource, storage, threads, progress] {
        const Words::PreparationOptions options{threads, Io::RegularFileSize(dump), progress};
        vocab->requireTextProfile();
        const Io::StagedOutput staged(target, {dump, vocabularySource});
        Io::WriteClosedFile(staged.path(), [&](std::ostream& file) {
            Io::ReadFile(dump, [&](std::istream& in) {
                Words::EncodeCorpusToStream(in, *vocab, file, Words::DefaultCorpusBufferTokens, options);
            });
        }, std::ios::binary);
        const Words::PreparationReporter reporter(options);
        reporter.phase(Words::PreparationPhase::OpeningCorpus);
        auto built = std::make_shared<const Words::Corpus>(Words::Corpus::Open(staged.path(), storage));
        staged.publish();
        reporter.phase(Words::PreparationPhase::Complete);
        out() << "Corpus: " << built->size() << " tokens ("
              << Words::CorpusStorageName(built->getStorage()) << "); saved to " << target << std::endl;
        QMetaObject::invokeMethod(this, [this, built] {
            corpus = built;
            emit infoUpdated();
        });
    });
}

void WordsController::loadCorpus()
{
    if (corpusPath.isEmpty()) {
        out() << "No corpus file selected." << std::endl;
        return;
    }
    if (!vocabulary) {
        out() << "Load a vocabulary first -- corpus tokens are meaningless without it." << std::endl;
        return;
    }
    const auto path = corpusPath.toStdString();
    const auto storage = corpusStorage;
    runTask("Loading corpus", false, [this, path, storage] {
        auto loaded = std::make_shared<const Words::Corpus>(Words::Corpus::Open(path, storage));
        out() << "Corpus: " << loaded->size() << " tokens ("
              << Words::CorpusStorageName(loaded->getStorage()) << ")." << std::endl;
        QMetaObject::invokeMethod(this, [this, loaded] {
            corpus = loaded;
            emit infoUpdated();
        });
    });
}


void WordsController::startTraining()
{
    if (!vocabulary || !corpus) {
        out() << "Need a vocabulary and a corpus before training." << std::endl;
        return;
    }
    try {
        Words::Validate(config, vocabulary->getSize());
    } catch (const Words::ConfigError& error) {
        out() << "Configuration invalid: " << error.what() << std::endl;
        return;
    }

    trainer.setVocabulary(vocabulary);
    trainer.setCorpus(corpus);
    trainer.setModelConfig(config.model);
    trainer.setSamplingConfig(config.sampling);
    trainer.setVerbose(true);
    trainer.setOutputStream(logger);

    const auto trainConfig = config.train;
    runTask("Training", true, [this, trainConfig] {
        trainer.train(trainConfig);   // prints its own banner/ticks/summary via the logger

        // Keep a raw copy for saving (the index below holds normalized rows
        // only) before any later run overwrites the trainer's model.
        auto raw = std::make_shared<const Words::Embeddings>(trainer.getWordEmbeddings());
        auto built = std::make_shared<const Words::EmbeddingIndex>(Words::EmbeddingIndex(*raw));

        std::shared_ptr<const Words::SubwordVectors> ngrams;
        if (trainer.getModel() != nullptr && trainer.getModel()->getSubwordTable().isEnabled()) {
            const auto& table = trainer.getModel()->getSubwordTable();
            ngrams = std::make_shared<const Words::SubwordVectors>(
                trainer.getModel()->getSubwordInput(),
                table.getMinN(), table.getMaxN(), table.getBuckets());
        }

        QMetaObject::invokeMethod(this, [this, raw, built, ngrams] {
            embeddings = raw;
            index = built;
            subwords = ngrams;
            emit infoUpdated();
        });
    });
}

void WordsController::saveEmbeddings()
{
    if (!embeddings) {
        out() << "Nothing to save -- train or load embeddings first." << std::endl;
        return;
    }
    if (embeddingsPath.isEmpty()) {
        out() << "No embeddings path selected." << std::endl;
        return;
    }
    auto raw = embeddings;
    auto ngrams = subwords;
    const auto path = embeddingsPath.toStdString();
    runTask("Saving embeddings", false, [this, raw, ngrams, path] {
        Io::WriteFile(path, [&raw](std::ostream& file) {
            Words::Embeddings::Save(file, *raw);
        }, std::ios::binary);
        out() << "Saved embeddings to " << path << std::endl;

        if (!ngrams) {
            return;
        }
        const auto subwordPath = SubwordPathFor(path);
        Io::WriteFile(subwordPath, [&ngrams](std::ostream& file) {
            Words::SubwordVectors::Save(
                file, ngrams->getVectors(),
                ngrams->getMinN(), ngrams->getMaxN(), ngrams->getBuckets());
        }, std::ios::binary);
        out() << "Saved subword vectors to " << subwordPath << std::endl;
    });
}

void WordsController::loadEmbeddings()
{
    if (embeddingsPath.isEmpty()) {
        out() << "No embeddings file selected." << std::endl;
        return;
    }
    if (!vocabulary) {
        out() << "Load a vocabulary first -- embeddings are indexed by its word ids." << std::endl;
        return;
    }
    const auto path = embeddingsPath.toStdString();
    auto vocab = vocabulary;
    runTask("Loading embeddings", false, [this, path, vocab] {
        auto raw = std::make_shared<const Words::Embeddings>(
            Io::ReadFile(path, [](std::istream& in) { return Words::Embeddings::Load(in); },
                         std::ios::binary));
        if (raw->getWords() != vocab->getSize()) {
            out() << "Embeddings hold " << raw->getWords() << " words but the vocabulary has "
                  << vocab->getSize() << " -- they do not match." << std::endl;
            return;
        }
        auto built = std::make_shared<const Words::EmbeddingIndex>(Words::EmbeddingIndex(*raw));
        out() << "Embeddings: " << raw->getWords() << " words, dim " << raw->getDim() << std::endl;

        std::shared_ptr<const Words::SubwordVectors> ngrams;
        const auto subwordPath = SubwordPathFor(path);
        try {
            if (auto loaded = Io::TryReadFile(subwordPath,
                    [](std::istream& in) { return Words::SubwordVectors::Load(in); },
                    std::ios::binary)) {
                if (loaded->getDim() != raw->getDim()) {
                    out() << "Ignoring " << subwordPath << ": dim " << loaded->getDim()
                          << " does not match the embeddings (" << raw->getDim() << ")." << std::endl;
                } else {
                    out() << "Subword vectors: " << loaded->getBuckets() << " buckets, n "
                          << loaded->getMinN() << ".." << loaded->getMaxN()
                          << " -- words outside the vocabulary can be queried." << std::endl;
                    ngrams = std::make_shared<const Words::SubwordVectors>(std::move(*loaded));
                }
            }
        } catch (const std::exception& error) {
            out() << "Ignoring " << subwordPath << ": " << error.what() << std::endl;
        }

        QMetaObject::invokeMethod(this, [this, raw, built, ngrams] {
            embeddings = raw;
            index = built;
            subwords = ngrams;
            emit infoUpdated();
        });
    });
}

// The query functions below run synchronously on the GUI thread (milliseconds).

bool WordsController::requireIndex()
{
    if (!vocabulary || !index) {
        out() << "No embeddings available -- train or load them first." << std::endl;
        return false;
    }
    return true;
}

void WordsController::runQuery(const std::function<void()>& query)
{
    if (!requireIndex()) {
        return;
    }
    try {
        query();
    } catch (const Words::Error& error) {
        out() << error.what() << std::endl;
    }
}

void WordsController::queryNeighbours(const QString& word, const int count)
{
    runQuery([&] {
        const auto text = word.trimmed().toStdString();
        const auto report = Words::QueryNeighbours(
            *vocabulary, *index, text, static_cast<std::size_t>(count), useRussianMorphology);
        if (!report.status.ok && subwords && report.subwordToken) {
            const auto oov = Words::QuerySubwordNeighbours(
                *index, *subwords, *report.subwordToken, static_cast<std::size_t>(count));
            Words::PrintSubwordNeighbourReport(out(), *vocabulary, oov);
            return;
        }
        Words::PrintNeighbourReport(out(), *vocabulary, report);
    });
}

void WordsController::runDefaultBattery()
{
    runQuery([&] {
        Words::PrintBatteryReport(out(), *vocabulary,
            Words::RunDefaultBattery(*vocabulary, *index, useRussianMorphology));
    });
}

void WordsController::queryExpression(const QString& expression, const int count)
{
    runQuery([&] {
        const auto report = Words::QueryExpression(
            *vocabulary, *index, expression.trimmed().toStdString(),
            static_cast<std::size_t>(count), useRussianMorphology);
        Words::PrintExpressionReport(out(), *vocabulary, report);
    });
}

void WordsController::queryOddOneOut(const QString& words)
{
    runQuery([&] {
        const auto report = Words::QueryOddOneOut(*vocabulary, *index, words.toStdString(),
                                                  useRussianMorphology);
        Words::PrintOddOneOutReport(out(), *vocabulary, report);
    });
}

void WordsController::queryAxis(
    const QString& axis, const QString& words, const int axisRestrictTo, const int count
) {
    runQuery([&] {
        const auto report = Words::QueryAxis(
            *vocabulary, *index, axis.trimmed().toStdString(), words.toStdString(),
            static_cast<std::size_t>(axisRestrictTo), static_cast<std::size_t>(count),
            useRussianMorphology);
        Words::PrintAxisReport(out(), *vocabulary, report);
    });
}

// The evaluation functions below run on the worker thread.

void WordsController::evaluateAnalogies()
{
    if (!requireIndex()) {
        return;
    }
    if (analogiesPath.isEmpty()) {
        out() << "No analogies file selected." << std::endl;
        return;
    }
    auto vocab = vocabulary;   // refcounted snapshots: replacing the index
    auto idx = index;          // mid-run is safe by construction
    const auto path = analogiesPath.toStdString();
    const auto restrict = restrictTo;
    const auto threads = evaluateThreads;

    out() << "Analogy evaluation can take minutes and cannot be cancelled." << std::endl;
    runTask("Evaluating analogies", false, [this, vocab, idx, path, restrict, threads] {
        const auto report = Io::ReadFile(path, [&](std::istream& in) {
            return Words::EvaluateAnalogies(*vocab, *idx, in, restrict, threads);
        });
        if (logger) {
            Words::PrintAnalogyReport(*logger, report);
        }
    });
}

void WordsController::evaluateSimilarity()
{
    if (!requireIndex()) {
        return;
    }
    if (similarityPath.isEmpty()) {
        out() << "No similarity file selected." << std::endl;
        return;
    }
    auto vocab = vocabulary;
    auto idx = index;
    const auto path = similarityPath.toStdString();
    const auto column = scoreColumn;
    const auto name = QFileInfo(similarityPath).fileName().toStdString();

    runTask("Evaluating similarity", false, [this, vocab, idx, path, column, name] {
        const auto report = Io::ReadFile(path, [&](std::istream& in) {
            return Words::EvaluateSimilarity(*vocab, *idx, in, column);
        });
        if (logger) {
            Words::PrintSimilarityReport(*logger, name, report);
        }
    });
}
