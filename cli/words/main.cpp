#include "cli/words/commands.h"
#include "cli/words/options.h"

#include <CLI11/CLI11.hpp>

#include <iostream>

namespace {

void AddMarkovSourceOptions(CLI::App& command, WordsCli::MarkovSourceOptions& source) {
    command.add_option("--input-file", source.input, "Raw text file")
        ->check(CLI::ExistingFile);
    command.add_option("--vocabulary", source.vocabulary, "Built vocabulary (with --corpus)")
        ->check(CLI::ExistingFile);
    command.add_option("--corpus", source.corpus, "Built corpus (with --vocabulary)")
        ->check(CLI::ExistingFile);
    command.add_option("--order", source.order, "Context length in tokens when building a model")
        ->default_str(std::to_string(Words::MarkovBuildConfig{}.order));
}

}  // namespace

int main(int argc, char** argv) {
    CLI::App app{"Word embeddings and text generation"};
    app.require_subcommand(1);

    int exitCode = WordsCli::kSuccess;

    std::string analyzeWord;
    auto* analyzeCmd = app.add_subcommand("analyze", "Show Russian dictionary analyses for one word");
    analyzeCmd->add_option("--word", analyzeWord, "UTF-8 word")->required();
    analyzeCmd->callback([&] {
        exitCode = WordsCli::Analyze(std::cout, std::cerr, analyzeWord);
    });

    WordsCli::InspectOptions inspect;
    auto* inspectCmd = app.add_subcommand("inspect", "Summarise a raw text dump");
    inspectCmd->add_option("--input-file", inspect.input, "Raw text file")
        ->required()->check(CLI::ExistingFile);
    inspectCmd->add_option("--top", inspect.topN, "How many frequent words to list")
        ->capture_default_str();
    inspectCmd->add_option("--text-profile", inspect.textProfile, "raw, ru-surface-v1 or ru-lemma-v1")
        ->capture_default_str();
    inspectCmd->callback([&] {
        exitCode = WordsCli::Inspect(std::cout, std::cerr, inspect);
    });

    WordsCli::BuildVocabularyOptions buildVocabulary;
    auto* buildVocabularyCmd = app.add_subcommand("buildvoc", "Build vocabulary");
    buildVocabularyCmd->add_option("--input-file", buildVocabulary.input, "Prepared input file path")
        ->required()->check(CLI::ExistingFile);
    buildVocabularyCmd->add_option("--output-file", buildVocabulary.output, "Output file for built vocabulary")
        ->required();
    buildVocabularyCmd->add_option("--min-count", buildVocabulary.minCount, "Drop words below this count")
        ->capture_default_str();
    buildVocabularyCmd->add_option("--prune-threshold", buildVocabulary.pruneThreshold,
                                   "Prune rare words when distinct words exceed this (0 = never)")
        ->capture_default_str();
    buildVocabularyCmd->add_option("--text-profile", buildVocabulary.textProfile, "raw, ru-surface-v1 or ru-lemma-v1")
        ->capture_default_str();
    buildVocabularyCmd->add_option("--threads", buildVocabulary.threads, "Preparation threads (0 = auto)")
        ->check(CLI::Range(0, static_cast<int>(Words::MaxPreparationThreads)))->capture_default_str();
    buildVocabularyCmd->add_flag("--progress", buildVocabulary.progress, "Show preparation progress on stderr");
    buildVocabularyCmd->callback([&] {
        exitCode = WordsCli::BuildVocabulary(std::cout, std::cerr, buildVocabulary);
    });

    WordsCli::LoadVocabularyOptions loadVocabulary;
    auto* loadVocabularyCmd = app.add_subcommand("loadvoc", "Load vocabulary");
    loadVocabularyCmd->add_option("--input-file", loadVocabulary.input, "Built vocabulary file")
        ->required()->check(CLI::ExistingFile);
    loadVocabularyCmd->callback([&] {
        exitCode = WordsCli::LoadVocabulary(std::cout, std::cerr, loadVocabulary);
    });

    WordsCli::BuildCorpusOptions buildCorpus;
    auto* buildCorpusCmd = app.add_subcommand("buildcor", "Build corpus info");
    buildCorpusCmd->add_option("--input-file", buildCorpus.input, "Prepared corpus file path")
        ->required()->check(CLI::ExistingFile);
    buildCorpusCmd->add_option("--output-file", buildCorpus.output, "Output file for built corpus")
        ->required();
    buildCorpusCmd->add_option("--vocabulary", buildCorpus.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    buildCorpusCmd->add_option("--threads", buildCorpus.threads, "Preparation threads (0 = auto)")
        ->check(CLI::Range(0, static_cast<int>(Words::MaxPreparationThreads)))->capture_default_str();
    buildCorpusCmd->add_flag("--progress", buildCorpus.progress, "Show preparation progress on stderr");
    buildCorpusCmd->callback([&] {
        exitCode = WordsCli::BuildCorpus(std::cout, std::cerr, buildCorpus);
    });

    WordsCli::LoadCorpusOptions loadCorpus;
    auto* loadCorpusCmd = app.add_subcommand("loadcor", "Load corpus info");
    loadCorpusCmd->add_option("--input-file", loadCorpus.input, "Built corpus file path")
        ->required()->check(CLI::ExistingFile);
    loadCorpusCmd->callback([&] {
        exitCode = WordsCli::LoadCorpus(std::cout, std::cerr, loadCorpus);
    });

    WordsCli::TrainOptions train;
    auto* trainCmd = app.add_subcommand("train", "Train SGNS embeddings");
    trainCmd->add_option("--vocabulary", train.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    trainCmd->add_option("--corpus", train.corpus, "Built corpus path")
        ->required()->check(CLI::ExistingFile);
    trainCmd->add_option("--output-file", train.output, "Output file for embeddings")
        ->required();
    trainCmd->add_option("--dim", train.config.model.dim, "Embedding dimension")->capture_default_str();
    trainCmd->add_option("--negatives", train.config.model.negatives, "Negatives per pair")->capture_default_str();
    trainCmd->add_option("--window", train.config.sampling.window, "Max window radius")->capture_default_str();
    trainCmd->add_option("--epochs", train.config.train.epochs, "Epochs")->capture_default_str();
    trainCmd->add_option("--sample", train.config.sampling.sample, "Subsampling threshold")->capture_default_str();
    trainCmd->add_option("--lr", train.config.model.initialLearningRate, "Initial learning rate")->capture_default_str();
    trainCmd->add_option("--threads", train.config.train.threads, "Worker threads (0 = auto)")->capture_default_str();
    trainCmd->add_option("--buckets", train.config.model.buckets,
                         "Character n-gram hash buckets (0 = no subwords)")->capture_default_str();
    trainCmd->add_option("--min-n", train.config.model.minN, "Shortest character n-gram")->capture_default_str();
    trainCmd->add_option("--max-n", train.config.model.maxN, "Longest character n-gram")->capture_default_str();
    trainCmd->add_option("--subwords-file", train.subwords,
                         "Where to write the n-gram vectors (default: <output-file>.sub)");
    trainCmd->add_option("--corpus-storage", train.corpusStorage, "Corpus storage: auto, mmap or load")
        ->check(CLI::IsMember({"auto", "mmap", "load"}))->capture_default_str();
    trainCmd->callback([&] {
        exitCode = WordsCli::Train(std::cout, std::cerr, train);
    });

    WordsCli::BuildMarkovOptions buildMarkov;
    auto* buildMarkovCmd = app.add_subcommand("buildmarkov", "Build and save a Markov model");
    AddMarkovSourceOptions(*buildMarkovCmd, buildMarkov.source);
    buildMarkovCmd->add_option("--output-file", buildMarkov.output, "Where to save the model")->required();
    buildMarkovCmd->callback([&] {
        exitCode = WordsCli::BuildMarkov(std::cout, std::cerr, buildMarkov);
    });

    WordsCli::MarkovOptions markov;
    std::string markovStartAt{"random"};
    auto* markovCmd = app.add_subcommand("markov", "Generate text with a Markov chain");
    AddMarkovSourceOptions(*markovCmd, markov.source);
    markovCmd->add_option("--model", markov.model, "Saved Markov model (takes the place of corpus options)")
        ->check(CLI::ExistingFile);
    markovCmd->add_option("--start", markov.generation.start, "Explicit starting context");
    markovCmd->add_option("--start-at", markovStartAt, "Random context or sentence start")
        ->check(CLI::IsMember({"random", "sentence"}))->capture_default_str();
    markovCmd->add_option("--max-tokens", markov.generation.maxTokens, "Token limit, including the starting context")
        ->capture_default_str();
    markovCmd->add_option("--count", markov.count, "How many fragments to generate")
        ->capture_default_str();
    markovCmd->add_option("--seed", markov.seed, "Random seed")->capture_default_str();
    markovCmd->add_flag("--trace", markov.generation.trace, "Show each choice and its candidates");
    markovCmd->callback([&] {
        markov.generation.startMode = markovStartAt == "sentence"
            ? Words::MarkovStartMode::Sentence : Words::MarkovStartMode::Random;
        exitCode = WordsCli::Markov(std::cout, std::cerr, markov);
    });

    WordsCli::NeighboursOptions neighbours;
    auto* neighboursCmd = app.add_subcommand("neighbours", "Show nearest neighbours");
    neighboursCmd->add_option("--vocabulary", neighbours.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    neighboursCmd->add_option("--embeddings", neighbours.embeddings, "Trained embeddings")
        ->required()->check(CLI::ExistingFile);
    neighboursCmd->add_option("--word", neighbours.word, "Query word (empty runs a default battery)");
    neighboursCmd->add_option("--subwords-file", neighbours.subwords,
                              "n-gram vectors, so a word outside the vocabulary still gets one")
        ->check(CLI::ExistingFile);
    neighboursCmd->add_option("--count", neighbours.count, "How many neighbours")->capture_default_str();
    neighboursCmd->add_option("--morphology", neighbours.morphology, "auto (from vocabulary) or ru")
        ->capture_default_str();
    neighboursCmd->callback([&] {
        exitCode = WordsCli::Neighbours(std::cout, std::cerr, neighbours);
    });

    WordsCli::EvaluateOptions evaluate;
    auto* evaluateCmd = app.add_subcommand("evaluate", "Evaluate embeddings");
    evaluateCmd->add_option("--vocabulary", evaluate.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    evaluateCmd->add_option("--embeddings", evaluate.embeddings, "Trained embeddings")
        ->required()->check(CLI::ExistingFile);
    evaluateCmd->add_option("--analogies", evaluate.analogies, "questions-words.txt")
        ->check(CLI::ExistingFile);
    evaluateCmd->add_option("--similarity", evaluate.similarity, "WordSim/SimLex file")
        ->check(CLI::ExistingFile);
    evaluateCmd->add_option("--score-column", evaluate.scoreColumn, "0-based score column")->capture_default_str();
    evaluateCmd->add_option("--restrict-to", evaluate.restrictTo, "Search top-N words only (0 = all)")->capture_default_str();
    evaluateCmd->add_option("--threads", evaluate.threads, "Worker threads (0 = auto)")->capture_default_str();
    evaluateCmd->callback([&] {
        exitCode = WordsCli::Evaluate(std::cout, std::cerr, evaluate);
    });

    WordsCli::ExpressionOptions expression;
    auto* expressionCmd = app.add_subcommand("expression", "Evaluate a vector expression");
    expressionCmd->add_option("expression", expression.expression, "e.g. \"king - man + woman\"")->required();
    expressionCmd->add_option("--vocabulary", expression.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    expressionCmd->add_option("--embeddings", expression.embeddings, "Trained embeddings")
        ->required()->check(CLI::ExistingFile);
    expressionCmd->add_option("--count", expression.count, "How many results")->capture_default_str();
    expressionCmd->add_option("--morphology", expression.morphology, "auto (from vocabulary) or ru")
        ->capture_default_str();
    expressionCmd->callback([&] {
        exitCode = WordsCli::Expression(std::cout, std::cerr, expression);
    });

    WordsCli::OddOneOptions oddOne;
    auto* oddOneCmd = app.add_subcommand("oddone", "Find the odd word out");
    oddOneCmd->add_option("words", oddOne.words, "e.g. \"breakfast cereal lunch dinner\"")->required();
    oddOneCmd->add_option("--vocabulary", oddOne.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    oddOneCmd->add_option("--embeddings", oddOne.embeddings, "Trained embeddings")
        ->required()->check(CLI::ExistingFile);
    oddOneCmd->add_option("--morphology", oddOne.morphology, "auto (from vocabulary) or ru")
        ->capture_default_str();
    oddOneCmd->callback([&] {
        exitCode = WordsCli::OddOne(std::cout, std::cerr, oddOne);
    });

    WordsCli::AxisOptions axis;
    auto* axisCmd = app.add_subcommand("axis", "Project words onto a semantic axis");
    axisCmd->add_option("axis", axis.axis, "e.g. \"good - bad\"")->required();
    axisCmd->add_option("--words", axis.words, "Words to project (empty scans the vocabulary)");
    axisCmd->add_option("--vocabulary", axis.vocabulary, "Built vocabulary path")
        ->required()->check(CLI::ExistingFile);
    axisCmd->add_option("--embeddings", axis.embeddings, "Trained embeddings")
        ->required()->check(CLI::ExistingFile);
    axisCmd->add_option("--restrict-to", axis.restrictTo, "Scan top-N words (0 = all)")->capture_default_str();
    axisCmd->add_option("--count", axis.count, "How many per end")->capture_default_str();
    axisCmd->add_option("--morphology", axis.morphology, "auto (from vocabulary) or ru")
        ->capture_default_str();
    axisCmd->callback([&] {
        exitCode = WordsCli::Axis(std::cout, std::cerr, axis);
    });

    // CLI11_PARSE cannot be used here: the subcommand callbacks run inside
    // parse(), and the macro's catch covers only CLI::ParseError.
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& error) {
        return app.exit(error);
    }

    return exitCode;
}
