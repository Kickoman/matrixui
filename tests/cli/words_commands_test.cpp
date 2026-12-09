#include <doctest/doctest.h>

#include "cli/words/commands.h"
#include "cli/words/options.h"

#include "core/lib/file_stream.h"
#include "core/words/data/embeddings.h"
#include "core/words/data/subwords.h"
#include "tests/support/fixtures.h"
#include "tests/support/temp_dir.h"

#include <filesystem>
#include <iterator>
#include <sstream>
#include <string>

TEST_CASE("Markov generates from raw text and rejects conflicting or incomplete inputs") {
    Tests::TempDir dir;
    WordsCli::MarkovOptions options;
    options.source.input = dir.write("corpus.txt", "чай.\nУтро");
    options.count = 1;
    options.generation.start = "чай.";
    options.generation.trace = true;

    std::ostringstream out, err;
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kSuccess);
    CHECK(err.str().empty());
    CHECK(out.str().starts_with("чай. Утро\n"));
    CHECK(out.str().find("[\"чай\", \".\"] -> \"Утро\" (\"Утро\": 1)") != std::string::npos);
    CHECK(out.str().find("stopped: no continuation") != std::string::npos);

    out.str("");
    options.generation.start = "кофе.";
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("unknown Markov start token") != std::string::npos);
    CHECK(out.str().empty());

    err.str("");
    options.source.vocabulary = dir.file("built.voc");
    options.source.corpus = dir.file("built.cor");
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("provide --input-file or both --vocabulary and --corpus") != std::string::npos);

    err.str("");
    options.source.input.clear();
    options.source.corpus.clear();
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("provide --input-file or both --vocabulary and --corpus") != std::string::npos);
}

TEST_CASE("BuildMarkov saves a model that generates without the original corpus") {
    Tests::TempDir dir;
    const auto text = dir.write("corpus.txt", "пью чай.\nУтро пью чай. Вечер");
    const auto model = dir.file("model.markov");
    WordsCli::BuildMarkovOptions build;
    build.source.order = 3;
    build.output = model;
    std::ostringstream out, err;
    SUBCASE("raw text") {
        build.source.input = text;
        REQUIRE(WordsCli::BuildMarkov(out, err, build) == WordsCli::kSuccess);
    }
    SUBCASE("encoded corpus") {
        WordsCli::BuildVocabularyOptions vocabulary;
        vocabulary.input = text;
        vocabulary.output = dir.file("built.voc");
        vocabulary.minCount = 1;
        REQUIRE(WordsCli::BuildVocabulary(out, err, vocabulary) == WordsCli::kSuccess);

        WordsCli::BuildCorpusOptions corpus;
        corpus.input = text;
        corpus.vocabulary = vocabulary.output;
        corpus.output = dir.file("built.cor");
        REQUIRE(WordsCli::BuildCorpus(out, err, corpus) == WordsCli::kSuccess);

        build.source.vocabulary = vocabulary.output;
        build.source.corpus = corpus.output;
        REQUIRE(WordsCli::BuildMarkov(out, err, build) == WordsCli::kSuccess);
        REQUIRE(std::filesystem::remove(corpus.output));
        REQUIRE(std::filesystem::remove(vocabulary.output));
    }
    REQUIRE(std::filesystem::remove(text));
    CHECK(err.str().empty());
    CHECK(out.str().find("saved Markov model") != std::string::npos);

    WordsCli::MarkovOptions options;
    options.model = model;
    options.generation.start = "пью чай.";
    options.generation.trace = true;
    options.count = 1;
    out.str("");
    REQUIRE(WordsCli::Markov(out, err, options) == WordsCli::kSuccess);
    CHECK(out.str().find(R"(["пью", "чай", "."])") != std::string::npos);

    options.generation.start.clear();
    options.generation.startMode = Words::MarkovStartMode::Sentence;
    out.str("");
    REQUIRE(WordsCli::Markov(out, err, options) == WordsCli::kSuccess);
    CHECK(out.str().starts_with("Утро пью чай."));

    options.generation.start = "пью чай.";
    out.str("");
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("--start-at sentence cannot be combined with --start") != std::string::npos);
    CHECK(out.str().empty());
    err.str("");
    options.generation.start.clear();

    options.generation.maxTokens = 3;
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("token limit must be greater than the order") != std::string::npos);

    err.str("");
    options.source.order = 2;
    CHECK(WordsCli::Markov(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("--model cannot be combined") != std::string::npos);
}

TEST_CASE("BuildMarkov preserves an input or existing model on failure") {
    Tests::TempDir dir;
    const auto text = dir.write("corpus.txt", "a b c");
    const auto model = dir.write("model.markov", "previous data");
    WordsCli::BuildMarkovOptions build;
    build.source.input = text;

    std::ostringstream out, err;
    build.output = text;
    CHECK(WordsCli::BuildMarkov(out, err, build) == WordsCli::kFailure);
    CHECK(err.str().find("output file is also an input") != std::string::npos);

    build.output = model;
    build.source.order = 3;
    CHECK(WordsCli::BuildMarkov(out, err, build) == WordsCli::kFailure);
    CHECK(Io::ReadFile(model, [](std::istream& in) {
        std::string contents;
        std::getline(in, contents);
        return contents;
    }) == "previous data");
    CHECK(out.str().empty());

    build.source.order = 1;
    REQUIRE(WordsCli::BuildMarkov(out, err, build) == WordsCli::kSuccess);
    CHECK(Io::ReadFile(model, Words::MarkovModel::Load, std::ios::binary).getOrder() == 1);
}

TEST_CASE("LoadVocabulary maps an unreadable file to the failure code") {
    Tests::TempDir dir;
    WordsCli::LoadVocabularyOptions options;
    options.input = dir.file("absent.voc");

    std::ostringstream out, err;
    CHECK(WordsCli::LoadVocabulary(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().rfind("error: ", 0) == 0);
    CHECK(out.str().empty());
}

TEST_CASE("LoadVocabulary rejects a file that is not a vocabulary") {
    Tests::TempDir dir;
    WordsCli::LoadVocabularyOptions options;
    options.input = dir.write("junk.voc", "junk");

    std::ostringstream out, err;
    CHECK(WordsCli::LoadVocabulary(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().find("error: Not a vocabulary file") != std::string::npos);
}

TEST_CASE("BuildVocabulary reports an unwritable output path") {
    Tests::TempDir dir;
    WordsCli::BuildVocabularyOptions options;
    options.input = dir.write("corpus.txt", "a a a b b c\n");
    options.output = dir.file("no-such-dir") / "built.voc";

    std::ostringstream out, err;
    CHECK(WordsCli::BuildVocabulary(out, err, options) == WordsCli::kFailure);
    CHECK(err.str().rfind("error: ", 0) == 0);
}

TEST_CASE("BuildVocabulary reports pruning when it happens") {
    Tests::TempDir dir;
    WordsCli::BuildVocabularyOptions options;
    options.input = dir.write("dump.txt", "a a a a a a a a a a w1 w2 w3 w4 w5 w6\n");
    options.output = dir.file("built.voc");
    options.minCount = 1;
    options.pruneThreshold = 4;

    std::ostringstream out, err;
    CHECK(WordsCli::BuildVocabulary(out, err, options) == WordsCli::kSuccess);
    CHECK(out.str().find("Pruned 1 times (final min-reduce 1)") != std::string::npos);
}

TEST_CASE("Train honours the corpus storage option") {
    Tests::TempDir dir;
    const auto text = dir.write("dump.txt", Tests::ToyCorpusText());

    WordsCli::BuildVocabularyOptions buildVocabulary;
    buildVocabulary.input = text;
    buildVocabulary.output = dir.file("built.voc");
    buildVocabulary.minCount = 1;

    WordsCli::BuildCorpusOptions buildCorpus;
    buildCorpus.input = text;
    buildCorpus.output = dir.file("built.cor");
    buildCorpus.vocabulary = buildVocabulary.output;

    std::ostringstream out, err;
    REQUIRE(WordsCli::BuildVocabulary(out, err, buildVocabulary) == WordsCli::kSuccess);
    REQUIRE(WordsCli::BuildCorpus(out, err, buildCorpus) == WordsCli::kSuccess);

    WordsCli::TrainOptions train;
    train.vocabulary = buildVocabulary.output;
    train.corpus = buildCorpus.output;
    train.output = dir.file("emb.bin");
    train.corpusStorage = "mmap";
    train.config.model.dim = 4;
    train.config.train.epochs = 1;
    train.config.train.threads = 1;

    std::ostringstream trainOut, trainErr;
    CHECK(WordsCli::Train(trainOut, trainErr, train) == WordsCli::kSuccess);
    CHECK(trainErr.str().empty());
    CHECK(trainOut.str().find("corpus storage: mapped") != std::string::npos);
}

TEST_CASE("Train rejects an unknown corpus storage name") {
    WordsCli::TrainOptions train;
    train.corpusStorage = "bogus";

    std::ostringstream out, err;
    CHECK(WordsCli::Train(out, err, train) == WordsCli::kFailure);
    CHECK(err.str().find("error: unknown corpus storage") != std::string::npos);
}

TEST_CASE("Inspect summarises a small text file") {
    Tests::TempDir dir;
    WordsCli::InspectOptions options;
    options.input = dir.write("corpus.txt", "the cat sat on the mat\n");

    std::ostringstream out, err;
    CHECK(WordsCli::Inspect(out, err, options) == WordsCli::kSuccess);
    CHECK(err.str().empty());
    CHECK_FALSE(out.str().empty());
}

TEST_CASE("Neighbours refuses embeddings whose row count is not the vocabulary size") {
    Tests::TempDir dir;
    const auto text = dir.write("dump.txt", Tests::ToyCorpusText());

    WordsCli::BuildVocabularyOptions buildVocabulary;
    buildVocabulary.input = text;
    buildVocabulary.output = dir.file("built.voc");
    buildVocabulary.minCount = 1;

    std::ostringstream out, err;
    REQUIRE(WordsCli::BuildVocabulary(out, err, buildVocabulary) == WordsCli::kSuccess);

    // A matrix with the wrong number of rows -- what feeding the n-gram half of
    // a subword model to a query would look like.
    Words::Embeddings mismatched(99, 4);
    mismatched.initializeZero();
    std::ostringstream bytes;
    Words::Embeddings::Save(bytes, mismatched);

    WordsCli::NeighboursOptions neighbours;
    neighbours.vocabulary = buildVocabulary.output;
    neighbours.embeddings = dir.write("emb.bin", bytes.str());
    neighbours.word = "a";

    std::ostringstream queryOut, queryErr;
    CHECK(WordsCli::Neighbours(queryOut, queryErr, neighbours) == WordsCli::kFailure);
    CHECK(queryErr.str().find("99 rows but the vocabulary has 6 words") != std::string::npos);
}

TEST_CASE("Train writes n-gram vectors beside the embeddings when buckets are asked for") {
    Tests::TempDir dir;
    const auto text = dir.write("dump.txt", Tests::ToyCorpusText());

    WordsCli::BuildVocabularyOptions buildVocabulary;
    buildVocabulary.input = text;
    buildVocabulary.output = dir.file("built.voc");
    buildVocabulary.minCount = 1;

    WordsCli::BuildCorpusOptions buildCorpus;
    buildCorpus.input = text;
    buildCorpus.output = dir.file("built.cor");
    buildCorpus.vocabulary = buildVocabulary.output;

    std::ostringstream out, err;
    REQUIRE(WordsCli::BuildVocabulary(out, err, buildVocabulary) == WordsCli::kSuccess);
    REQUIRE(WordsCli::BuildCorpus(out, err, buildCorpus) == WordsCli::kSuccess);

    WordsCli::TrainOptions train;
    train.vocabulary = buildVocabulary.output;
    train.corpus = buildCorpus.output;
    train.output = dir.file("emb.bin");
    train.config.model.dim = 4;
    train.config.model.buckets = 500;
    train.config.train.epochs = 1;
    train.config.train.threads = 1;

    std::ostringstream trainOut, trainErr;
    REQUIRE(WordsCli::Train(trainOut, trainErr, train) == WordsCli::kSuccess);
    CHECK(trainOut.str().find("subwords: n 3..6, 500 buckets") != std::string::npos);

    const auto subwordPath = dir.file("emb.bin.sub");
    REQUIRE(std::filesystem::exists(subwordPath));

    // The .emb still holds one row per word; the buckets live in the sidecar.
    const auto embeddings = Io::ReadFile(train.output,
        [](std::istream& in) { return Words::Embeddings::Load(in); }, std::ios::binary);
    CHECK(embeddings.getWords() == 6);

    const auto subwords = Io::ReadFile(subwordPath,
        [](std::istream& in) { return Words::SubwordVectors::Load(in); }, std::ios::binary);
    CHECK(subwords.getBuckets() == 500);
    CHECK(subwords.getDim() == 4);
    CHECK(subwords.getVectors().getWords() == 500);
}

TEST_CASE("Train writes no n-gram file when subwords are off") {
    Tests::TempDir dir;
    const auto text = dir.write("dump.txt", Tests::ToyCorpusText());

    WordsCli::BuildVocabularyOptions buildVocabulary;
    buildVocabulary.input = text;
    buildVocabulary.output = dir.file("built.voc");
    buildVocabulary.minCount = 1;

    WordsCli::BuildCorpusOptions buildCorpus;
    buildCorpus.input = text;
    buildCorpus.output = dir.file("built.cor");
    buildCorpus.vocabulary = buildVocabulary.output;

    std::ostringstream out, err;
    REQUIRE(WordsCli::BuildVocabulary(out, err, buildVocabulary) == WordsCli::kSuccess);
    REQUIRE(WordsCli::BuildCorpus(out, err, buildCorpus) == WordsCli::kSuccess);

    WordsCli::TrainOptions train;
    train.vocabulary = buildVocabulary.output;
    train.corpus = buildCorpus.output;
    train.output = dir.file("emb.bin");
    train.config.model.dim = 4;
    train.config.train.epochs = 1;
    train.config.train.threads = 1;

    std::ostringstream trainOut, trainErr;
    REQUIRE(WordsCli::Train(trainOut, trainErr, train) == WordsCli::kSuccess);
    CHECK(trainOut.str().find("subwords") == std::string::npos);
    CHECK_FALSE(std::filesystem::exists(dir.file("emb.bin.sub")));
}

TEST_CASE("Preparation preserves stdout and publishes complete files with opt-in progress") {
    Tests::TempDir dir;
    WordsCli::BuildVocabularyOptions vocabulary;
    vocabulary.input = dir.write("input.txt", "a a b a b c");
    vocabulary.output = dir.file("output.voc");
    vocabulary.minCount = 1;
    std::ostringstream quietOut, quietErr;
    REQUIRE(WordsCli::BuildVocabulary(quietOut, quietErr, vocabulary) == WordsCli::kSuccess);
    CHECK(quietErr.str().empty());

    vocabulary.threads = 2;
    vocabulary.progress = true;
    std::ostringstream out, err;
    REQUIRE(WordsCli::BuildVocabulary(out, err, vocabulary) == WordsCli::kSuccess);
    CHECK(out.str() == quietOut.str());
    CHECK(err.str().starts_with("Processing text 0%\n"));
    CHECK(err.str().find("Forming vocabulary\nWriting vocabulary\nComplete\n") != std::string::npos);

    WordsCli::BuildCorpusOptions corpus;
    corpus.input = vocabulary.input;
    corpus.vocabulary = vocabulary.output;
    corpus.output = dir.write("output.cor", "old corpus");
    corpus.threads = 2;
    corpus.progress = true;
    err.str("");
    REQUIRE(WordsCli::BuildCorpus(out, err, corpus) == WordsCli::kSuccess);
    CHECK(err.str().find("Finalizing corpus\nOpening corpus\nComplete\n") != std::string::npos);

    const auto read = [](const auto& path) {
        return Io::ReadFile(path, [](std::istream& in) {
            return std::string(std::istreambuf_iterator<char>(in), {});
        }, std::ios::binary);
    };
    const auto savedCorpus = read(corpus.output);
    const auto savedVocabulary = read(corpus.vocabulary);
    err.str("");
    corpus.input = dir.file("missing.txt");
    CHECK(WordsCli::BuildCorpus(out, err, corpus) == WordsCli::kFailure);
    CHECK(err.str().find("Complete") == std::string::npos);
    CHECK(read(corpus.output) == savedCorpus);
    for (const auto& entry : std::filesystem::directory_iterator(corpus.output.parent_path())) {
        CHECK_FALSE(entry.path().filename().string().starts_with(".words-"));
    }
    corpus.input = vocabulary.input;
    corpus.output = corpus.vocabulary;
    CHECK(WordsCli::BuildCorpus(out, err, corpus) == WordsCli::kFailure);
    CHECK(read(corpus.vocabulary) == savedVocabulary);
}
