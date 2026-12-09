import runpy
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from matrixui import (
    Classifier,
    EmbeddingModel,
    Expression,
    GanGenerator,
    MarkovModel,
    MarkovStopReason,
    ModelLoadError,
    russian_lemmas,
)


GOLDEN = Path(__file__).resolve().parents[1] / "golden"


def run(executable, *args):
    return subprocess.check_output([executable, *map(str, args)], encoding="utf-8").strip()


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.workdir = Path(temp.name)

        text = cls.workdir / "markov.txt"
        text.write_text("чай. Утро чай. Утро чай. Вечер", encoding="utf-8")
        cls.markov = cls.workdir / "чай.markov"
        run(WORDS, "buildmarkov", "--input-file", text, "--order", 2, "--output-file", cls.markov)

        text = cls.workdir / "embeddings.txt"
        text.write_text("king queen man woman apple tree river\n" * 100, encoding="utf-8")
        cls.vocabulary = cls.workdir / "model.voc"
        corpus = cls.workdir / "model.cor"
        cls.embeddings = cls.workdir / "model.bin"
        run(WORDS, "buildvoc", "--input-file", text, "--min-count", 1, "--output-file", cls.vocabulary)
        run(WORDS, "buildcor", "--input-file", text, "--vocabulary", cls.vocabulary, "--output-file", corpus)
        run(WORDS, "train", "--vocabulary", cls.vocabulary, "--corpus", corpus, "--output-file", cls.embeddings,
            "--dim", 8, "--epochs", 1, "--threads", 1, "--sample", 0, "--min-n", 3, "--max-n", 6,
            "--buckets", 64)
        cls.subwords = cls.embeddings.with_suffix(".bin.sub")

    def test_markov_matches_cli_and_exposes_trace(self):
        model = MarkovModel.load(self.markov)
        result = model.generate(seed=42, start="чай.", max_tokens=5, trace=True)
        self.assertEqual(model.order, 2)
        self.assertEqual(result.text, run(
            WORDS, "markov", "--model", self.markov, "--seed", 42, "--start", "чай.", "--max-tokens", 5,
            "--count", 1,
        ))
        self.assertEqual(result.stop_reason, MarkovStopReason.TOKEN_LIMIT)
        self.assertEqual(result.tokens[:2], ["чай", "."])
        self.assertEqual(result.steps[0].context, result.tokens[:2])
        self.assertEqual(result.steps[0].selected, result.tokens[2])
        self.assertEqual(sum(candidate.count for candidate in result.steps[0].candidates), 3)
        self.assertEqual(model.generate(seed=42, start_at="sentence").steps, [])
        self.assertEqual(model.generate(seed=42, start="чай.", max_tokens=5).tokens, result.tokens)
        with self.assertRaises(ValueError):
            model.generate(max_tokens=2)

    def test_embeddings_match_cli_and_use_subwords(self):
        model = EmbeddingModel.load(self.vocabulary, self.embeddings, subwords=self.subwords)
        self.assertEqual(model.dimension, 8)
        self.assertEqual(model.vocabulary_size, 7)
        self.assertTrue(model.has_subwords)
        expected = run(WORDS, "neighbours", "--word", "king", "--count", 3, "--vocabulary", self.vocabulary,
                       "--embeddings", self.embeddings)
        scores = model.nearest("king", top_k=3)
        self.assertEqual(len(scores), 3)
        self.assertEqual([(word, f"{score:.4f}") for word, score in scores],
                         [tuple(line.split()) for line in expected.splitlines()[-3:]])
        self.assertEqual(len(model.nearest("kings", top_k=2)), 2)
        self.assertEqual(len(model.analogy("man", "king", "woman", top_k=3)), 3)
        expression = model.expression("king - man + woman", top_k=3)
        self.assertEqual(len(expression.cos_add), 3)
        self.assertEqual(len(expression.cos_mul), 3)
        without_subwords = EmbeddingModel.load(self.vocabulary, self.embeddings)
        with self.assertRaises(ValueError):
            without_subwords.nearest("kings")

    def test_word_vectors_match_cosine_queries(self):
        model = EmbeddingModel.load(self.vocabulary, self.embeddings, subwords=self.subwords)
        for word in ("king", "kings"):
            with self.subTest(word=word):
                vector = model.vector(word)
                self.assertEqual(vector.shape, (model.dimension,))
                self.assertEqual(vector.dtype, np.dtype("float32"))
                self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)
                neighbour, similarity = model.nearest(word, top_k=1)[0]
                self.assertAlmostEqual(float(vector @ model.vector(neighbour)), similarity, places=6)
                vector.fill(0)
                self.assertAlmostEqual(float(np.linalg.norm(model.vector(word))), 1.0, places=6)

        without_subwords = EmbeddingModel.load(self.vocabulary, self.embeddings)
        with self.assertRaises(ValueError):
            without_subwords.vector("kings")

    def test_russian_lemmas(self):
        try:
            lemmas = russian_lemmas("стали")
        except RuntimeError as error:
            if "BUILD_RUS_MORPH=ON" in str(error):
                self.skipTest("Russian dictionary disabled at build time")
            raise

        self.assertCountEqual(lemmas, ["сталь", "стать"])
        self.assertEqual(russian_lemmas(" МАШИНАМИ! "), ["машина"])
        self.assertEqual(russian_lemmas("квантотостерами"), [])
        for text in ("", "машинами стали"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                russian_lemmas(text)

    def test_russian_profiles_and_legacy_lookup(self):
        diagnostic = subprocess.run(
            [WORDS, "analyze", "--word", "стали"], capture_output=True, encoding="utf-8"
        )
        if "BUILD_RUS_MORPH=ON" in diagnostic.stderr:
            self.skipTest("Russian dictionary disabled at build time")
        diagnostic.check_returncode()
        self.assertIn("Token: стали", diagnostic.stdout)
        self.assertIn("Dictionary analyses: 2", diagnostic.stdout)

        text = self.workdir / "russian.txt"
        text.write_text("машина машиной сталь трактор дорога колесо\n" * 60, encoding="utf-8")
        for profile in ("raw", "ru-surface-v1", "ru-lemma-v1"):
            with self.subTest(profile=profile):
                vocabulary = self.workdir / f"{profile}.voc"
                corpus = self.workdir / f"{profile}.cor"
                embeddings = self.workdir / f"{profile}.emb"
                run(WORDS, "buildvoc", "--input-file", text, "--min-count", 1,
                    "--text-profile", profile, "--output-file", vocabulary)
                run(WORDS, "buildcor", "--input-file", text, "--vocabulary", vocabulary,
                    "--output-file", corpus)
                run(WORDS, "train", "--corpus", corpus, "--vocabulary", vocabulary,
                    "--output-file", embeddings, "--dim", 8, "--epochs", 1, "--threads", 1,
                    "--sample", 0, "--buckets", 64)
                query_flags = ()
                model = EmbeddingModel.load(vocabulary, embeddings)
                if profile != "ru-lemma-v1":
                    with self.assertRaises(ValueError):
                        model.nearest("машинами")
                    with self.assertRaises(ValueError):
                        model.vector("машинами")
                    exact_vector = model.vector("машиной")
                    if profile == "ru-surface-v1":
                        np.testing.assert_array_equal(model.vector("МАШИНА!"), model.vector("машина"))
                    model = EmbeddingModel.load(vocabulary, embeddings, morphology="ru")
                    np.testing.assert_array_equal(model.vector("машиной"), exact_vector)
                    query_flags = ("--morphology", "ru")
                np.testing.assert_array_equal(model.vector("машинами"), model.vector("машина"))
                reference = run(WORDS, "neighbours", "--word", "машинами", "--count", 2,
                                "--vocabulary", vocabulary, "--embeddings", embeddings, *query_flags)
                self.assertIn("машинами -> машина", reference)
                scores = model.nearest("машинами", top_k=2)
                self.assertEqual([(word, f"{score:.4f}") for word, score in scores],
                                 [tuple(line.split()) for line in reference.splitlines()[-2:]])
                self.assertTrue(model.expression("машинами + сталь", top_k=2).cos_add)
                if profile != "ru-lemma-v1":
                    self.assertIn("машиной (id", run(
                        WORDS, "neighbours", "--word", "машиной", "--vocabulary", vocabulary,
                        "--embeddings", embeddings, *query_flags))
                else:
                    with_subwords = EmbeddingModel.load(
                        vocabulary, embeddings, subwords=embeddings.with_suffix(".emb.sub"))
                    self.assertEqual(with_subwords.nearest("машинами"), with_subwords.nearest("машина"))
                    word = "КВАНТОТОСТЕРАМИ!"
                    vector = with_subwords.vector(word)
                    np.testing.assert_array_equal(vector, with_subwords.vector("квантотостерами"))
                    neighbour, score = with_subwords.nearest(word, top_k=1)[0]
                    self.assertAlmostEqual(float(vector @ with_subwords.vector(neighbour)), score, places=6)
                    with self.assertRaises(ValueError):
                        with_subwords.vector("машина сталь")

    def test_classifier_matches_cli(self):
        fixture_dir = GOLDEN / "classifier" / "fixtures"
        weights = fixture_dir / "network.wgt"
        image = self.workdir / "input.png"
        pixels = np.arange(64, dtype=np.uint8) * 4
        write_png = runpy.run_path(str(fixture_dir / "make_dataset.py"))["write_png"]
        write_png(image, pixels.tolist(), 8)
        expected = run(CLASSIFIER, "predict", "--network", weights, "--image", image,
                       "--dataset-img-width", 8, "--dataset-img-height", 8)
        model = Classifier.load(weights)
        scores = model.predict((255.0 - pixels) / 255.0)
        self.assertEqual(model.input_size, 64)
        self.assertEqual(model.num_classes, 10)
        self.assertEqual(scores.shape, (10,))
        self.assertAlmostEqual(float(scores.sum()), 1)
        self.assertEqual(int(scores.argmax()), int(expected))
        with self.assertRaises(ValueError):
            model.predict(np.zeros((8, 8)))

    def test_gan_reuses_weights_and_seed(self):
        weights = GOLDEN / "generator" / "fixtures" / "generator.wgt"
        model = GanGenerator.load(weights, num_classes=10, image_shape=(8, 8))
        image = model.generate(7, seed=42)
        self.assertEqual(image.shape, (8, 8))
        self.assertTrue(np.isfinite(image).all())
        self.assertFalse(np.array_equal(image, model.generate(7, seed=43)))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for other in pool.map(lambda _: model.generate(7, seed=42), range(4)):
                np.testing.assert_array_equal(other, image)
        with self.assertRaises(ValueError):
            model.generate(10)
        with self.assertRaises(ValueError):
            GanGenerator.load(weights, num_classes=10, image_shape=(7, 8))

    def test_expression_evaluation(self):
        expression = Expression("2*x + y")
        self.assertEqual(expression.evaluate({"x": 3, "y": 4}), 10)
        self.assertEqual(expression.evaluate({"x": 3}), 6)
        with self.assertRaises(ValueError):
            Expression("2*(x")

    def test_load_errors(self):
        with self.assertRaises(ModelLoadError):
            MarkovModel.load(self.workdir / "missing.markov")
        truncated = self.workdir / "truncated.wgt"
        weights = GOLDEN / "classifier" / "fixtures" / "network.wgt"
        truncated.write_bytes(weights.read_bytes()[:-1])
        with self.assertRaisesRegex(ModelLoadError, "Truncated network weights"):
            Classifier.load(truncated)
        with self.assertRaises(ModelLoadError):
            EmbeddingModel.load(self.vocabulary, self.embeddings, subwords=self.markov)


if __name__ == "__main__":
    WORDS, CLASSIFIER = sys.argv[1:3]
    del sys.argv[1:3]
    unittest.main()
