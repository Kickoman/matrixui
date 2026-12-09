# Python bindings

The `matrixui` package runs prepared MatrixUI models inside the Python process.
The C++ model is loaded once per Python object and reused across calls.

## Install

From a MatrixUI checkout on Linux, use CPython 3.10 or later, the matching
Python development headers, and a C++20 toolchain with `std::format` support
such as GCC 13 with its standard library. CMake builds the extension with
pybind11 from `contrib/pybind11`. NumPy is installed as a runtime dependency.

```bash
git submodule update --init eigen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -c 'import matrixui; print(matrixui.__file__)'
```

If needed, select a compiler at build time with `CXX=g++-13 python -m pip install .`.
The package build links Core statically and runs without Qt or the CLI binaries.
Use the existing CLI or GUI to prepare the model files. Paths can be strings
or `pathlib.Path` objects. File and model loading errors raise `ModelLoadError`,
a subclass of `OSError`. Invalid query parameters such as an unknown Markov start
or a classifier input with the wrong shape raise `ValueError`.

## Generate text with Markov

Prepare a model using the [Words CLI](words.md#markov-text-generation).

```bash
MatrixGui_words buildmarkov --input-file corpus.txt --order 2 --output-file corpus-o2.markov
```

```python
from pathlib import Path

from matrixui import MarkovModel

model = MarkovModel.load(Path("corpus-o2.markov"))
result = model.generate(seed=42, max_tokens=40, trace=True)
print(result.text)
print(result.tokens)
print(result.stop_reason)

for step in result.steps:
    print(step.context, step.selected, [(c.token, c.count) for c in step.candidates])
```

`max_tokens` must exceed `model.order`. Supply `start="..."` for an explicit
context of exactly `model.order` tokens, or select `start_at="sentence"` for a
sentence start in a corpus with punctuation. The default `start_at="random"`
uses a random context when no explicit start is supplied. The same seed and
options reproduce the same sequence. Generation can stop early with
`MarkovStopReason.NO_CONTINUATION`.

## Query word embeddings

Use the vocabulary and vectors from the same [Words training run](words.md).
The optional `subwords` argument points to its `.sub` file and enables
vector lookup and neighbour queries for words outside the vocabulary.

A vocabulary built with `--text-profile ru-lemma-v1` enables Russian
morphology automatically. For a vocabulary produced without the lemma
profile, pass `morphology="ru"` to `EmbeddingModel.load`. Exact matches
still take priority. `vector`, `nearest`, `analogy`, and `expression`
resolve Russian word forms with the same dictionary as Words CLI.

```python
from matrixui import EmbeddingModel

model = EmbeddingModel.load("built.voc", "emb.bin", subwords="emb.bin.sub")
embedding = model.vector("king")
print(embedding.shape, embedding.dtype)  # (model.dimension,), float32

print(model.nearest("king", top_k=5))
print(model.analogy("man", "king", "woman", top_k=5))

result = model.expression("king - man + woman", top_k=5)
print(result.cos_add)
print(result.cos_mul)
```

Each ranked list contains `(word, score)` tuples in descending score order.
`vector(word)` returns a copy of the word's normalized vector as a
one-dimensional NumPy array. A nonzero vector has unit L2 norm. If word
lookup finds no vocabulary entry, it composes a vector from the loaded
n-grams using the same token as `nearest` and normalizes it. If the word has
no available vector, it raises `ValueError`.

`analogy(a, b, c)` queries `b - a + c`. `cos_mul` is available for expressions
with analogy shape and is an empty list for other expressions. Omit
`subwords` for models trained without n-grams.

## Look up Russian lemmas

`russian_lemmas` uses libmorph directly through Core. It takes one word and
returns the distinct dictionary lemmas as a list, without loading a model.

```python
from matrixui import russian_lemmas

print(russian_lemmas("машинами"))  # ['машина']
print(russian_lemmas("стали"))    # ['сталь', 'стать']
```

An unrecognized word returns an empty list. Input that yields zero or
multiple tokens raises `ValueError`. The function requires a build with
`BUILD_RUS_MORPH=ON` and raises `RuntimeError` when the dictionary is disabled.

## Run a classifier

Load a classifier's `.wgt` file. `predict` takes one flat feature vector and
returns a NumPy array with one score per class, in class order. For the image
[classifier](classifier.md), pass pixels in row-major order with the same
dimensions used to train the network. The CLI represents white as `0.0`
and black as `1.0`.

```python
import numpy as np

from matrixui import Classifier

classifier = Classifier.load("digits.wgt")
features = np.zeros(classifier.input_size, dtype=np.float64)  # white image
scores = classifier.predict(features)
print(int(scores.argmax()))
```

## Generate an image with GAN

Supply the class count and image shape used when training the
[generator](gan.md). `generate` returns the raw output as a two-dimensional
NumPy array with shape `(height, width)`. The optional seed fixes the sample
for repeated calls on the same build.

```python
from matrixui import GanGenerator

generator = GanGenerator.load("generator.wgt", num_classes=10, image_shape=(28, 28))
image = generator.generate(7, seed=42)
print(image.shape)
```

## Evaluate a formula

Pass the text of an expression, for example one produced by
[`MatrixGui_functions`](../cli/functions/README.md). Python supplies variable
values as a dictionary. Core treats omitted variables as zero.

```python
from matrixui import Expression

formula = Expression("2*x + y")
print(formula.evaluate({"x": 3, "y": 4}))  # 10.0
print(formula.evaluate({"x": 5, "y": 2}))  # 12.0
```

## Run the binding tests

With the same virtual environment active, use CMake 3.18 or later and a
supported compiler to build with the binding and test options enabled.

```bash
python -m pip install numpy
cmake -S . -B build-python -DBUILD_GUI=OFF -DBUILD_PYTHON=ON -DBUILD_TESTS=ON \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build build-python
ctest --test-dir build-python --output-on-failure
```
