add_library(matrixgui_words ${MATRIXGUI_LIB_TYPE}
    config.cpp

    data/inspect.cpp
    data/vocabulary.cpp
    data/subwords.cpp
    data/corpus.cpp
    data/embeddings.cpp

    train/subsampler.cpp
    train/negativesampler.cpp
    train/model.cpp
    train/trainer.cpp

    query/similarity.cpp
    query/expressions.cpp
    query/queries.cpp
    query/evaluate.cpp

    markov/model.cpp
    markov/model_io.cpp
    markov/tokenization.cpp
    markov/transition_counts.cpp

    report/inspect_report.cpp
    report/markov_report.cpp
    report/query_report.cpp
    report/evaluate_report.cpp
    report/train_report.cpp
)

target_link_libraries(matrixgui_words PUBLIC
    matrixgui_base
    matrixgui_core_lib
    matrixgui_contrib
)
