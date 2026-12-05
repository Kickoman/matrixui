// Słovy — JNI marshalling only. The logic is Mobile::WordsModel.

#include "jni_util.h"
#include "mobile_core.h"

#include "core/lib/file_stream.h"

#include <string>

namespace {

Mobile::WordsModel* AsModel(const jlong handle) {
    return reinterpret_cast<Mobile::WordsModel*>(handle);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_wordsOpen(
    JNIEnv* env,
    jobject,
    jstring vocabularyPath,
    jstring embeddingsPath
) {
    return Jni::Guarded(env, [&]() -> jlong {
        auto model = Mobile::WordsModel::Open(
            Jni::ToStdString(env, vocabularyPath),
            Jni::ToStdString(env, embeddingsPath));
        return reinterpret_cast<jlong>(model.release());
    });
}

JNIEXPORT void JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_wordsClose(JNIEnv*, jobject, jlong handle) {
    delete AsModel(handle);
}

JNIEXPORT jstring JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_wordsInfo(JNIEnv* env, jobject, jlong handle) {
    auto* model = AsModel(handle);
    return Jni::ToJString(env, model != nullptr ? model->info() : std::string());
}

/**
 * mode 0 = Susiedzi, 1 = Vyraz, 2 = Vość, 3 = Lišni, 4 = the standard battery.
 * Returns a JSON envelope: { ok, message, caption, scale, rows[{word,score}], log }.
 */
JNIEXPORT jstring JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_wordsQuery(
    JNIEnv* env,
    jobject,
    jlong handle,
    jint mode,
    jstring queryText,
    jint count,
    jint restrictTo
) {
    return Jni::Guarded(env, [&]() -> jstring {
        auto* model = AsModel(handle);
        if (model == nullptr) {
            throw Io::Error("no embeddings are loaded");
        }
        if (mode < 0 || mode > static_cast<jint>(Mobile::WordsModel::Mode::Battery)) {
            throw Io::Error("unknown query mode: " + std::to_string(mode));
        }
        const auto answer = model->query(
            static_cast<Mobile::WordsModel::Mode>(mode),
            Jni::ToStdString(env, queryText),
            static_cast<std::size_t>(count > 0 ? count : 10),
            static_cast<std::size_t>(restrictTo > 0 ? restrictTo : 0));
        return Jni::ToJString(env, answer);
    });
}

}  // extern "C"
