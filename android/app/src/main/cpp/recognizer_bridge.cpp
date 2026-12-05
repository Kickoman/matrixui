// Ličby — JNI marshalling only. The logic is Mobile::Recognizer.

#include "digit_preprocess.h"
#include "jni_util.h"
#include "mobile_core.h"

#include "core/lib/file_stream.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

Mobile::Recognizer* AsRecognizer(const jlong handle) {
    return reinterpret_cast<Mobile::Recognizer*>(handle);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_recognizerOpen(JNIEnv* env, jobject, jstring path) {
    return Jni::Guarded(env, [&]() -> jlong {
        auto recognizer = Mobile::Recognizer::Open(Jni::ToStdString(env, path));
        return reinterpret_cast<jlong>(recognizer.release());
    });
}

JNIEXPORT void JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_recognizerClose(JNIEnv*, jobject, jlong handle) {
    delete AsRecognizer(handle);
}

JNIEXPORT jstring JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_recognizerLayers(JNIEnv* env, jobject, jlong handle) {
    auto* recognizer = AsRecognizer(handle);
    return Jni::ToJString(env, recognizer != nullptr ? recognizer->layers() : std::string());
}

JNIEXPORT jint JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_recognizerClasses(JNIEnv*, jobject, jlong handle) {
    auto* recognizer = AsRecognizer(handle);
    return recognizer != nullptr ? static_cast<jint>(recognizer->classes()) : 0;
}

/**
 * One crossing per prediction: the result packs the class probabilities first,
 * then the 28x28 frame the network saw, so the preview tile in the design shows
 * the real input rather than a second reconstruction of it.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_recognizerPredict(
    JNIEnv* env,
    jobject,
    jlong handle,
    jfloatArray ink,
    jint side
) {
    return Jni::Guarded(env, [&]() -> jfloatArray {
        auto* recognizer = AsRecognizer(handle);
        if (recognizer == nullptr) {
            throw Io::Error("no network is loaded");
        }

        const jsize length = env->GetArrayLength(ink);
        if (side <= 0 || length != side * side) {
            throw Io::Error("the canvas buffer does not match its declared side");
        }

        std::vector<float> canvas(static_cast<std::size_t>(length));
        env->GetFloatArrayRegion(ink, 0, length, canvas.data());

        std::vector<float> frame;
        const std::vector<float> probabilities = recognizer->predict(canvas.data(), side, frame);

        std::vector<float> packed(probabilities.size() + frame.size());
        std::copy(probabilities.begin(), probabilities.end(), packed.begin());
        std::copy(frame.begin(), frame.end(), packed.begin() + probabilities.size());

        jfloatArray result = env->NewFloatArray(static_cast<jsize>(packed.size()));
        if (result == nullptr) {
            throw Io::Error("can't allocate the prediction buffer");
        }
        env->SetFloatArrayRegion(result, 0, static_cast<jsize>(packed.size()), packed.data());
        return result;
    });
}

}  // extern "C"
