// Funkcyi — JNI marshalling only. The logic is Mobile::FunctionsSession.

#include "jni_util.h"
#include "mobile_core.h"

#include "core/lib/file_stream.h"

#include <cstdint>
#include <vector>

namespace {

Mobile::FunctionsSession* AsSession(const jlong handle) {
    return reinterpret_cast<Mobile::FunctionsSession*>(handle);
}

std::vector<double> ReadDoubles(JNIEnv* env, jdoubleArray array) {
    const jsize length = array != nullptr ? env->GetArrayLength(array) : 0;
    std::vector<double> values(static_cast<std::size_t>(length));
    if (length > 0) {
        env->GetDoubleArrayRegion(array, 0, length, values.data());
    }
    return values;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_functionsCreate(
    JNIEnv* env,
    jobject,
    jdoubleArray xsArray,
    jdoubleArray ysArray,
    jint population,
    jint tournament,
    jstring operatorsText,
    jint depth,
    jint randomCount,
    jlong seed
) {
    return Jni::Guarded(env, [&]() -> jlong {
        Mobile::FunctionsSession::Options options;
        options.population = static_cast<std::size_t>(population > 0 ? population : 0);
        options.tournament = static_cast<std::size_t>(tournament > 0 ? tournament : 0);
        options.operators = Jni::ToStdString(env, operatorsText);
        options.depth = static_cast<std::size_t>(depth > 0 ? depth : 0);
        options.randomCount = static_cast<std::size_t>(randomCount > 0 ? randomCount : 0);
        options.seed = static_cast<std::uint64_t>(seed);

        auto session = Mobile::FunctionsSession::Create(
            ReadDoubles(env, xsArray),
            ReadDoubles(env, ysArray),
            options);
        return reinterpret_cast<jlong>(session.release());
    });
}

JNIEXPORT void JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_functionsClose(JNIEnv*, jobject, jlong handle) {
    delete AsSession(handle);
}

/**
 * Runs `epochs` generations and reports the state afterwards:
 * { epoch, unique, total, top[{expr,err,rank}], x0, x1, curve[], log }.
 */
JNIEXPORT jstring JNICALL
Java_com_kickoman_matrixgui_core_NativeCore_functionsRunEpochs(
    JNIEnv* env,
    jobject,
    jlong handle,
    jint epochs,
    jint top,
    jboolean withLog
) {
    return Jni::Guarded(env, [&]() -> jstring {
        auto* session = AsSession(handle);
        if (session == nullptr) {
            throw Io::Error("no regression session is running");
        }
        const auto answer = session->runEpochs(
            epochs,
            static_cast<std::size_t>(top > 0 ? top : 10),
            withLog == JNI_TRUE);
        return Jni::ToJString(env, answer);
    });
}

}  // extern "C"
