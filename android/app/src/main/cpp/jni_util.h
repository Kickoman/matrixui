#pragma once

#include <jni.h>

#include <exception>
#include <string>
#include <utility>

namespace Jni {

inline std::string ToStdString(JNIEnv* env, jstring value) {
    if (value == nullptr) {
        return {};
    }
    const char* chars = env->GetStringUTFChars(value, nullptr);
    std::string result = chars != nullptr ? std::string(chars) : std::string();
    if (chars != nullptr) {
        env->ReleaseStringUTFChars(value, chars);
    }
    return result;
}

inline jstring ToJString(JNIEnv* env, const std::string& value) {
    return env->NewStringUTF(value.c_str());
}

inline void Throw(JNIEnv* env, const std::string& message) {
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls != nullptr) {
        env->ThrowNew(cls, message.c_str());
    }
}

// Every native entry point goes through this: the core throws std::exception
// (Io::Error, std::runtime_error from the expression parser, ...) and a C++
// exception must never cross the JNI boundary.
template <typename Fn>
auto Guarded(JNIEnv* env, Fn&& body) -> decltype(body()) {
    using Result = decltype(body());
    try {
        return std::forward<Fn>(body)();
    } catch (const std::exception& error) {
        Throw(env, error.what());
    } catch (...) {
        Throw(env, "unknown native error");
    }
    return Result{};
}

}  // namespace Jni
