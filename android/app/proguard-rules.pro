# The JNI entry points are resolved by name from native code, so the class that
# declares them and its methods must survive shrinking.
-keepclasseswithmembernames,includedescriptorclasses class com.kickoman.matrixgui.core.NativeCore {
    native <methods>;
}
-keep class com.kickoman.matrixgui.core.NativeCore { *; }
