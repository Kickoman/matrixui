# Host-side verification for the native bridge. It does not build an APK: it
# compiles the same sources the NDK build compiles (so API misuse against
# core/ shows up without an Android SDK) and runs the preprocessing tests.
#
#   cmake -B build -S android/hostcheck -DMATRIXGUI_ROOT=/path/to/matrixui
#   cmake --build build -j
#   ./build/preprocess_test
cmake_minimum_required(VERSION 3.22)

project(matrixgui_bridge_hostcheck LANGUAGES CXX)

get_filename_component(_default_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(MATRIXGUI_ROOT "${_default_root}" CACHE PATH "MatrixGui checkout root")

if(NOT EXISTS "${MATRIXGUI_ROOT}/core/CMakeLists.txt")
    message(FATAL_ERROR "No core/ under MATRIXGUI_ROOT=${MATRIXGUI_ROOT}")
endif()

set(BUILD_GUI OFF CACHE BOOL "" FORCE)
set(BUILD_CLI OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)

add_subdirectory("${MATRIXGUI_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/matrixgui" EXCLUDE_FROM_ALL)

# The core's directory scope sets its own release flags (-march=native on a host
# build). Eigen's alignment ABI depends on them, so the bridge must compile with
# exactly the same ones: a Matrix allocated on one side and freed on the other
# otherwise corrupts the heap, which is how this was found.
get_directory_property(MATRIXGUI_RELEASE_FLAGS
    DIRECTORY "${MATRIXGUI_ROOT}" DEFINITION CMAKE_CXX_FLAGS_RELEASE)
if(MATRIXGUI_RELEASE_FLAGS)
    set(CMAKE_CXX_FLAGS_RELEASE "${MATRIXGUI_RELEASE_FLAGS}")
endif()

set(BRIDGE_DIR "${CMAKE_CURRENT_LIST_DIR}/../app/src/main/cpp")

# Compile-only check of the JNI translation units: they never call into the JVM
# at load time, so compiling them is what proves the core API usage is right.
find_package(JNI REQUIRED)
add_library(bridge_objects OBJECT
    "${BRIDGE_DIR}/recognizer_bridge.cpp"
    "${BRIDGE_DIR}/words_bridge.cpp"
    "${BRIDGE_DIR}/functions_bridge.cpp"
)
target_include_directories(bridge_objects PRIVATE "${BRIDGE_DIR}" ${JNI_INCLUDE_DIRS})
target_link_libraries(bridge_objects PRIVATE
    matrixgui_nn matrixgui_matrix matrixgui_words matrixgui_functions
    matrixgui_core_lib matrixgui_contrib matrixgui_base
)

add_executable(preprocess_test
    preprocess_test.cpp
    "${BRIDGE_DIR}/digit_preprocess.cpp"
)
target_include_directories(preprocess_test PRIVATE "${BRIDGE_DIR}")
target_link_libraries(preprocess_test PRIVATE matrixgui_base)

# The same logic the JNI bridge calls, driven against real models.
add_executable(bridge_e2e
    bridge_e2e.cpp
    "${BRIDGE_DIR}/digit_preprocess.cpp"
    "${BRIDGE_DIR}/mobile_core.cpp"
)
target_include_directories(bridge_e2e PRIVATE "${BRIDGE_DIR}")
target_link_libraries(bridge_e2e PRIVATE
    matrixgui_nn matrixgui_matrix matrixgui_words matrixgui_functions
    matrixgui_core_lib matrixgui_contrib matrixgui_base
)

enable_testing()
add_test(NAME preprocess COMMAND preprocess_test)
add_test(NAME bridge_e2e COMMAND bridge_e2e)
