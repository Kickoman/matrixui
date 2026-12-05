cmake_minimum_required(VERSION 3.22)

project(matrixgui_bridge LANGUAGES CXX)

# This file lives at <matrixui>/android/app/src/main/cpp, so five levels up is
# the checkout root that carries core/, cli/ and the eigen submodule.
get_filename_component(MATRIXGUI_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)

if(NOT EXISTS "${MATRIXGUI_ROOT}/core/CMakeLists.txt")
    message(FATAL_ERROR
        "MatrixGui core not found at ${MATRIXGUI_ROOT}. The android/ project expects to sit "
        "in the MatrixGui checkout root.")
endif()
if(NOT EXISTS "${MATRIXGUI_ROOT}/eigen/Eigen/Dense")
    message(FATAL_ERROR
        "The eigen submodule is empty. Run: git submodule update --init")
endif()

# Only the compute libraries — no Qt, no CLI binaries, no doctest.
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

add_library(matrixgui_bridge SHARED
    digit_preprocess.cpp
    mobile_core.cpp
    recognizer_bridge.cpp
    words_bridge.cpp
    functions_bridge.cpp
)

target_link_libraries(matrixgui_bridge PRIVATE
    matrixgui_nn
    matrixgui_matrix
    matrixgui_words
    matrixgui_functions
    matrixgui_core_lib
    matrixgui_contrib
    matrixgui_base
    log
)

# 16 KB page alignment — required for apps targeting Android 15 and later.
target_link_options(matrixgui_bridge PRIVATE "-Wl,-z,max-page-size=16384")
