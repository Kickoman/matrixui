find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
set(PYBIND11_INSTALL OFF)
set(PYBIND11_TEST OFF)
add_subdirectory("${PROJECT_SOURCE_DIR}/contrib/pybind11" pybind11 EXCLUDE_FROM_ALL)

pybind11_add_module(_core module.cpp embeddings.cpp neural.cpp)
target_link_libraries(_core PRIVATE
    matrixgui_words
    matrixgui_nn
    matrixgui_generator
    matrixgui_functions
)

set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/matrixui
)
configure_file(matrixui/__init__.py matrixui/__init__.py COPYONLY)
install(TARGETS _core LIBRARY DESTINATION matrixui)
install(FILES "${PROJECT_SOURCE_DIR}/contrib/pybind11/LICENSE"
    DESTINATION matrixui/licenses RENAME pybind11.txt
)

if(BUILD_RUS_MORPH)
    install(FILES "${PROJECT_SOURCE_DIR}/contrib/libmorph/LICENSE"
        DESTINATION matrixui/licenses RENAME libmorph.txt)
    install(FILES "${PROJECT_SOURCE_DIR}/contrib/libmorph/moonycode/LICENSE"
        DESTINATION matrixui/licenses RENAME moonycode.txt)
endif()

if(BUILD_TESTS)
    add_test(NAME python_bindings
        COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
            "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/python/test_matrixui.py"
            "$<TARGET_FILE:MatrixGui_words>" "$<TARGET_FILE:MatrixGui_headless>"
    )
endif()
