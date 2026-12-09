set(rus ${CMAKE_CURRENT_SOURCE_DIR}/lang-rus)
set(libdict ${rus}/libdict)
set(gen ${CMAKE_CURRENT_BINARY_DIR}/dictionary)

add_library(matrixgui_moonycode STATIC
    moonycode/xlat/one_one.cpp
    moonycode/xlat/utf16_lo.cpp
    moonycode/xlat/utf16_up.cpp
    moonycode/xlat/utf16win.cpp
    moonycode/xlat/win_dos.cpp
    moonycode/xlat/win_iso.cpp
    moonycode/xlat/win_koi.cpp
    moonycode/xlat/win_mac.cpp
)
add_executable(matrixgui_morph_tfc utils/tfc/ftable.cpp utils/tfc/gramap.cpp utils/tfc/tfc.cpp)
add_executable(matrixgui_morph_makeich ${libdict}/tools/makeich/makeich.cpp)
add_executable(matrixgui_morph_buildic
    ${libdict}/tools/buildic/lresolve.cpp
    ${libdict}/tools/buildic/makerus.cpp
    ${libdict}/tools/buildic/mtables.cpp
)
foreach(generator IN ITEMS matrixgui_morph_tfc matrixgui_morph_makeich matrixgui_morph_buildic)
    target_include_directories(${generator} PRIVATE . ${rus})
    target_compile_definitions(${generator} PRIVATE NAMESPACE=libmorph::rus)
    target_link_libraries(${generator} PRIVATE matrixgui_moonycode)
    set_target_properties(${generator} PROPERTIES CXX_STANDARD 17)
endforeach()

file(GLOB_RECURSE tables CONFIGURE_DEPENDS ${rus}/tables/*.tf ${rus}/tables/*.mx)
file(GLOB dictionaries CONFIGURE_DEPENDS ${rus}/dict/*.dic)
set(dictionary_sources
    ${gen}/classmap.cpp
    ${gen}/stemtree.cpp
    ${gen}/lidstree.cpp
    ${gen}/flexTree.cpp
    ${gen}/mixTypes.cpp
    ${gen}/mxTables.cpp
)
add_custom_command(
    OUTPUT ${dictionary_sources}
    BYPRODUCTS ${gen}/flex.btf ${gen}/flex.sym ${gen}/mix.bmx ${gen}/mix.sym ${gen}/unknown.txt
    COMMAND ${CMAKE_COMMAND} -E make_directory ${gen}
    COMMAND matrixgui_morph_tfc -lang:rus ${rus}/tables/flextabs.tf ${gen}/flex.btf ${gen}/flex.sym
    COMMAND matrixgui_morph_makeich ${rus}/tables/mtables.mx ${gen}/mix.bmx ${gen}/mix.sym
    COMMAND matrixgui_morph_buildic -flex-table=${gen}/flex.btf -flex-index=${gen}/flex.sym
        -intr-table=${gen}/mix.bmx -intr-index=${gen}/mix.sym
        -target-dir=${gen} -unknown=${gen}/unknown.txt -namespace=libmorph::rus ${dictionaries}
    DEPENDS matrixgui_morph_tfc matrixgui_morph_makeich matrixgui_morph_buildic ${tables} ${dictionaries}
    VERBATIM
)
add_library(matrixgui_morphrus STATIC
    ${libdict}/mlmamain.cpp
    ${libdict}/lemmatize.cpp
    ${libdict}/buildform.cpp
    ${rus}/chartype.cpp
    xmorph/capsheme.cpp
    xmorph/buildforms.cpp
    ${dictionary_sources}
)
set_target_properties(matrixgui_moonycode matrixgui_morphrus PROPERTIES CXX_STANDARD 17)
target_compile_definitions(matrixgui_morphrus PRIVATE NAMESPACE=libmorph::rus)
target_include_directories(matrixgui_morphrus SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(matrixgui_morphrus PRIVATE ${libdict})
target_link_libraries(matrixgui_morphrus PRIVATE matrixgui_moonycode)
