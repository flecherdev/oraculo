add_library(oraculo_example_quant_plugin SHARED quant_plugin.c)
target_include_directories(oraculo_example_quant_plugin PRIVATE ${CMAKE_SOURCE_DIR}/include)
# No link to oraculo lib — pure C ABI, no dependencies needed
set_target_properties(oraculo_example_quant_plugin PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
)
