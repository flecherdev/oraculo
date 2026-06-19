add_executable(test_oraculo
    test_agent.cpp
    test_skill.cpp
    test_orchestrator.cpp
    test_memory.cpp
    test_modelhub.cpp
    test_plugin.cpp
    test_metrics.cpp
    test_cuda.cpp
    test_serve.cpp
    test_integration.cpp
)

target_link_libraries(test_oraculo PRIVATE oraculo GTest::gtest GTest::gtest_main)
target_include_directories(test_oraculo PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_oraculo PRIVATE
    ORACULO_TEST_PLUGIN_DIR="${CMAKE_BINARY_DIR}/plugins")

add_test(NAME oraculo_tests COMMAND test_oraculo)
