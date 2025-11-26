cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(libtorch_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find Torch - expects TORCH_DIR or CMAKE_PREFIX_PATH to be set
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Fetch FTXUI for terminal UI
include(FetchContent)
FetchContent_Declare(ftxui
    GIT_REPOSITORY https://github.com/ArthurSonzogni/ftxui
    GIT_TAG v6.1.9
)
FetchContent_MakeAvailable(ftxui)

# Library target
add_library(libtorch_cpp STATIC
    src/tensor_utils.cpp
    src/model.cpp
    src/resnet.cpp
    src/mnist_dataset.cpp
)

target_include_directories(libtorch_cpp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(libtorch_cpp PUBLIC "${TORCH_LIBRARIES}")

# Example executable
add_executable(libtorch_example src/main.cpp)
target_link_libraries(libtorch_example libtorch_cpp)

# MNIST training executable with FTXUI dashboard
add_executable(train_mnist
    src/train_mnist.cpp
    src/training_dashboard.cpp
)
target_link_libraries(train_mnist
    libtorch_cpp
    ftxui::screen
    ftxui::dom
    ftxui::component
)
# Link pthread on non-Windows platforms
if(NOT MSVC)
    target_link_libraries(train_mnist pthread)
endif()

# Copy required DLLs on Windows
if (MSVC)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET libtorch_example
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS}
        $<TARGET_FILE_DIR:libtorch_example>
    )
endif()

# Tests (optional, enabled by default)
option(BUILD_TESTS "Build tests" ON)
if(BUILD_TESTS)
    enable_testing()
    add_executable(test_tensor_utils tests/test_tensor_utils.cpp)
    target_link_libraries(test_tensor_utils libtorch_cpp)
    add_test(NAME test_tensor_utils COMMAND test_tensor_utils)
endif()

# Installation
install(TARGETS libtorch_cpp
    EXPORT libtorch_cpp-targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(DIRECTORY include/ DESTINATION include)

install(EXPORT libtorch_cpp-targets
    FILE libtorch_cpp-targets.cmake
    NAMESPACE libtorch_cpp::
    DESTINATION lib/cmake/libtorch_cpp
)
