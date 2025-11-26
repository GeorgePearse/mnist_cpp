#include "libtorch_cpp/tensor_utils.hpp"
#include <iostream>
#include <cassert>

void test_tensor_info() {
    auto tensor = torch::zeros({2, 3, 4});
    auto info = libtorch_cpp::tensor_info(tensor);
    assert(info.find("[2, 3, 4]") != std::string::npos);
    std::cout << "test_tensor_info passed\n";
}

void test_validate_shape_success() {
    auto tensor = torch::zeros({2, 3, 4});
    libtorch_cpp::validate_shape(tensor, {2, 3, 4});  // Should not throw
    std::cout << "test_validate_shape_success passed\n";
}

void test_validate_shape_failure() {
    auto tensor = torch::zeros({2, 3, 4});
    try {
        libtorch_cpp::validate_shape(tensor, {2, 3, 5});
        assert(false && "Should have thrown");
    } catch (const std::runtime_error&) {
        // Expected
    }
    std::cout << "test_validate_shape_failure passed\n";
}

void test_validate_dtype_success() {
    auto tensor = torch::zeros({2, 3}, torch::kFloat32);
    libtorch_cpp::validate_dtype(tensor, torch::kFloat32);  // Should not throw
    std::cout << "test_validate_dtype_success passed\n";
}

void test_validate_dtype_failure() {
    auto tensor = torch::zeros({2, 3}, torch::kFloat32);
    try {
        libtorch_cpp::validate_dtype(tensor, torch::kFloat64);
        assert(false && "Should have thrown");
    } catch (const std::runtime_error&) {
        // Expected
    }
    std::cout << "test_validate_dtype_failure passed\n";
}

void test_best_device() {
    auto device = libtorch_cpp::best_device();
    // Should return a valid device (CPU or CUDA)
    assert(device.is_cpu() || device.is_cuda());
    std::cout << "test_best_device passed\n";
}

void test_ensure_device() {
    auto tensor = torch::zeros({2, 3});
    auto cpu_tensor = libtorch_cpp::ensure_device(tensor, torch::kCPU);
    assert(cpu_tensor.device().is_cpu());
    std::cout << "test_ensure_device passed\n";
}

void test_normalize_image() {
    auto tensor = torch::rand({3, 224, 224});
    std::vector<float> mean = {0.485f, 0.456f, 0.406f};
    std::vector<float> std = {0.229f, 0.224f, 0.225f};

    auto normalized = libtorch_cpp::normalize_image(tensor, mean, std);
    assert(normalized.sizes() == tensor.sizes());
    std::cout << "test_normalize_image passed\n";
}

int main() {
    std::cout << "Running tensor_utils tests...\n\n";

    test_tensor_info();
    test_validate_shape_success();
    test_validate_shape_failure();
    test_validate_dtype_success();
    test_validate_dtype_failure();
    test_best_device();
    test_ensure_device();
    test_normalize_image();

    std::cout << "\nAll tests passed!\n";
    return 0;
}
