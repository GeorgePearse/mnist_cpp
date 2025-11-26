#include "libtorch_cpp/libtorch_cpp.hpp"
#include <iostream>

int main() {
    std::cout << "libtorch_cpp example\n";
    std::cout << "====================\n\n";

    // Check CUDA availability
    std::cout << "CUDA available: " << (libtorch_cpp::cuda_available() ? "yes" : "no") << "\n";
    if (libtorch_cpp::cuda_available()) {
        std::cout << "CUDA device count: " << libtorch_cpp::cuda_device_count() << "\n";
    }

    // Get best device
    auto device = libtorch_cpp::best_device();
    std::cout << "Best device: " << device << "\n\n";

    // Create a test tensor
    auto tensor = torch::randn({2, 3, 224, 224}, device);
    std::cout << "Created tensor: " << libtorch_cpp::tensor_info(tensor) << "\n";

    // Validate shape
    try {
        libtorch_cpp::validate_shape(tensor, {2, 3, 224, 224});
        std::cout << "Shape validation passed\n";
    } catch (const std::exception& e) {
        std::cout << "Shape validation failed: " << e.what() << "\n";
    }

    // Normalize with ImageNet values
    std::vector<float> mean = {
        libtorch_cpp::imagenet::MEAN[0],
        libtorch_cpp::imagenet::MEAN[1],
        libtorch_cpp::imagenet::MEAN[2]
    };
    std::vector<float> std = {
        libtorch_cpp::imagenet::STD[0],
        libtorch_cpp::imagenet::STD[1],
        libtorch_cpp::imagenet::STD[2]
    };

    auto normalized = libtorch_cpp::normalize_image(tensor, mean, std);
    std::cout << "Normalized tensor: " << libtorch_cpp::tensor_info(normalized) << "\n";

    std::cout << "\nDone!\n";
    return 0;
}
