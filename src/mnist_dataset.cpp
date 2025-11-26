#include "libtorch_cpp/mnist_dataset.hpp"
#include <fstream>
#include <stdexcept>

namespace libtorch_cpp {

MnistDataset::MnistDataset(torch::Tensor images, torch::Tensor labels, bool normalize) {
    // Convert uint8 images to float32 and add channel dimension
    // Input shape: [N, 28, 28] uint8
    // Output shape: [N, 1, 28, 28] float32

    images_ = images.to(torch::kFloat32).div(255.0f);

    // Add channel dimension: [N, 28, 28] -> [N, 1, 28, 28]
    images_ = images_.unsqueeze(1);

    // Normalize if requested
    if (normalize) {
        images_ = (images_ - mnist::MEAN) / mnist::STD;
    }

    // Ensure labels are int64
    labels_ = labels.to(torch::kInt64);
}

torch::data::Example<> MnistDataset::get(size_t index) {
    return {images_[index], labels_[index]};
}

torch::optional<size_t> MnistDataset::size() const {
    return images_.size(0);
}

namespace {

/**
 * @brief Load a tensor from a raw binary file.
 */
template <typename T>
torch::Tensor load_binary_tensor(const std::string& path, const std::vector<int64_t>& shape) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + path);
    }

    // Calculate total elements
    int64_t total_elements = 1;
    for (auto dim : shape) {
        total_elements *= dim;
    }

    // Read data
    std::vector<T> data(total_elements);
    file.read(reinterpret_cast<char*>(data.data()), total_elements * sizeof(T));

    if (!file) {
        throw std::runtime_error("Failed to read data from: " + path);
    }

    // Create tensor
    auto options = torch::TensorOptions().dtype(torch::CppTypeToScalarType<T>());
    auto tensor = torch::from_blob(data.data(), shape, options).clone();

    return tensor;
}

}  // namespace

MnistTensors load_mnist_tensors(const std::string& data_dir) {
    // MNIST dataset sizes (well-known constants)
    constexpr int64_t TRAIN_SIZE = 60000;
    constexpr int64_t TEST_SIZE = 10000;
    constexpr int64_t IMG_HEIGHT = 28;
    constexpr int64_t IMG_WIDTH = 28;

    std::string train_images_path = data_dir + "/train_images.bin";
    std::string train_labels_path = data_dir + "/train_labels.bin";
    std::string test_images_path = data_dir + "/test_images.bin";
    std::string test_labels_path = data_dir + "/test_labels.bin";

    MnistTensors result;

    try {
        result.train_images = load_binary_tensor<uint8_t>(
            train_images_path, {TRAIN_SIZE, IMG_HEIGHT, IMG_WIDTH});
        result.train_labels = load_binary_tensor<int64_t>(train_labels_path, {TRAIN_SIZE});
        result.test_images =
            load_binary_tensor<uint8_t>(test_images_path, {TEST_SIZE, IMG_HEIGHT, IMG_WIDTH});
        result.test_labels = load_binary_tensor<int64_t>(test_labels_path, {TEST_SIZE});
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to load MNIST data: ") + e.what());
    }

    return result;
}

std::pair<MnistDataset, MnistDataset> create_mnist_datasets(const std::string& data_dir,
                                                             bool normalize) {
    auto tensors = load_mnist_tensors(data_dir);

    MnistDataset train_dataset(tensors.train_images, tensors.train_labels, normalize);
    MnistDataset test_dataset(tensors.test_images, tensors.test_labels, normalize);

    return {std::move(train_dataset), std::move(test_dataset)};
}

}  // namespace libtorch_cpp
