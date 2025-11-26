#pragma once

#include <torch/torch.h>
#include <string>
#include <vector>

namespace libtorch_cpp {

/**
 * @brief MNIST normalization constants.
 */
namespace mnist {
    constexpr float MEAN = 0.1307f;
    constexpr float STD = 0.3081f;
}

/**
 * @brief Custom MNIST dataset for libtorch.
 *
 * Loads MNIST data from a tensor file saved by the Python download script.
 * The tensor file contains: [train_images, train_labels, test_images, test_labels]
 */
class MnistDataset : public torch::data::datasets::Dataset<MnistDataset> {
public:
    /**
     * @brief Construct an MNIST dataset from pre-loaded tensors.
     *
     * @param images Image tensor of shape [N, 28, 28] (uint8).
     * @param labels Label tensor of shape [N] (int64).
     * @param normalize Whether to normalize images using MNIST mean/std.
     */
    MnistDataset(torch::Tensor images, torch::Tensor labels, bool normalize = true);

    /**
     * @brief Get a single example.
     *
     * @param index Index of the example to get.
     * @return Example containing image tensor [1, 28, 28] and label tensor [].
     */
    torch::data::Example<> get(size_t index) override;

    /**
     * @brief Get the size of the dataset.
     */
    torch::optional<size_t> size() const override;

private:
    torch::Tensor images_;  // [N, 1, 28, 28] float32, normalized
    torch::Tensor labels_;  // [N] int64
};

/**
 * @brief Load MNIST tensors from binary files saved by the Python script.
 *
 * @param data_dir Path to the directory containing .bin files.
 * @return Tuple of (train_images, train_labels, test_images, test_labels).
 * @throws std::runtime_error if the files cannot be loaded.
 */
struct MnistTensors {
    torch::Tensor train_images;
    torch::Tensor train_labels;
    torch::Tensor test_images;
    torch::Tensor test_labels;
};

MnistTensors load_mnist_tensors(const std::string& data_dir);

/**
 * @brief Create MNIST train and test datasets from binary files.
 *
 * @param data_dir Path to the directory containing .bin files.
 * @param normalize Whether to normalize images (default true).
 * @return Pair of (train_dataset, test_dataset).
 */
std::pair<MnistDataset, MnistDataset> create_mnist_datasets(
    const std::string& data_dir,
    bool normalize = true
);

}  // namespace libtorch_cpp
