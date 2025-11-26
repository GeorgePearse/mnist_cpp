#pragma once

#include <torch/torch.h>
#include <string>
#include <vector>
#include <stdexcept>

namespace libtorch_cpp {

/**
 * @brief Get a human-readable description of a tensor.
 *
 * @param tensor The tensor to describe.
 * @return A string describing shape, dtype, and device.
 */
std::string tensor_info(const torch::Tensor& tensor);

/**
 * @brief Validate that a tensor has the expected shape.
 *
 * @param tensor The tensor to validate.
 * @param expected The expected shape.
 * @throws std::runtime_error if shapes don't match.
 */
void validate_shape(const torch::Tensor& tensor, const std::vector<int64_t>& expected);

/**
 * @brief Validate that a tensor has the expected dtype.
 *
 * @param tensor The tensor to validate.
 * @param expected The expected dtype.
 * @throws std::runtime_error if dtypes don't match.
 */
void validate_dtype(const torch::Tensor& tensor, torch::ScalarType expected);

/**
 * @brief Move a tensor to the specified device if not already there.
 *
 * @param tensor The tensor to move.
 * @param device The target device.
 * @return The tensor on the specified device.
 */
torch::Tensor ensure_device(const torch::Tensor& tensor, torch::Device device);

/**
 * @brief Get the best available device (CUDA if available, otherwise CPU).
 *
 * @return The best available device.
 */
torch::Device best_device();

/**
 * @brief Check if CUDA is available.
 *
 * @return true if CUDA is available, false otherwise.
 */
bool cuda_available();

/**
 * @brief Get the number of available CUDA devices.
 *
 * @return Number of CUDA devices.
 */
int cuda_device_count();

/**
 * @brief Normalize an image tensor using mean and std.
 *
 * Assumes tensor is in CHW or NCHW format with values in [0, 1].
 *
 * @param tensor Input tensor.
 * @param mean Per-channel mean values.
 * @param std Per-channel std values.
 * @return Normalized tensor.
 */
torch::Tensor normalize_image(
    const torch::Tensor& tensor,
    const std::vector<float>& mean,
    const std::vector<float>& std
);

/**
 * @brief ImageNet normalization constants.
 */
namespace imagenet {
    constexpr float MEAN[] = {0.485f, 0.456f, 0.406f};
    constexpr float STD[] = {0.229f, 0.224f, 0.225f};
}

}  // namespace libtorch_cpp
