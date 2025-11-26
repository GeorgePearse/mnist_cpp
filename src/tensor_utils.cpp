#include "libtorch_cpp/tensor_utils.hpp"
#include <sstream>

namespace libtorch_cpp {

std::string tensor_info(const torch::Tensor& tensor) {
    std::ostringstream oss;
    oss << "Tensor(shape=[";

    auto sizes = tensor.sizes();
    for (size_t i = 0; i < sizes.size(); ++i) {
        oss << sizes[i];
        if (i < sizes.size() - 1) {
            oss << ", ";
        }
    }

    oss << "], dtype=" << tensor.dtype() << ", device=" << tensor.device() << ")";
    return oss.str();
}

void validate_shape(const torch::Tensor& tensor, const std::vector<int64_t>& expected) {
    auto actual = tensor.sizes().vec();
    if (actual != expected) {
        std::ostringstream oss;
        oss << "Shape mismatch: expected [";
        for (size_t i = 0; i < expected.size(); ++i) {
            oss << expected[i];
            if (i < expected.size() - 1) oss << ", ";
        }
        oss << "], got [";
        for (size_t i = 0; i < actual.size(); ++i) {
            oss << actual[i];
            if (i < actual.size() - 1) oss << ", ";
        }
        oss << "]";
        throw std::runtime_error(oss.str());
    }
}

void validate_dtype(const torch::Tensor& tensor, torch::ScalarType expected) {
    auto actual = tensor.scalar_type();
    if (actual != expected) {
        std::ostringstream oss;
        oss << "Dtype mismatch: expected " << expected << ", got " << actual;
        throw std::runtime_error(oss.str());
    }
}

torch::Tensor ensure_device(const torch::Tensor& tensor, torch::Device device) {
    if (tensor.device() == device) {
        return tensor;
    }
    return tensor.to(device);
}

torch::Device best_device() {
    if (torch::cuda::is_available()) {
        return torch::Device(torch::kCUDA, 0);
    }
    return torch::Device(torch::kCPU);
}

bool cuda_available() {
    return torch::cuda::is_available();
}

int cuda_device_count() {
    return static_cast<int>(torch::cuda::device_count());
}

torch::Tensor normalize_image(
    const torch::Tensor& tensor,
    const std::vector<float>& mean,
    const std::vector<float>& std
) {
    auto sizes = tensor.sizes();
    if (sizes.size() < 3) {
        throw std::runtime_error("Tensor must have at least 3 dimensions (CHW or NCHW)");
    }

    // Get channel dimension (assuming CHW or NCHW format)
    int64_t channel_dim = sizes.size() == 3 ? 0 : 1;
    int64_t channels = sizes[channel_dim];

    if (static_cast<size_t>(channels) != mean.size() || static_cast<size_t>(channels) != std.size()) {
        throw std::runtime_error("Mean/std length must match channel count");
    }

    // Create mean and std tensors with proper shape for broadcasting
    std::vector<int64_t> broadcast_shape(sizes.size(), 1);
    broadcast_shape[channel_dim] = channels;

    auto mean_tensor = torch::tensor(mean, tensor.options()).view(broadcast_shape);
    auto std_tensor = torch::tensor(std, tensor.options()).view(broadcast_shape);

    return (tensor - mean_tensor) / std_tensor;
}

}  // namespace libtorch_cpp
