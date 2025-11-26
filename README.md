# mnist_cpp

C++ MNIST example with libtorch.

## Features

- Load and run TorchScript models
- Tensor utilities (validation, normalization, device management)
- CUDA device detection and management
- Clean builder pattern for model loading

## Requirements

- CMake >= 3.18
- C++17 compatible compiler
- libtorch (PyTorch C++ API)

## Getting libtorch

Download libtorch from https://pytorch.org/get-started/locally/

Or use the justfile helper:

```bash
# CPU version
just download-libtorch-cpu

# CUDA 12.4 version
just download-libtorch-cuda
```

Then set the `TORCH_DIR` environment variable:

```bash
export TORCH_DIR=/path/to/libtorch
```

## Building

```bash
# Configure and build
just build

# Run tests
just test

# Run example
just run
```

## Usage

```cpp
#include "mnist_cpp/mnist_cpp.hpp"

int main() {
    // Check CUDA availability
    if (mnist_cpp::cuda_available()) {
        std::cout << "CUDA devices: " << mnist_cpp::cuda_device_count() << "\n";
    }

    // Load a TorchScript model
    auto model = mnist_cpp::ModelBuilder()
        .use_best_device()
        .set_eval_mode(true)
        .load("model.pt");

    // Create input tensor
    auto input = torch::randn({1, 3, 224, 224}, model->device());

    // Normalize with ImageNet values
    std::vector<float> mean = {0.485f, 0.456f, 0.406f};
    std::vector<float> std = {0.229f, 0.224f, 0.225f};
    auto normalized = mnist_cpp::normalize_image(input, mean, std);

    // Run inference
    auto output = model->forward(normalized);

    return 0;
}
```

## API Reference

### Tensor Utilities

- `tensor_info(tensor)` - Get human-readable tensor description
- `validate_shape(tensor, expected)` - Validate tensor shape
- `validate_dtype(tensor, expected)` - Validate tensor dtype
- `ensure_device(tensor, device)` - Move tensor to device if needed
- `best_device()` - Get best available device (CUDA or CPU)
- `cuda_available()` - Check if CUDA is available
- `cuda_device_count()` - Get number of CUDA devices
- `normalize_image(tensor, mean, std)` - Normalize image tensor

### Model Loading

- `TorchModel(path, device)` - Load TorchScript model
- `ModelBuilder` - Builder pattern for model loading
  - `.set_device(device)` - Set target device
  - `.use_best_device()` - Use CUDA if available
  - `.set_eval_mode(bool)` - Set eval/train mode
  - `.load(path)` - Load model from path

## License

MIT
