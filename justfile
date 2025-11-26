# Default libtorch path - override with TORCH_DIR env var
torch_dir := env_var_or_default("TORCH_DIR", "/usr/local/libtorch")

# Build directory
build_dir := "build"

# Configure CMake
configure:
    cmake -B {{build_dir}} -DCMAKE_PREFIX_PATH={{torch_dir}} -DCMAKE_BUILD_TYPE=Release

# Configure with Debug
configure-debug:
    cmake -B {{build_dir}} -DCMAKE_PREFIX_PATH={{torch_dir}} -DCMAKE_BUILD_TYPE=Debug

# Build the library and examples
build: configure
    cmake --build {{build_dir}} --config Release -j

# Build in debug mode
build-debug: configure-debug
    cmake --build {{build_dir}} --config Debug -j

# Run tests
test: build
    cd {{build_dir}} && ctest --output-on-failure

# Run the example
run: build
    ./{{build_dir}}/libtorch_example

# Clean build artifacts
clean:
    rm -rf {{build_dir}}

# Format code with clang-format
fmt:
    find src include tests -name "*.cpp" -o -name "*.hpp" | xargs clang-format -i

# Check formatting
fmt-check:
    find src include tests -name "*.cpp" -o -name "*.hpp" | xargs clang-format --dry-run --Werror

# Install the library
install: build
    cmake --install {{build_dir}}

# Generate compile_commands.json for LSP
compile-commands: configure
    @echo "compile_commands.json generated in {{build_dir}}"

# Download libtorch (Linux, CPU)
download-libtorch-cpu:
    #!/usr/bin/env bash
    set -euo pipefail
    LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcpu.zip"
    echo "Downloading libtorch CPU..."
    curl -L -o libtorch.zip "$LIBTORCH_URL"
    unzip -q libtorch.zip
    rm libtorch.zip
    echo "libtorch extracted to ./libtorch"
    echo "Set TORCH_DIR=$(pwd)/libtorch to use it"

# Download libtorch (Linux, CUDA 12.4)
download-libtorch-cuda:
    #!/usr/bin/env bash
    set -euo pipefail
    LIBTORCH_URL="https://download.pytorch.org/libtorch/cu124/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcu124.zip"
    echo "Downloading libtorch CUDA 12.4..."
    curl -L -o libtorch.zip "$LIBTORCH_URL"
    unzip -q libtorch.zip
    rm libtorch.zip
    echo "libtorch extracted to ./libtorch"
    echo "Set TORCH_DIR=$(pwd)/libtorch to use it"

# ============================================================
# MNIST Training Commands
# ============================================================

# Download MNIST dataset using Python script
download-mnist:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Downloading MNIST dataset..."
    python scripts/download_mnist.py --output-dir data
    echo "MNIST data saved to data/mnist_tensors.pt"

# Build the MNIST training executable
build-train: configure
    cmake --build {{build_dir}} --target train_mnist -j

# Run MNIST training with TUI dashboard
train: build-train
    ./{{build_dir}}/train_mnist data

# Full training workflow: download data + build + train
train-full: download-mnist build-train
    ./{{build_dir}}/train_mnist data
