#pragma once

#include <torch/torch.h>

namespace libtorch_cpp {

/**
 * @brief A simplified residual block for small images.
 *
 * Contains two 3x3 convolutions with batch normalization and a skip connection.
 */
struct BasicBlockImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};
    torch::nn::Sequential shortcut{nullptr};

    /**
     * @brief Construct a BasicBlock.
     *
     * @param in_planes Number of input channels.
     * @param planes Number of output channels.
     * @param stride Stride for the first convolution (1 or 2 for downsampling).
     */
    BasicBlockImpl(int64_t in_planes, int64_t planes, int64_t stride = 1);

    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(BasicBlock);

/**
 * @brief A simplified ResNet for MNIST (28x28 grayscale images).
 *
 * This is a small ResNet-like network optimized for MNIST:
 * - Input: 1 channel, 28x28
 * - Conv1: 3x3, 16 channels (maintains 28x28)
 * - Layer1: BasicBlock(16->16)
 * - Layer2: BasicBlock(16->32, stride=2) -> 14x14
 * - Layer3: BasicBlock(32->64, stride=2) -> 7x7
 * - AvgPool -> FC(64 -> 10)
 *
 * Total parameters: ~85K (much smaller than ResNet18's 11M)
 */
struct SimpleResNetImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    BasicBlock layer1{nullptr};
    BasicBlock layer2{nullptr};
    BasicBlock layer3{nullptr};
    torch::nn::Linear fc{nullptr};

    /**
     * @brief Construct a SimpleResNet for MNIST.
     *
     * @param num_classes Number of output classes (default 10 for MNIST).
     */
    explicit SimpleResNetImpl(int64_t num_classes = 10);

    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(SimpleResNet);

}  // namespace libtorch_cpp
