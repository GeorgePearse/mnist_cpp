#include "libtorch_cpp/resnet.hpp"

namespace libtorch_cpp {

BasicBlockImpl::BasicBlockImpl(int64_t in_planes, int64_t planes, int64_t stride) {
    // First conv: 3x3 with specified stride
    conv1 = register_module(
        "conv1",
        torch::nn::Conv2d(torch::nn::Conv2dOptions(in_planes, planes, 3)
                              .stride(stride)
                              .padding(1)
                              .bias(false)));
    bn1 = register_module("bn1", torch::nn::BatchNorm2d(planes));

    // Second conv: 3x3, always stride 1
    conv2 = register_module(
        "conv2",
        torch::nn::Conv2d(
            torch::nn::Conv2dOptions(planes, planes, 3).stride(1).padding(1).bias(false)));
    bn2 = register_module("bn2", torch::nn::BatchNorm2d(planes));

    // Shortcut: 1x1 conv if dimensions change
    if (stride != 1 || in_planes != planes) {
        shortcut = register_module(
            "shortcut",
            torch::nn::Sequential(torch::nn::Conv2d(torch::nn::Conv2dOptions(in_planes, planes, 1)
                                                        .stride(stride)
                                                        .bias(false)),
                                  torch::nn::BatchNorm2d(planes)));
    }
}

torch::Tensor BasicBlockImpl::forward(torch::Tensor x) {
    auto out = torch::relu(bn1(conv1(x)));
    out = bn2(conv2(out));

    // Add residual connection
    if (shortcut) {
        out += shortcut->forward(x);
    } else {
        out += x;
    }

    return torch::relu(out);
}

SimpleResNetImpl::SimpleResNetImpl(int64_t num_classes) {
    // Initial conv: 1 channel -> 16 channels, maintain spatial dimensions
    conv1 = register_module(
        "conv1",
        torch::nn::Conv2d(
            torch::nn::Conv2dOptions(1, 16, 3).stride(1).padding(1).bias(false)));
    bn1 = register_module("bn1", torch::nn::BatchNorm2d(16));

    // Residual layers
    // Layer1: 16 -> 16, stride 1, output: 28x28
    layer1 = register_module("layer1", BasicBlock(16, 16, 1));

    // Layer2: 16 -> 32, stride 2, output: 14x14
    layer2 = register_module("layer2", BasicBlock(16, 32, 2));

    // Layer3: 32 -> 64, stride 2, output: 7x7
    layer3 = register_module("layer3", BasicBlock(32, 64, 2));

    // Final FC layer: 64 * 7 * 7 = 3136 -> num_classes
    fc = register_module("fc", torch::nn::Linear(64 * 7 * 7, num_classes));
}

torch::Tensor SimpleResNetImpl::forward(torch::Tensor x) {
    // x shape: [batch, 1, 28, 28]

    // Initial conv + bn + relu
    x = torch::relu(bn1(conv1(x)));
    // x shape: [batch, 16, 28, 28]

    // Residual blocks
    x = layer1->forward(x);
    // x shape: [batch, 16, 28, 28]

    x = layer2->forward(x);
    // x shape: [batch, 32, 14, 14]

    x = layer3->forward(x);
    // x shape: [batch, 64, 7, 7]

    // Flatten and classify
    x = x.view({x.size(0), -1});
    // x shape: [batch, 3136]

    x = fc(x);
    // x shape: [batch, num_classes]

    return x;
}

}  // namespace libtorch_cpp
