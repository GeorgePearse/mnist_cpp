#include "libtorch_cpp/model.hpp"
#include "libtorch_cpp/tensor_utils.hpp"
#include <iostream>

namespace libtorch_cpp {

TorchModel::TorchModel(const std::string& path, torch::Device device)
    : device_(device) {
    try {
        module_ = torch::jit::load(path, device_);
    } catch (const c10::Error& e) {
        throw std::runtime_error("Failed to load model from " + path + ": " + e.what());
    }
}

torch::Tensor TorchModel::forward(const torch::Tensor& input) {
    auto input_device = ensure_device(input, device_);
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input_device);
    return module_.forward(inputs).toTensor();
}

torch::Tensor TorchModel::forward(const std::vector<torch::Tensor>& inputs) {
    std::vector<torch::jit::IValue> ivalue_inputs;
    ivalue_inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
        ivalue_inputs.push_back(ensure_device(input, device_));
    }
    return module_.forward(ivalue_inputs).toTensor();
}

torch::jit::IValue TorchModel::forward_ivalue(const std::vector<torch::jit::IValue>& inputs) {
    return module_.forward(inputs);
}

void TorchModel::eval() {
    module_.eval();
}

void TorchModel::train() {
    module_.train();
}

// ModelBuilder implementation

ModelBuilder::ModelBuilder()
    : device_(torch::kCPU), eval_mode_(true) {}

ModelBuilder& ModelBuilder::set_device(torch::Device device) {
    device_ = device;
    return *this;
}

ModelBuilder& ModelBuilder::set_eval_mode(bool eval) {
    eval_mode_ = eval;
    return *this;
}

ModelBuilder& ModelBuilder::use_best_device() {
    device_ = best_device();
    return *this;
}

std::unique_ptr<TorchModel> ModelBuilder::load(const std::string& path) {
    auto model = std::make_unique<TorchModel>(path, device_);
    if (eval_mode_) {
        model->eval();
    }
    return model;
}

}  // namespace libtorch_cpp
