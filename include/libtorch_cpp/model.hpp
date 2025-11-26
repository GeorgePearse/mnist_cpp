#pragma once

#include <torch/script.h>
#include <torch/torch.h>
#include <memory>
#include <string>
#include <vector>

namespace libtorch_cpp {

/**
 * @brief A wrapper around a TorchScript model for inference.
 */
class TorchModel {
public:
    /**
     * @brief Load a TorchScript model from a file.
     *
     * @param path Path to the .pt or .pth TorchScript file.
     * @param device Device to load the model on.
     * @throws std::runtime_error if the model cannot be loaded.
     */
    TorchModel(const std::string& path, torch::Device device = torch::kCPU);

    /**
     * @brief Get the device this model is on.
     */
    torch::Device device() const { return device_; }

    /**
     * @brief Run forward pass on a single tensor input.
     *
     * @param input Input tensor.
     * @return Output tensor.
     */
    torch::Tensor forward(const torch::Tensor& input);

    /**
     * @brief Run forward pass with multiple tensor inputs.
     *
     * @param inputs Vector of input tensors.
     * @return Output tensor.
     */
    torch::Tensor forward(const std::vector<torch::Tensor>& inputs);

    /**
     * @brief Run forward pass with IValue inputs for complex models.
     *
     * @param inputs Vector of IValue inputs.
     * @return Output IValue.
     */
    torch::jit::IValue forward_ivalue(const std::vector<torch::jit::IValue>& inputs);

    /**
     * @brief Set the model to evaluation mode.
     */
    void eval();

    /**
     * @brief Set the model to training mode.
     */
    void train();

private:
    torch::jit::script::Module module_;
    torch::Device device_;
};

/**
 * @brief Builder for loading models with various options.
 */
class ModelBuilder {
public:
    ModelBuilder();

    /**
     * @brief Set the device to load the model on.
     */
    ModelBuilder& set_device(torch::Device device);

    /**
     * @brief Set whether to put the model in eval mode after loading.
     */
    ModelBuilder& set_eval_mode(bool eval);

    /**
     * @brief Use the best available device (CUDA if available).
     */
    ModelBuilder& use_best_device();

    /**
     * @brief Load a model from the given path.
     *
     * @param path Path to the TorchScript model.
     * @return The loaded model.
     */
    std::unique_ptr<TorchModel> load(const std::string& path);

private:
    torch::Device device_;
    bool eval_mode_;
};

}  // namespace libtorch_cpp
