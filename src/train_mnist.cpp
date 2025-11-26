/**
 * @file train_mnist.cpp
 * @brief MNIST training with FTXUI dashboard.
 *
 * This program trains a simplified ResNet on MNIST with a real-time
 * terminal dashboard showing progress, loss curves, and accuracy.
 */

#include "libtorch_cpp/mnist_dataset.hpp"
#include "libtorch_cpp/resnet.hpp"
#include "libtorch_cpp/tensor_utils.hpp"
#include "libtorch_cpp/training_dashboard.hpp"

#include <iostream>
#include <thread>

using namespace libtorch_cpp;

// Training hyperparameters
constexpr int EPOCHS = 10;
constexpr int BATCH_SIZE = 64;
constexpr double LEARNING_RATE = 0.001;
constexpr int LOG_INTERVAL = 100;  // Log every N batches

/**
 * @brief Evaluate model accuracy on a dataset.
 */
template <typename DataLoader>
double evaluate(SimpleResNet& model, DataLoader& loader, torch::Device device) {
    model->eval();
    torch::NoGradGuard no_grad;

    int64_t correct = 0;
    int64_t total = 0;

    for (auto& batch : *loader) {
        auto data_tensor = batch.data.to(device);
        auto targets = batch.target.to(device);

        auto output = model->forward(data_tensor);
        auto pred = output.argmax(1);

        correct += pred.eq(targets).sum().template item<int64_t>();
        total += targets.size(0);
    }

    return static_cast<double>(correct) / total;
}

/**
 * @brief Training function that runs in background thread.
 */
void train(const std::string& data_dir, TrainingState& state) {
    // Initialize state
    state.start_time = std::chrono::steady_clock::now();
    state.training_active.store(true);
    state.total_epochs.store(EPOCHS);
    state.learning_rate.store(LEARNING_RATE);

    state.log("Loading MNIST data...");

    // Load data
    MnistTensors tensors;
    try {
        tensors = load_mnist_tensors(data_dir);
    } catch (const std::exception& e) {
        state.log(std::string("Error loading data: ") + e.what());
        state.training_complete.store(true);
        state.training_active.store(false);
        return;
    }

    state.log("Train: " + std::to_string(tensors.train_images.size(0)) + " images");
    state.log("Test: " + std::to_string(tensors.test_images.size(0)) + " images");

    // Create datasets with Stack transform to collate batches
    auto train_dataset = MnistDataset(tensors.train_images, tensors.train_labels, true)
                             .map(torch::data::transforms::Stack<>());
    auto test_dataset = MnistDataset(tensors.test_images, tensors.test_labels, true)
                            .map(torch::data::transforms::Stack<>());

    // Create data loaders
    auto train_loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
        std::move(train_dataset),
        torch::data::DataLoaderOptions().batch_size(BATCH_SIZE).workers(2));

    auto test_loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
        std::move(test_dataset),
        torch::data::DataLoaderOptions().batch_size(BATCH_SIZE).workers(2));

    // Get device
    auto device = best_device();
    if (device.is_cuda()) {
        state.log("CUDA detected. Using GPU: " + std::to_string(device.index()));
        state.log("Device count: " + std::to_string(torch::cuda::device_count()));
    } else {
        state.log("WARNING: No CUDA device found. Using CPU.");
        state.log("Training will be slow.");
    }
    state.log(std::string("Active device: ") + (device.is_cuda() ? "CUDA" : "CPU"));

    // Create model
    SimpleResNet model(10);
    model->to(device);

    // Count parameters
    int64_t num_params = 0;
    for (const auto& p : model->parameters()) {
        num_params += p.numel();
    }
    state.log("Model params: " + std::to_string(num_params));

    // Create optimizer
    torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(LEARNING_RATE));

    // Calculate total batches per epoch
    int total_batches = static_cast<int>(tensors.train_images.size(0) / BATCH_SIZE);
    state.total_batches.store(total_batches);

    state.log("Starting training...");

    // Training loop
    for (int epoch = 1; epoch <= EPOCHS; ++epoch) {
        state.epoch.store(epoch);
        model->train();

        double epoch_loss = 0.0;
        int batch_idx = 0;

        for (auto& batch : *train_loader) {
            batch_idx++;
            state.batch.store(batch_idx);

            auto data_tensor = batch.data.to(device);
            auto targets = batch.target.to(device);

            // Forward pass
            optimizer.zero_grad();
            auto output = model->forward(data_tensor);
            auto loss = torch::nn::functional::cross_entropy(output, targets);

            // Backward pass
            loss.backward();
            optimizer.step();

            // Update metrics
            double loss_val = loss.template item<double>();
            epoch_loss += loss_val;
            state.current_loss.store(loss_val);
            state.add_loss(static_cast<float>(loss_val));

            // Calculate batch accuracy
            auto pred = output.argmax(1);
            double batch_acc =
                static_cast<double>(pred.eq(targets).sum().template item<int64_t>()) / targets.size(0);
            state.train_accuracy.store(batch_acc);

            // Periodic logging
            if (batch_idx % LOG_INTERVAL == 0) {
                state.log("Epoch " + std::to_string(epoch) + " Batch " + std::to_string(batch_idx) +
                          " Loss: " + std::to_string(loss_val).substr(0, 6));
            }
        }

        // End of epoch - evaluate on test set
        double test_acc = evaluate(model, test_loader, device);
        state.test_accuracy.store(test_acc);

        double avg_loss = epoch_loss / batch_idx;
        state.log("Epoch " + std::to_string(epoch) + " complete. Test Acc: " +
                  std::to_string(static_cast<int>(test_acc * 100)) + "%");
    }

    // Final evaluation
    state.log("Training complete!");
    state.log("Final test accuracy: " +
              std::to_string(static_cast<int>(state.test_accuracy.load() * 100)) + "%");

    state.training_active.store(false);
    state.training_complete.store(true);
}

int main(int argc, char* argv[]) {
    // Parse data directory from command line or use default
    std::string data_dir = "data";
    if (argc > 1) {
        data_dir = argv[1];
    }

    std::cout << "MNIST Training with FTXUI Dashboard\n";
    std::cout << "====================================\n";
    std::cout << "Data directory: " << data_dir << "\n";
    
    if (torch::cuda::is_available()) {
        std::cout << "CUDA is available. Found " << torch::cuda::device_count() << " devices.\n";
        std::cout << "Training will use GPU.\n";
    } else {
        std::cout << "WARNING: CUDA is NOT available.\n";
        std::cout << "Training will use CPU (slow).\n";
    }

    std::cout << "Press 'q' to quit during training.\n\n";

    // Create shared state
    TrainingState state;

    // Start training in background thread
    std::thread trainer([&]() { train(data_dir, state); });

    // Run dashboard (blocks until complete or user quits)
    TrainingDashboard dashboard(state);
    dashboard.run();

    // Wait for training thread to finish
    if (trainer.joinable()) {
        trainer.join();
    }

    // Print final results
    std::cout << "\n";
    std::cout << "Training finished.\n";
    std::cout << "Final test accuracy: " << static_cast<int>(state.test_accuracy.load() * 100)
              << "%\n";

    return 0;
}
