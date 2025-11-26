#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace libtorch_cpp {

/**
 * @brief GPU statistics for a single GPU (nvtop-style monitoring).
 */
struct GpuStats {
    int gpu_index{0};               // GPU index (0, 1, 2, ...)
    std::string name{"N/A"};
    int utilization_percent{0};     // 0-100
    int64_t memory_used_mb{0};
    int64_t memory_total_mb{0};
    int temperature_celsius{0};
    int power_watts{0};
    int power_limit_watts{0};
    bool available{false};
};

/**
 * @brief Poll GPU statistics for all GPUs via nvidia-smi.
 *
 * Returns empty vector if no GPUs or nvidia-smi fails.
 * Each entry in the vector represents one GPU.
 */
std::vector<GpuStats> poll_all_gpu_stats();

/**
 * @brief Shared state between training thread and UI thread.
 *
 * Simple types use std::atomic for lock-free access.
 * Complex types (vectors, deques) require mutex protection.
 */
struct TrainingState {
    // Progress tracking (atomic for lock-free reads)
    std::atomic<int> epoch{0};
    std::atomic<int> total_epochs{0};
    std::atomic<int> batch{0};
    std::atomic<int> total_batches{0};

    // Metrics (atomic for lock-free reads)
    std::atomic<double> current_loss{0.0};
    std::atomic<double> train_accuracy{0.0};
    std::atomic<double> test_accuracy{0.0};
    std::atomic<double> learning_rate{0.0};

    // Status flags
    std::atomic<bool> training_active{false};
    std::atomic<bool> training_complete{false};

    // Timing
    std::chrono::steady_clock::time_point start_time;

    // Complex data (requires mutex)
    std::vector<float> loss_history;
    std::deque<std::string> log_messages;
    static constexpr size_t MAX_LOG_MESSAGES = 10;
    std::vector<GpuStats> gpu_stats_list;  // Stats for all GPUs

    // Mutex for complex data
    mutable std::mutex mutex;

    /**
     * @brief Add a loss value to the history (thread-safe).
     */
    void add_loss(float loss);

    /**
     * @brief Add a log message (thread-safe).
     */
    void log(const std::string& message);

    /**
     * @brief Get elapsed time since training started.
     */
    std::chrono::seconds elapsed() const;

    /**
     * @brief Get a copy of loss history (thread-safe).
     */
    std::vector<float> get_loss_history() const;

    /**
     * @brief Get a copy of log messages (thread-safe).
     */
    std::deque<std::string> get_log_messages() const;

    /**
     * @brief Get a copy of all GPU stats (thread-safe).
     */
    std::vector<GpuStats> get_gpu_stats_list() const;

    /**
     * @brief Update all GPU stats (thread-safe).
     */
    void update_gpu_stats_list(const std::vector<GpuStats>& stats);
};

/**
 * @brief FTXUI-based training dashboard.
 *
 * Displays real-time training progress including:
 * - Epoch and batch progress bars
 * - Current loss and accuracy
 * - Loss curve graph
 * - Recent log messages
 *
 * Usage:
 *   TrainingState state;
 *   TrainingDashboard dashboard(state);
 *
 *   // Start training in background thread
 *   std::thread trainer([&]() { train(model, state); });
 *
 *   // Run dashboard (blocks until training complete or user quits)
 *   dashboard.run();
 *
 *   trainer.join();
 */
class TrainingDashboard {
public:
    /**
     * @brief Construct a dashboard attached to the given state.
     */
    explicit TrainingDashboard(TrainingState& state);

    /**
     * @brief Run the dashboard UI (blocking).
     *
     * Returns when training completes or user presses 'q'.
     */
    void run();

private:
    TrainingState& state_;
};

/**
 * @brief Format a duration as "Xm Ys" or "Xs".
 */
std::string format_duration(std::chrono::seconds duration);

}  // namespace libtorch_cpp
