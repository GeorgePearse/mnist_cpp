#include "libtorch_cpp/training_dashboard.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/canvas.hpp>
#include <ftxui/dom/elements.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <memory>
#include <sstream>

namespace libtorch_cpp {

// TrainingState implementation

void TrainingState::add_loss(float loss) {
    std::lock_guard<std::mutex> lock(mutex);
    loss_history.push_back(loss);
}

void TrainingState::log(const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex);
    log_messages.push_back(message);
    while (log_messages.size() > MAX_LOG_MESSAGES) {
        log_messages.pop_front();
    }
}

std::chrono::seconds TrainingState::elapsed() const {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::seconds>(now - start_time);
}

std::vector<float> TrainingState::get_loss_history() const {
    std::lock_guard<std::mutex> lock(mutex);
    return loss_history;
}

std::deque<std::string> TrainingState::get_log_messages() const {
    std::lock_guard<std::mutex> lock(mutex);
    return log_messages;
}

std::vector<GpuStats> TrainingState::get_gpu_stats_list() const {
    std::lock_guard<std::mutex> lock(mutex);
    return gpu_stats_list;
}

void TrainingState::update_gpu_stats_list(const std::vector<GpuStats>& stats) {
    std::lock_guard<std::mutex> lock(mutex);
    gpu_stats_list = stats;
}

// Execute a command and return its output
static std::string exec_command(const char* cmd) {
    std::array<char, 256> buffer;
    std::string result;
    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd, "r"), pclose);
    if (!pipe) {
        return "";
    }
    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe.get()) != nullptr) {
        result += buffer.data();
    }
    return result;
}

// Parse a single line of nvidia-smi CSV output
static GpuStats parse_gpu_line(const std::string& line, int index) {
    GpuStats stats;
    stats.gpu_index = index;

    std::istringstream iss(line);
    std::string token;

    // Format: name, utilization.gpu, memory.used, memory.total, temperature.gpu, power.draw, power.limit
    // Example: "NVIDIA GeForce RTX 3090, 45, 2048, 24576, 55, 150, 350"

    // Name
    if (std::getline(iss, token, ',')) {
        // Trim whitespace
        size_t start = token.find_first_not_of(" \t");
        size_t end = token.find_last_not_of(" \t");
        if (start != std::string::npos) {
            stats.name = token.substr(start, end - start + 1);
        }
    }

    // Utilization
    if (std::getline(iss, token, ',')) {
        try {
            stats.utilization_percent = std::stoi(token);
        } catch (...) {
            stats.utilization_percent = 0;
        }
    }

    // Memory used (MiB)
    if (std::getline(iss, token, ',')) {
        try {
            stats.memory_used_mb = std::stoll(token);
        } catch (...) {
            stats.memory_used_mb = 0;
        }
    }

    // Memory total (MiB)
    if (std::getline(iss, token, ',')) {
        try {
            stats.memory_total_mb = std::stoll(token);
        } catch (...) {
            stats.memory_total_mb = 0;
        }
    }

    // Temperature
    if (std::getline(iss, token, ',')) {
        try {
            stats.temperature_celsius = std::stoi(token);
        } catch (...) {
            stats.temperature_celsius = 0;
        }
    }

    // Power draw
    if (std::getline(iss, token, ',')) {
        try {
            stats.power_watts = static_cast<int>(std::stof(token));
        } catch (...) {
            stats.power_watts = 0;
        }
    }

    // Power limit
    if (std::getline(iss, token, ',')) {
        try {
            stats.power_limit_watts = static_cast<int>(std::stof(token));
        } catch (...) {
            stats.power_limit_watts = 0;
        }
    }

    stats.available = true;
    return stats;
}

std::vector<GpuStats> poll_all_gpu_stats() {
    std::vector<GpuStats> result;

    // Query all GPUs with nvidia-smi
    const char* cmd =
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits 2>/dev/null";

    std::string output = exec_command(cmd);
    if (output.empty()) {
        return result;  // No GPUs or nvidia-smi not available
    }

    // Parse each line (one GPU per line)
    std::istringstream stream(output);
    std::string line;
    int gpu_index = 0;

    while (std::getline(stream, line)) {
        if (!line.empty()) {
            result.push_back(parse_gpu_line(line, gpu_index));
            gpu_index++;
        }
    }

    return result;
}

std::string format_duration(std::chrono::seconds duration) {
    auto total_seconds = duration.count();
    auto minutes = total_seconds / 60;
    auto seconds = total_seconds % 60;

    std::ostringstream oss;
    if (minutes > 0) {
        oss << minutes << "m " << seconds << "s";
    } else {
        oss << seconds << "s";
    }
    return oss.str();
}

// TrainingDashboard implementation

TrainingDashboard::TrainingDashboard(TrainingState& state) : state_(state) {}

void TrainingDashboard::run() {
    using namespace ftxui;

    auto screen = ScreenInteractive::Fullscreen();

    // Renderer component that rebuilds UI on each frame
    auto renderer = Renderer([&] {
        // Read atomic values
        int epoch = state_.epoch.load();
        int total_epochs = state_.total_epochs.load();
        int batch = state_.batch.load();
        int total_batches = state_.total_batches.load();
        double loss = state_.current_loss.load();
        double train_acc = state_.train_accuracy.load();
        double test_acc = state_.test_accuracy.load();
        double lr = state_.learning_rate.load();
        bool complete = state_.training_complete.load();
        auto elapsed = state_.elapsed();

        // Get complex data (with locking)
        auto loss_history = state_.get_loss_history();
        auto log_messages = state_.get_log_messages();
        auto gpu_stats_list = state_.get_gpu_stats_list();

        // Calculate progress percentages
        float epoch_progress = total_epochs > 0 ? static_cast<float>(epoch) / total_epochs : 0.0f;
        float batch_progress = total_batches > 0 ? static_cast<float>(batch) / total_batches : 0.0f;

        // Format numbers
        auto format_float = [](double val, int precision = 4) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(precision) << val;
            return oss.str();
        };

        // Build stats panel
        auto stats_panel = vbox({
            text("Training Statistics") | bold | center,
            separator(),
            hbox({text("Loss:     "), text(format_float(loss)) | color(Color::Yellow)}),
            hbox({text("Train Acc: "), text(format_float(train_acc * 100, 1) + "%") | color(Color::Green)}),
            hbox({text("Test Acc:  "), text(format_float(test_acc * 100, 1) + "%") | color(Color::Cyan)}),
            hbox({text("LR:       "), text(format_float(lr, 6))}),
            hbox({text("Elapsed:  "), text(format_duration(elapsed))}),
        }) | border;

        // Build epoch progress
        auto epoch_bar = vbox({
            text("Epoch " + std::to_string(epoch) + " / " + std::to_string(total_epochs)),
            gauge(epoch_progress) | color(Color::Blue),
        });

        // Build batch progress
        auto batch_bar = vbox({
            text("Batch " + std::to_string(batch) + " / " + std::to_string(total_batches)),
            gauge(batch_progress) | color(Color::Magenta),
        });

        // Build progress panel
        auto progress_panel = vbox({
            text("Progress") | bold | center,
            separator(),
            epoch_bar,
            text(""),
            batch_bar,
        }) | border;

        // Build loss graph using canvas - much taller to use more vertical space
        // Each canvas character is 2x4 braille dots, so:
        // - canvas_height / 4 = terminal rows
        // - canvas_width / 2 = terminal columns
        // 240 height = 60 terminal rows, 200 width = 100 terminal columns
        int canvas_width = 200;
        int canvas_height = 240;
        auto loss_canvas = Canvas(canvas_width, canvas_height);

        if (!loss_history.empty()) {
            // Find min/max for scaling
            float min_loss = *std::min_element(loss_history.begin(), loss_history.end());
            float max_loss = *std::max_element(loss_history.begin(), loss_history.end());

            // Ensure some range
            if (max_loss - min_loss < 0.001f) {
                max_loss = min_loss + 1.0f;
            }

            // Draw loss curve
            size_t num_points = loss_history.size();
            float x_scale = static_cast<float>(canvas_width - 1) / std::max(1UL, num_points - 1);
            float y_scale = static_cast<float>(canvas_height - 1) / (max_loss - min_loss);

            for (size_t i = 1; i < num_points; ++i) {
                int x1 = static_cast<int>((i - 1) * x_scale);
                int x2 = static_cast<int>(i * x_scale);
                int y1 = canvas_height - 1 -
                         static_cast<int>((loss_history[i - 1] - min_loss) * y_scale);
                int y2 =
                    canvas_height - 1 - static_cast<int>((loss_history[i] - min_loss) * y_scale);

                // Clamp coordinates
                y1 = std::clamp(y1, 0, canvas_height - 1);
                y2 = std::clamp(y2, 0, canvas_height - 1);

                loss_canvas.DrawPointLine(x1, y1, x2, y2, Color::Green);
            }
        }

        auto loss_graph = vbox({
            text("Loss Curve") | bold | center,
            separator(),
            canvas(std::move(loss_canvas)) | flex,
            hbox({
                text("Points: " + std::to_string(loss_history.size())),
                filler(),
                loss_history.empty()
                    ? text("")
                    : text("Current: " + format_float(loss_history.back())),
            }) | dim,
        }) | border;

        // Build log panel with colored messages
        auto colorize_log = [](const std::string& msg) -> Element {
            // Error messages - red
            if (msg.find("Error") != std::string::npos || msg.find("error") != std::string::npos ||
                msg.find("failed") != std::string::npos || msg.find("Failed") != std::string::npos) {
                return text(msg) | color(Color::Red);
            }
            // Success/completion messages - green
            if (msg.find("complete") != std::string::npos ||
                msg.find("Complete") != std::string::npos ||
                msg.find("Final") != std::string::npos) {
                return text(msg) | color(Color::Green) | bold;
            }
            // Epoch completion with accuracy - cyan
            if (msg.find("Test Acc:") != std::string::npos) {
                return text(msg) | color(Color::Cyan);
            }
            // Batch progress logs - yellow
            if (msg.find("Batch") != std::string::npos && msg.find("Loss:") != std::string::npos) {
                return text(msg) | color(Color::Yellow);
            }
            // Device/model info - magenta
            if (msg.find("device:") != std::string::npos ||
                msg.find("params:") != std::string::npos) {
                return text(msg) | color(Color::Magenta);
            }
            // Loading messages - blue
            if (msg.find("Loading") != std::string::npos || msg.find("Train:") != std::string::npos ||
                msg.find("Test:") != std::string::npos) {
                return text(msg) | color(Color::Blue);
            }
            // Starting messages - bright white
            if (msg.find("Starting") != std::string::npos) {
                return text(msg) | color(Color::GreenLight);
            }
            // Default - dim
            return text(msg) | dim;
        };

        Elements log_elements;
        log_elements.push_back(text("Log") | bold | center);
        log_elements.push_back(separator());
        for (const auto& msg : log_messages) {
            log_elements.push_back(colorize_log(msg));
        }
        while (log_elements.size() < 8) {  // Reduced height to make room for loss curve
            log_elements.push_back(text(""));
        }
        auto log_panel = vbox(std::move(log_elements)) | border;

        // Build GPU stats panel (nvtop-style)
        auto build_gpu_panel = [&](const GpuStats& gpu) -> Element {
            float mem_fraction = gpu.memory_total_mb > 0
                                     ? static_cast<float>(gpu.memory_used_mb) / gpu.memory_total_mb
                                     : 0.0f;
            float util_fraction = gpu.utilization_percent / 100.0f;

            std::string mem_str = std::to_string(gpu.memory_used_mb) + "/" +
                                  std::to_string(gpu.memory_total_mb) + " MiB";
            std::string power_str = std::to_string(gpu.power_watts) + "/" +
                                    std::to_string(gpu.power_limit_watts) + " W";

            // Color temperature based on value
            auto temp_color = Color::Green;
            if (gpu.temperature_celsius >= 80) {
                temp_color = Color::Red;
            } else if (gpu.temperature_celsius >= 65) {
                temp_color = Color::Yellow;
            }

            // Compact GPU name (remove "NVIDIA " prefix if present)
            std::string short_name = gpu.name;
            if (short_name.substr(0, 7) == "NVIDIA ") {
                short_name = short_name.substr(7);
            }
            // Truncate long names
            if (short_name.length() > 22) {
                short_name = short_name.substr(0, 19) + "...";
            }

            return vbox({
                hbox({text("GPU " + std::to_string(gpu.gpu_index) + ": "),
                      text(short_name) | color(Color::Cyan)}),
                hbox({text("Util: "),
                      gauge(util_fraction) | color(Color::Green) | flex,
                      text(" " + std::to_string(gpu.utilization_percent) + "%")}),
                hbox({text("Mem:  "),
                      gauge(mem_fraction) | color(Color::Blue) | flex,
                      text(" " + mem_str) | dim}),
                hbox({text("Temp: "),
                      text(std::to_string(gpu.temperature_celsius) + "°C") | color(temp_color),
                      text("  Pwr: "),
                      text(power_str) | dim}),
            });
        };

        Element gpu_panel;
        if (gpu_stats_list.empty()) {
            gpu_panel = vbox({
                text("GPU Stats") | bold | center,
                separator(),
                text("No GPU detected") | dim | center,
                text("(CPU training)") | dim | center,
            }) | border;
        } else {
            Elements gpu_elements;
            gpu_elements.push_back(text("GPU Stats") | bold | center);
            gpu_elements.push_back(separator());
            for (size_t i = 0; i < gpu_stats_list.size(); ++i) {
                if (i > 0) {
                    gpu_elements.push_back(separator());
                }
                gpu_elements.push_back(build_gpu_panel(gpu_stats_list[i]));
            }
            gpu_panel = vbox(std::move(gpu_elements)) | border;
        }

        // Build status bar
        Element status;
        if (complete) {
            status =
                text(" Training Complete! Press 'q' to exit. ") | color(Color::Green) | bold;
        } else if (state_.training_active.load()) {
            status = text(" Training in progress... Press 'q' to quit. ") | color(Color::Yellow);
        } else {
            status = text(" Waiting for training to start... ") | dim;
        }

        // Compose full layout with GPU panel and larger loss curve
        // Left column: Progress, Stats, GPU (stacked vertically)
        auto left_column = vbox({
            progress_panel,
            stats_panel,
            gpu_panel,
        });

        // Right column: Loss graph takes most space, log at bottom
        auto right_column = vbox({
            loss_graph | flex,  // Loss curve fills available vertical space
            log_panel,
        });

        auto main_content = hbox({
            left_column | size(WIDTH, EQUAL, 38),
            right_column | flex,
        });

        auto title = text(" MNIST Training Dashboard ") | bold | center | color(Color::Cyan);

        return vbox({
            title,
            separator(),
            main_content | flex,
            separator(),
            status | center,
        });
    });

    // Handle keyboard input
    auto component = CatchEvent(renderer, [&](Event event) {
        if (event == Event::Character('q') || event == Event::Character('Q')) {
            screen.ExitLoopClosure()();
            return true;
        }
        return false;
    });

    // Refresh loop - update UI periodically
    std::atomic<bool> refresh_ui{true};
    std::thread refresh_thread([&] {
        int gpu_poll_counter = 0;
        constexpr int GPU_POLL_INTERVAL = 10;  // Poll GPU every 10 * 100ms = 1 second

        // Initial GPU poll
        state_.update_gpu_stats_list(poll_all_gpu_stats());

        while (refresh_ui.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            screen.PostEvent(Event::Custom);

            // Poll GPU stats periodically (every ~1 second to avoid overhead)
            gpu_poll_counter++;
            if (gpu_poll_counter >= GPU_POLL_INTERVAL) {
                state_.update_gpu_stats_list(poll_all_gpu_stats());
                gpu_poll_counter = 0;
            }

            // Auto-exit when training completes (after small delay)
            if (state_.training_complete.load()) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                screen.ExitLoopClosure()();
                break;
            }
        }
    });

    // Run the UI
    screen.Loop(component);

    // Cleanup
    refresh_ui.store(false);
    if (refresh_thread.joinable()) {
        refresh_thread.join();
    }
}

}  // namespace libtorch_cpp
