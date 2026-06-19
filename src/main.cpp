#include <iostream>
#include <memory>
#include <thread>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <vector>
namespace fs = std::filesystem;
#include "core/Config.hpp"
#include "core/Json.hpp"
#include "core/ModelHub.hpp"
#include "core/CudaBackend.hpp"
#include "core/PluginSystem.hpp"
#include "core/MetricsCollector.hpp"
#include "core/BenchmarkRunner.hpp"
#include "core/Serve.hpp"
#include "orchestrator/Orchestrator.hpp"
#include "agents/MetricAgent.hpp"
#include "agents/InferenceAgent.hpp"
#include "agents/OptimizationAgent.hpp"
#include "agents/LoadingAgent.hpp"
#include "skills/SkillQuantization.hpp"
#include "skills/SkillPruningLite.hpp"
#include "skills/SkillMemoryAlloc.hpp"
#include "skills/SkillProfiling.hpp"
#include "agents/SpecAgent.hpp"
#include "core/MemoryStore.hpp"

using namespace oraculo;

static void cmd_sensors(int argc, char* argv[]) {
    bool continuous = argc > 2 && (std::strcmp(argv[2], "-w") == 0 || std::strcmp(argv[2], "--watch") == 0);

    HardwareMonitor monitor;

    std::cout << "=== oraculo sensors ===\n\n";

    do {
        auto snap = monitor.sample();
        auto devices = monitor.enumerateDevices();

        std::cout << "RAM:      " << snap.ram_available / (1024.0 * 1024)
                  << " MB free / " << snap.ram_total / (1024.0 * 1024)
                  << " MB total (" << snap.ram_usage_ratio() * 100 << "% used)\n";

        if (snap.vram_total > 0) {
            std::cout << "VRAM:     " << snap.vram_available / (1024.0 * 1024)
                      << " MB free / " << snap.vram_total / (1024.0 * 1024)
                      << " MB total (" << snap.vram_usage_ratio() * 100 << "% used)\n";
        }

        std::cout << "CPU:      " << snap.cpu_cores_available
                  << " cores @ " << snap.cpu_utilization * 100 << "%\n";

        std::cout << "Devices:";
        for (const auto& d : devices) {
            if (d.available) {
                std::cout << " " << d.name;
            }
        }

        // NVIDIA GPU detection (runtime dlopen of NVML)
        if (detectNvidiaGPU()) {
            CudaBackend cuda(0);
            std::cout << "\nNVIDIA:  " << cuda.deviceName()
                      << " | VRAM: " << (cuda.deviceMemoryTotal() / (1024*1024))
                      << " MB free / " << (cuda.deviceMemoryTotal() / (1024*1024))
                      << " MB total";
        }
        std::cout << "\n\n";

        if (continuous) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        }
    } while (continuous);
}

static void cmd_workflow(int argc, char* argv[]) {
    auto config = default_config();
    auto mem_mgr = std::make_unique<MemoryManager>();
    Orchestrator orchestrator(std::move(mem_mgr));

    bool parallel = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parallel") == 0) parallel = true;
    }

    auto metric_agent = std::make_shared<MetricAgent>();
    metric_agent->attachSkill(std::make_unique<SkillProfiling>());
    orchestrator.registerAgent(metric_agent);

    auto loading_agent = std::make_shared<LoadingAgent>();
    loading_agent->setModelPath(config.model_path);
    orchestrator.registerAgent(loading_agent);

    auto inference_agent = std::make_shared<InferenceAgent>();
    orchestrator.registerAgent(inference_agent);

    auto opt_agent = std::make_shared<OptimizationAgent>();
    opt_agent->attachSkill(std::make_unique<SkillQuantization>(OptimizationType::QuantizationINT8));
    opt_agent->attachSkill(std::make_unique<SkillPruningLite>());
    opt_agent->attachSkill(std::make_unique<SkillMemoryAlloc>());
    orchestrator.registerAgent(opt_agent);

    orchestrator.onResourceUpdate([](const ResourceSnapshot& snap) {
        std::cout << "[Monitor] RAM: " << snap.ram_usage_ratio() * 100 << "% used\n";
    });

    orchestrator.onMetricUpdate([](const ModelMetrics& metrics) {
        std::cout << "[Monitor] Model: " << metrics.model_name
                  << " | Params: " << metrics.parameter_count << "\n";
    });

    WorkflowSpec spec;
    spec.agent_sequence = {"MetricAgent", "LoadingAgent", "InferenceAgent", "OptimizationAgent"};
    spec.parallel_execution = parallel;
    spec.continuous_monitoring = false;
    spec.monitor_interval_ms = 1000.0;
    spec.min_acceptable_score = 0.3;

    std::cout << "Starting " << (parallel ? "parallel " : "") << "workflow: ";
    for (const auto& name : spec.agent_sequence) {
        std::cout << name << " -> ";
    }
    std::cout << "done\n\n";

    orchestrator.runWorkflow(spec);

    auto plan = orchestrator.proposeOptimization();
    if (plan.type != OptimizationType::None) {
        std::cout << "[Orchestrator] Proposed optimization: "
                  << static_cast<int>(plan.type) << "\n";
        std::cout << "[Orchestrator] Expected memory reduction: "
                  << plan.expected_memory_reduction_ratio * 100 << "%\n";
        std::cout << "[Orchestrator] Accuracy impact: "
                  << plan.expected_accuracy_impact * 100 << "%\n";
    }
}

static void cmd_optimize() {
    auto config = default_config();
    auto mem_mgr = std::make_unique<MemoryManager>();
    Orchestrator orchestrator(std::move(mem_mgr));

    auto metric_agent = std::make_shared<MetricAgent>();
    metric_agent->attachSkill(std::make_unique<SkillProfiling>());
    orchestrator.registerAgent(metric_agent);

    auto loading_agent = std::make_shared<LoadingAgent>();
    if (!config.model_path.empty()) {
        loading_agent->setModelPath(config.model_path);
    }
    orchestrator.registerAgent(loading_agent);

    auto inference_agent = std::make_shared<InferenceAgent>();
    orchestrator.registerAgent(inference_agent);

    auto opt_agent = std::make_shared<OptimizationAgent>();
    opt_agent->attachSkill(std::make_unique<SkillQuantization>(OptimizationType::QuantizationINT8));
    opt_agent->attachSkill(std::make_unique<SkillPruningLite>());
    opt_agent->attachSkill(std::make_unique<SkillMemoryAlloc>());
    orchestrator.registerAgent(opt_agent);

    // Run initial pass
    {
        WorkflowSpec spec;
        spec.agent_sequence = {"MetricAgent", "LoadingAgent", "InferenceAgent", "OptimizationAgent"};
        spec.continuous_monitoring = false;
        std::cout << "Initial pass: ";
        for (const auto& name : spec.agent_sequence) {
            std::cout << name << " -> ";
        }
        std::cout << "done\n";
        orchestrator.runWorkflow(spec);
    }

    // Automatic optimization loop
    std::cout << "\n--- Optimization Loop ---\n";
    const int max_iterations = 5;
    for (int i = 0; i < max_iterations; ++i) {
        auto snap = orchestrator.currentResources();
        double usage = snap.ram_usage_ratio();

        std::cout << "\nIteration " << (i + 1) << "/" << max_iterations
                  << " | RAM: " << (usage * 100) << "% used\n";

        if (usage < 0.80) {
            std::cout << "Resources healthy. Stopping.\n";
            break;
        }

        auto plan = orchestrator.proposeOptimization();
        if (plan.type == OptimizationType::None) {
            std::cout << "No optimization needed.\n";
            break;
        }

        std::cout << "Applying: type=" << static_cast<int>(plan.type)
                  << " expected_reduction=" << (plan.expected_memory_reduction_ratio * 100) << "%\n";

        orchestrator.applyOptimization(plan);

        auto after = orchestrator.currentResources();
        std::cout << "Result: RAM "
                  << (after.ram_usage_ratio() * 100) << "% used"
                  << " ("
                  << (after.ram_available / (1024.0 * 1024))
                  << " MB free)\n";
    }

    std::cout << "\nOptimization complete.\n";
}

static void cmd_model_list() {
    ModelHub hub;
    auto cached = hub.listCached();

    if (cached.empty()) {
        std::cout << "No cached models.\n";
        return;
    }

    std::cout << std::left
              << std::setw(40) << "Model ID"
              << std::setw(24) << "Filename"
              << std::setw(12) << "Size"
              << std::setw(10) << "Verified"
              << std::setw(10) << "Audited"
              << "\n"
              << std::string(96, '-') << "\n";

    for (const auto& e : cached) {
        std::string size_str = e.file_size > 0
            ? std::to_string(e.file_size / (1024 * 1024)) + " MB"
            : "-";
        std::cout << std::left
                  << std::setw(40) << e.model_id.substr(0, 39)
                  << std::setw(24) << e.filename.substr(0, 23)
                  << std::setw(12) << size_str
                  << std::setw(10) << (e.verified ? "yes" : "no")
                  << std::setw(10) << (e.audit_passed ? "yes" : "no")
                  << "\n";
    }
    std::cout << "\nTotal: " << cached.size() << " model(s)\n";
}

static void cmd_model_search(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: oraculo model search <query>\n"
                  << "  query: Search term for HuggingFace models\n";
        return;
    }

    ModelHub hub;
    std::string query = argv[3];
    for (int i = 4; i < argc; ++i) {
        query += " " + std::string(argv[i]);
    }

    std::cout << "Searching HuggingFace for \"" << query << "\" ...\n\n";
    auto results = hub.searchRemote(query);

    if (results.empty()) {
        std::cout << "No results found.\n";
        return;
    }

    std::cout << std::left
              << std::setw(56) << "Model ID"
              << std::setw(20) << "Pipeline"
              << std::setw(14) << "Downloads"
              << "Files"
              << "\n"
              << std::string(120, '-') << "\n";

    for (const auto& r : results) {
        std::string dl = r.downloads > 0
            ? std::to_string(r.downloads / 1000) + "K" : "-";
        std::string files;
        for (size_t i = 0; i < r.sibling_files.size() && i < 3; ++i) {
            if (!files.empty()) files += ", ";
            files += r.sibling_files[i];
        }
        if (r.sibling_files.size() > 3) files += ", ...";

        std::cout << std::left
                  << std::setw(56) << r.model_id.substr(0, 55)
                  << std::setw(20) << r.pipeline_tag.substr(0, 19)
                  << std::setw(14) << dl
                  << files
                  << "\n";
    }
}

static void cmd_model_download(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: oraculo model download <model_id> <filename> [--all]\n"
                  << "  model_id: HuggingFace model ID (e.g. meta-llama/Llama-3.2-3B)\n"
                  << "  filename: GGUF file to download (e.g. Llama-3.2-3B.Q4_K_M.gguf)\n"
                  << "  --all:    Also download config.json, tokenizer.json, etc.\n";
        return;
    }

    ModelHub hub;
    std::string model_id = argv[3];
    std::string filename = argv[4];
    bool all = false;

    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all") == 0) all = true;
    }

    std::cout << "Downloading " << model_id << "/" << filename << " ...\n";

    bool ok;
    if (all) {
        ok = hub.downloadAll(model_id, filename);
    } else {
        ok = hub.download(model_id, filename);
    }

    if (ok) {
        std::cout << "Done. Cached at " << hub.getPath(model_id, filename) << "\n";
        if (all) {
            auto* entry = hub.find(model_id);
            if (entry && !entry->sibling_files.empty()) {
                std::cout << "Siblings (" << entry->sibling_files.size() << "):\n";
                for (const auto& s : entry->sibling_files) {
                    std::cout << "  " << s << "\n";
                }
            }
        }
    } else {
        std::cerr << "Download failed.\n";
    }
}

static void cmd_model_audit(int argc, char* argv[]) {
    ModelHub hub;

    if (argc > 3) {
        std::string model_id = argv[3];
        auto result = hub.audit(model_id);
        std::cout << "Audit: " << result.summary << "\n";
        for (const auto& w : result.warnings) {
            std::cout << "  Warning: " << w << "\n";
        }
    } else {
        auto result = hub.auditAll();
        std::cout << "Audit All: " << result.summary << "\n";
        for (const auto& w : result.warnings) {
            std::cout << "  Warning: " << w << "\n";
        }
    }
}

static void cmd_model(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: oraculo model <subcommand> [args]\n"
                  << "Subcommands:\n"
                  << "  list                     List cached models\n"
                  << "  search <query>           Search HuggingFace models\n"
                  << "  download <id> <file>     Download a model from HuggingFace\n"
                  << "    --all                    Also download config, tokenizer, etc.\n"
                  << "  audit [id]               Audit all or a specific model\n";
        return;
    }

    const char* sub = argv[2];
    if (std::strcmp(sub, "list") == 0) {
        cmd_model_list();
    } else if (std::strcmp(sub, "search") == 0) {
        cmd_model_search(argc, argv);
    } else if (std::strcmp(sub, "download") == 0) {
        cmd_model_download(argc, argv);
    } else if (std::strcmp(sub, "audit") == 0) {
        cmd_model_audit(argc, argv);
    } else {
        std::cerr << "Unknown model subcommand: " << sub << "\n";
    }
}

static void cmd_metrics(int argc, char* argv[]) {
    bool watch = false;
    bool prometheus = false;
    bool json_output = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "-w") == 0 || std::strcmp(argv[i], "--watch") == 0) watch = true;
        if (std::strcmp(argv[i], "--prometheus") == 0) prometheus = true;
        if (std::strcmp(argv[i], "--json") == 0) json_output = true;
    }

    MetricsCollector mc;

    do {
        mc.poll();

        if (prometheus) {
            std::cout << mc.toPrometheus();
        } else if (json_output) {
            std::cout << mc.toJSON();
        } else {
            auto s = mc.snapshot();
            std::cout << "RAM: " << s.ram_used_pct << "% used"
                      << " (" << static_cast<uint64_t>(s.ram_available) / (1024*1024) << " MB free)\n";
            std::cout << "CPU: " << (s.cpu_util * 100) << "%  GPU: " << (s.gpu_util * 100) << "%\n";
            std::cout << "Requests: " << s.requests_total
                      << " | Inferences: " << s.inferences_total
                      << " | Tokens: " << s.tokens_total << "\n";
            std::cout << "Cache: " << s.cache_hits << " hits / " << s.cache_misses << " misses"
                      << " | Models: " << s.cached_models << " cached / " << s.loaded_models << " loaded\n";
            std::cout << "Optimizations: " << s.optimizations_total
                      << " | Downloaded: " << (s.downloaded_bytes / (1024*1024)) << " MB\n";
        }

        if (watch) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            if (!prometheus && !json_output) std::cout << "\033[6A"; // move up 6 lines
        }
    } while (watch);
}

static void cmd_plugin(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: oraculo plugin <subcommand> [args]\n"
                  << "Subcommands:\n"
                  << "  list                     List loaded plugins\n"
                  << "  load <path>              Load a plugin from .dylib/.so\n"
                  << "  unload <name>            Unload a plugin by name\n"
                  << "  reload <name>            Hot-reload a plugin\n"
                  << "  scan [dir]               Search for plugins in directory\n";
        return;
    }

    PluginManager pm;
    const char* sub = argv[2];

    if (std::strcmp(sub, "list") == 0) {
        auto names = pm.listPlugins();
        if (names.empty()) {
            std::cout << "No plugins loaded.\n";
            return;
        }
        std::cout << "Loaded plugins (" << names.size() << "):\n";
        for (const auto& n : names) {
            std::cout << "  " << n << "\n";
        }
    } else if (std::strcmp(sub, "load") == 0) {
        if (argc < 4) {
            std::cerr << "Usage: oraculo plugin load <path>\n";
            return;
        }
        if (pm.loadPlugin(argv[3])) {
            std::cout << "Plugin loaded.\n";
        } else {
            std::cerr << "Failed to load plugin.\n";
        }
    } else if (std::strcmp(sub, "unload") == 0) {
        if (argc < 4) {
            std::cerr << "Usage: oraculo plugin unload <name>\n";
            return;
        }
        if (pm.unloadPlugin(argv[3])) {
            std::cout << "Plugin unloaded.\n";
        } else {
            std::cerr << "Plugin not found.\n";
        }
    } else if (std::strcmp(sub, "reload") == 0) {
        if (argc < 4) {
            std::cerr << "Usage: oraculo plugin reload <name>\n";
            return;
        }
        if (pm.hotReload(argv[3])) {
            std::cout << "Plugin hot-reloaded.\n";
        } else {
            std::cerr << "Failed to hot-reload plugin.\n";
        }
    } else if (std::strcmp(sub, "scan") == 0) {
        std::string dir = argc > 3 ? argv[3] : pm.defaultPluginDir();
        auto found = pm.searchPluginDir(dir);
        if (found.empty()) {
            std::cout << "No plugins found in " << dir << "\n";
        } else {
            std::cout << "Plugins in " << dir << ":\n";
            for (const auto& p : found) {
                std::cout << "  " << p << "\n";
            }
        }
    } else {
        std::cerr << "Unknown plugin subcommand: " << sub << "\n";
    }
}

static void cmd_benchmark(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: oraculo benchmark <model_path> [--iterations N] [--csv]\n";
        return;
    }

    std::string model_path = argv[2];
    int iterations = 3;
    bool csv_output = false;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
            if (iterations < 1) iterations = 1;
        } else if (std::strcmp(argv[i], "--csv") == 0) {
            csv_output = true;
        }
    }

    BenchmarkRunner runner(model_path, iterations);
    if (!runner.run()) {
        std::cerr << "Benchmark failed.\n";
        return;
    }

    if (csv_output) {
        std::cout << runner.report().toCSV();
    } else {
        runner.report().printSummary();
    }
}

static void cmd_serve(int argc, char* argv[]) {
    int port = 8080;
    bool agent_mode = false;
    std::string api_key;
    struct ModelEntry {
        std::string name;
        std::string path;
        std::string mmproj_path;
        uint32_t ctx_size{4096};
    };
    std::vector<ModelEntry> models;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--agent-mode") == 0) {
            agent_mode = true;
        } else if (std::strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            api_key = argv[++i];
        } else if (std::strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) {
            uint32_t sz = static_cast<uint32_t>(std::atoi(argv[++i]));
            if (models.empty()) {
                std::cerr << "Error: --ctx-size must be specified after --model" << std::endl;
                return;
            }
            models.back().ctx_size = sz;
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            std::string val = argv[++i];
            auto eq = val.find('=');
            if (eq != std::string::npos) {
                models.push_back({val.substr(0, eq), val.substr(eq + 1), ""});
            } else {
                std::string path = val;
                std::string stem = fs::path(path).stem().string();
                models.push_back({stem, path, ""});
            }
        } else if (std::strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) {
            if (models.empty()) {
                std::cerr << "Error: --mmproj must follow a --model" << std::endl;
                return;
            }
            models.back().mmproj_path = argv[++i];
        }
    }

    if (models.empty()) {
        // Try default config
        auto config = default_config();
        if (!config.model_path.empty() && config.model_path != "models/default.gguf") {
            std::string stem = fs::path(config.model_path).stem().string();
            models.push_back({stem, config.model_path});
        }
    }

    ServeHandler server(port, agent_mode);
    if (!api_key.empty()) server.setApiKey(api_key);

    for (const auto& entry : models) {
        server.addModel(entry.name, entry.path, entry.mmproj_path, entry.ctx_size);
        std::cout << "Model: " << entry.name << " -> " << entry.path;
        if (!entry.mmproj_path.empty()) {
            std::cout << " [mmproj: " << entry.mmproj_path << "]";
        }
        std::cout << "\n";
    }

    std::cout << "Starting server on http://localhost:" << port << "\n";
    std::cout << "Endpoints:\n";
    std::cout << "  GET  /                        Chat UI (Matrix-style)\n";
    std::cout << "  GET  /health                  Health check\n";
    std::cout << "  GET  /v1/models               List available models\n";
    std::cout << "  POST /v1/chat/completions     Chat completions (OpenAI-compatible)\n";
    std::cout << "\nOpen http://localhost:" << port << " in your browser.\n";
    std::cout << "Press Ctrl+C to stop.\n";

    server.start();
}

static void cmd_perplexity(int argc, char* argv[]) {
    std::string model_path;
    std::string dataset_path;

    for (int i = 2; i < argc; ++i) {
        if (argv[i][0] != '-' && model_path.empty()) {
            model_path = argv[i];
        } else if (std::strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            dataset_path = argv[++i];
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: no model path specified\n";
        std::cout << "Usage: oraculo perplexity <model.gguf> -d <dataset.txt>\n";
        return;
    }
    if (dataset_path.empty()) {
        std::cerr << "Error: no dataset file specified (use -d <file>)\n";
        return;
    }

    // Read dataset
    std::ifstream file(dataset_path, std::ios::in | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open dataset file: " << dataset_path << "\n";
        return;
    }
    std::stringstream ss;
    ss << file.rdbuf();
    std::string dataset = ss.str();
    file.close();

    std::cout << "Loading model: " << model_path << "\n";

    auto backend = ModelBackend::create("llama");
    if (!backend) {
        std::cerr << "Error: llama.cpp backend not available\n";
        return;
    }

    if (!backend->load(model_path)) {
        std::cerr << "Error: failed to load model\n";
        return;
    }

    auto m = backend->metrics();
    std::cout << "Model: " << m.model_name
              << " (" << (m.parameter_count / 1000000) << "M params)"
              << " | ctx: " << backend->context_length() << "\n";
    std::cout << "Dataset: " << dataset_path
              << " (" << dataset.size() << " bytes"
              << " | " << dataset.size() / 1000 << "K chars)\n\n";

    std::cout << "Computing perplexity...\n";
    auto result = backend->perplexity(dataset);

    if (!result.valid) {
        std::cerr << "Error: " << result.error_msg << "\n";
        return;
    }

    std::cout << "\n=== Perplexity Results ===\n";
    std::cout << "  Perplexity:       " << std::fixed << std::setprecision(4) << result.perplexity << "\n";
    std::cout << "  Cross-entropy:    " << result.cross_entropy << "\n";
    std::cout << "  Processed tokens: " << result.processed_tokens;
    if (result.total_tokens > 0) {
        std::cout << " / " << result.total_tokens
                  << " (" << (100 * result.processed_tokens / result.total_tokens) << "%)";
    }
    std::cout << "\n";
}

static void cmd_setup(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: oraculo setup <continue|config>\n";
        return;
    }
    std::string sub = argv[2];
    if (sub == "continue") {
        // Generate .continue/config.yaml
        fs::path config_dir = fs::current_path() / ".continue";
        fs::create_directories(config_dir);
        fs::path config_path = config_dir / "config.yaml";

        // Detect model path from default config
        auto cfg = default_config();
        std::string model_path = cfg.model_path;
        if (model_path.empty() || model_path == "models/default.gguf") {
            model_path = "models/Qwen_Qwen3.5-4B-Q4_K_M.gguf";
        }
        std::string model_name = fs::path(model_path).stem().string();

        std::string yaml =
            "models:\n"
            "  - name: " + model_name + "\n"
            "    provider: openai\n"
            "    role: model\n"
            "    model: " + model_name + "\n"
            "    apiBase: http://localhost:8080/v1\n"
            "    apiType: openai\n"
            "    capabilities:\n"
            "      - tool_use\n"
            "      - agent\n"
            "    apiKey: none\n\n"
            "tabAutocompleteModel:\n"
            "  title: " + model_name + "\n"
            "  provider: openai\n"
            "  model: " + model_name + "\n"
            "  apiBase: http://localhost:8080/v1\n"
            "  apiKey: none\n\n"
            "slashCommands:\n"
            "  - name: \"edit\"\n"
            "    description: \"Edit the current file with AI\"\n"
            "    params:\n"
            "      - key: \"instructions\"\n"
            "        description: \"What to change\"\n"
            "        required: true\n"
            "  - name: \"comment\"\n"
            "    description: \"Write comments for the current file\"\n"
            "    params:\n"
            "      - key: \"instructions\"\n"
            "        description: \"What to comment\"\n"
            "        required: false\n\n"
            "experimental:\n"
            "  fastChecks: true\n";

        std::ofstream out(config_path.string());
        if (!out.is_open()) {
            std::cerr << "Error: cannot write " << config_path << "\n";
            return;
        }
        out << yaml;
        out.close();
        std::cout << "Wrote " << config_path << "\n";
        std::cout << "Reload VS Code (Developer: Reload Window) to apply.\n";
    } else if (sub == "config") {
        std::cout << "Current config:\n";
        auto cfg = default_config();
        std::cout << "  model_path: " << cfg.model_path << "\n";
    } else {
        std::cerr << "Unknown setup subcommand: " << sub << "\n";
    }
}

static void cmd_memory(int argc, char* argv[]) {
    MemoryStore mem;
    mem.load();

    std::string sub = (argc > 2) ? argv[2] : "list";

    if (sub == "list") {
        auto entries = mem.recentEntries(20);
        std::cout << "Memory entries (" << mem.size() << " total):\n";
        for (const auto& e : entries) {
            std::cout << "  [" << e.type << "] " << e.id
                      << " (" << e.content.size() << " bytes)\n";
            if (!e.tags.empty()) {
                std::cout << "    tags: ";
                for (size_t i = 0; i < e.tags.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << e.tags[i];
                }
                std::cout << "\n";
            }
        }
    } else if (sub == "search" && argc > 3) {
        std::string query = argv[3];
        int top_k = (argc > 4) ? std::atoi(argv[4]) : 5;
        std::cout << "Searching for: " << query << "\n\n";
        auto results = mem.search(query, top_k);
        if (results.empty()) {
            std::cout << "No results found.\n";
        } else {
            for (const auto& r : results) {
                std::cout << "--- [" << r.type << "] " << r.id << " ---\n"
                          << r.content.substr(0, 300)
                          << (r.content.size() > 300 ? "..." : "") << "\n\n";
            }
        }
    } else if (sub == "add" && argc > 3) {
        std::string type = (argc > 4) ? argv[3] : "manual";
        std::string content = argv[argc - 1];
        // Read content from stdin if too short
        if (content.size() < 10) {
            std::string line;
            while (std::getline(std::cin, line)) {
                content += line + "\n";
            }
        }
        MemoryEntry e;
        e.type = type;
        e.content = content;
        e.tags = {"manual"};
        mem.addEntry(e);
        mem.save();
        std::cout << "Added memory entry: " << e.id << "\n";
    } else if (sub == "remove" && argc > 3) {
        if (mem.removeEntry(argv[3])) {
            mem.save();
            std::cout << "Removed entry: " << argv[3] << "\n";
        } else {
            std::cout << "Entry not found: " << argv[3] << "\n";
        }
    } else {
        std::cout << "Usage: oraculo memory <subcommand> [args]\n\n"
                  << "Subcommands:\n"
                  << "  list                  Show recent memory entries\n"
                  << "  search <query> [k]    Semantic search (top-k results)\n"
                  << "  add <type> <content>  Add a memory entry\n"
                  << "  remove <id>           Remove a memory entry\n";
    }
}

static void cmd_spec(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: oraculo spec <request>\n"
                  << "       oraculo spec --file <path>\n"
                  << "Run spec-driven development from a request.\n";
        return;
    }

    std::string request;
    std::string model_path;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            std::ifstream f(argv[++i]);
            if (f.is_open()) {
                std::stringstream ss;
                ss << f.rdbuf();
                request = ss.str();
            } else {
                std::cerr << "Error: cannot open " << argv[i] << "\n";
                return;
            }
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (request.empty()) {
            request = argv[i];
        }
    }

    if (request.empty()) {
        std::cerr << "Error: no request provided\n";
        return;
    }

    auto config = default_config();
    if (model_path.empty()) model_path = config.model_path;
    if (model_path.empty() || model_path == "models/default.gguf") {
        model_path = "models/Qwen_Qwen3.5-4B-Q4_K_M.gguf";
    }

    auto backend_uniq = ModelBackend::create("llama");
    if (!backend_uniq || !backend_uniq->load(model_path)) {
        std::cerr << "Error: cannot load model: " << model_path << "\n";
        return;
    }
    std::shared_ptr<ModelBackend> backend = std::move(backend_uniq);

    auto memory = std::make_shared<MemoryStore>();

    auto embed_fn = [&](const std::string& text) -> std::vector<float> {
        return backend->embed(text);
    };
    memory->setEmbedder(embed_fn);

    SpecAgent agent(backend, memory);
    agent.setRequest(request);
    OrchestrationContext ctx;
    agent.execute(ctx);

    std::cout << "\n=== Spec-Driven Development Results ===\n\n";

    std::cout << "--- Specification ---\n";
    std::cout << agent.result().spec << "\n\n";

    std::cout << "--- Generated Code ---\n";
    std::cout << agent.result().code << "\n\n";

    std::cout << "--- Test Results ---\n";
    std::cout << agent.result().test_results << "\n\n";

    std::cout << "Tests passed: " << (agent.result().tests_passed ? "YES" : "NO") << "\n";

    // Write generated code to a file
    if (!agent.result().code.empty()) {
        std::string outfile = "generated_output.txt";
        std::ofstream out(outfile);
        if (out.is_open()) {
            out << agent.result().code;
            out.close();
            std::cout << "Code written to: " << outfile << "\n";
            agent.mutableResult().files_written.push_back(outfile);
        }
    }
}

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [command] [args]\n\n"
              << "Commands:\n"
              << "  sensors             Show hardware sensors (one shot)\n"
              << "  sensors -w          Watch hardware sensors (continuous)\n"
              << "  workflow [--parallel]\n"
              << "                      Run optimization workflow (one-shot)\n"
              << "  optimize            Run automatic optimization pipeline\n"
              << "  serve               OpenAI-compatible API server\n"
              << "    --port N            Port to listen on (default: 8080)\n"
              << "    --api-key <key>     Require API key via Authorization: Bearer <key>\n"
              << "    --agent-mode        Enable agent/tool-calling defaults (temp=0.6, top_p=0.95)\n"
              << "    --model <path>      Path to GGUF model file (repeatable)\n"
              << "    --model <name>=<path>\n"
              << "    --mmproj <path>     Multimodal projector for the preceding --model\n"
              << "                        Named model (repeatable for multi-model)\n"
              << "  benchmark <path>    Profile model and export per-layer CSV\n"
              << "    --iterations N      Number of inference passes (default: 3)\n"
              << "    --csv               Output raw CSV instead of formatted table\n"
              << "  model list          List cached models\n"
              << "  model search <q>    Search HuggingFace models\n"
              << "  model download <id> <file> [--all]\n"
              << "                      Download model from HuggingFace\n"
              << "  model audit [id]    Audit cached model(s)\n"
              << "  metrics             Show system metrics (one-shot)\n"
              << "    --watch             Continuous refresh\n"
              << "    --prometheus        Prometheus text format\n"
              << "    --json              JSON format\n"
              << "  plugin list         List loaded plugins\n"
              << "  plugin load <path>  Load a plugin (.dylib/.so)\n"
              << "  plugin unload <nm>  Unload a plugin by name\n"
              << "  plugin reload <nm>  Hot-reload a plugin\n"
              << "  plugin scan [dir]   Search for plugins in directory\n"
              << "  perplexity <path>   Evaluate perplexity on a dataset\n"
              << "    -d <file>           Dataset text file (required)\n"
              << "  memory <sub> [args]  Persistent memory\n"
              << "    list                Show recent entries\n"
              << "    search <q> [k]      Semantic search (top-k)\n"
              << "    add <type> <text>   Add entry (or pipe stdin)\n"
              << "    remove <id>         Remove entry\n"
              << "  spec <request>      Spec-driven development workflow\n"
              << "    --file <path>       Read request from file\n"
              << "    --model <path>      Model to use\n"
              << "  setup <sub>         Setup helpers\n"
              << "    continue            Generate VS Code Continue config (.continue/config.yaml)\n"
              << "    config              Show current oraculo config\n"
              << "  help                Show this help\n";
}

int main(int argc, char* argv[]) {
    std::cout << "=== oraculo v" << PROJECT_VER << " ===\n\n";

    const char* cmd = argc > 1 ? argv[1] : "optimize";

    if (std::strcmp(cmd, "sensors") == 0) {
        cmd_sensors(argc, argv);
    } else if (std::strcmp(cmd, "workflow") == 0) {
        cmd_workflow(argc, argv);
    } else if (std::strcmp(cmd, "optimize") == 0) {
        cmd_optimize();
    } else if (std::strcmp(cmd, "serve") == 0) {
        cmd_serve(argc, argv);
    } else if (std::strcmp(cmd, "benchmark") == 0) {
        cmd_benchmark(argc, argv);
    } else if (std::strcmp(cmd, "model") == 0) {
        cmd_model(argc, argv);
    } else if (std::strcmp(cmd, "metrics") == 0) {
        cmd_metrics(argc, argv);
    } else if (std::strcmp(cmd, "plugin") == 0) {
        cmd_plugin(argc, argv);
    } else if (std::strcmp(cmd, "perplexity") == 0) {
        cmd_perplexity(argc, argv);
    } else if (std::strcmp(cmd, "memory") == 0) {
        cmd_memory(argc, argv);
    } else if (std::strcmp(cmd, "spec") == 0) {
        cmd_spec(argc, argv);
    } else if (std::strcmp(cmd, "setup") == 0) {
        cmd_setup(argc, argv);
    } else if (std::strcmp(cmd, "help") == 0 || std::strcmp(cmd, "--help") == 0) {
        print_usage(argv[0]);
    } else {
        std::cerr << "Unknown command: " << cmd << "\n";
        print_usage(argv[0]);
        return 1;
    }

    return 0;
}
