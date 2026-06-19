#include "core/PluginSystem.hpp"
#include "core/Logger.hpp"
#include "core/Types.hpp"

#include <dlfcn.h>
#include <dirent.h>
#include <sys/stat.h>
#include <cstring>
#include <algorithm>

namespace oraculo {

// ─── Helpers ─────────────────────────────────────────────────────────────────

static std::string dirname_of(const std::string& path) {
    auto slash = path.rfind('/');
    if (slash == std::string::npos) return ".";
    return path.substr(0, slash);
}

static bool has_suffix(const std::string& s, const std::string& suffix) {
    if (suffix.size() > s.size()) return false;
    return s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static int optimization_type_to_int(OptimizationType t) {
    return static_cast<int>(t);
}

// ─── PluginSkill ─────────────────────────────────────────────────────────────

PluginSkill::PluginSkill(std::shared_ptr<LoadedPlugin> plugin)
    : plugin_(std::move(plugin))
{
    if (plugin_ && plugin_->fn_create) {
        skill_handle_ = plugin_->fn_create();
    }
}

PluginSkill::~PluginSkill() {
    if (plugin_ && plugin_->fn_destroy && skill_handle_) {
        plugin_->fn_destroy(skill_handle_);
    }
}

std::string PluginSkill::name() const {
    return plugin_ && plugin_->info ? plugin_->info->name : "unknown";
}

SkillResult PluginSkill::execute(const SkillContext& ctx) {
    SkillResult result;

    if (!plugin_ || !plugin_->fn_execute || !skill_handle_) {
        result.success = false;
        result.message = "Plugin not loaded or missing execute function";
        return result;
    }

    // Convert C++ ResourceSnapshot → C oraculo_resources_t
    oraculo_resources_t cres;
    cres.ram_total = static_cast<double>(ctx.current_resources.ram_total);
    cres.ram_available = static_cast<double>(ctx.current_resources.ram_available);
    cres.vram_total = static_cast<double>(ctx.current_resources.vram_total);
    cres.vram_available = static_cast<double>(ctx.current_resources.vram_available);
    cres.cpu_utilization = static_cast<double>(ctx.current_resources.cpu_utilization);
    cres.gpu_utilization = static_cast<double>(ctx.current_resources.gpu_utilization);

    // Call plugin
    oraculo_skill_result_t cres_result = plugin_->fn_execute(skill_handle_, &cres);

    // Convert C result → SkillResult
    result.success = (cres_result.success != 0);
    if (!result.success) {
        result.message = cres_result.error_message;
    } else {
        result.message = plugin_->info ? plugin_->info->name : "plugin";
        result.message += " executed successfully";
    }

    // Populate metrics delta
    if (ctx.current_metrics.model_size_bytes > 0 && cres_result.expected_memory_reduction_ratio > 0) {
        result.metrics_delta.model_size_bytes = static_cast<MemoryBytes>(
            ctx.current_metrics.model_size_bytes * (1.0 - cres_result.expected_memory_reduction_ratio));
    }
    result.metrics_delta.parameter_count = ctx.current_metrics.parameter_count;

    return result;
}

MemoryBytes PluginSkill::estimatedMemoryRequirement() const {
    return 64ULL * 1024 * 1024; // default 64 MB for plugins
}

bool PluginSkill::isCompatibleWith(const ResourceSnapshot& resources) const {
    return resources.ram_available >= estimatedMemoryRequirement();
}

OptimizationType PluginSkill::optimizationType() const {
    if (!plugin_ || !plugin_->info) return OptimizationType::None;
    return static_cast<OptimizationType>(plugin_->info->optimization_type);
}

// ─── PluginManager ──────────────────────────────────────────────────────────

PluginManager::PluginManager() {
    LOG_INFO("PluginManager initialized");
}

PluginManager::~PluginManager() {
    // Unload in reverse order
    for (auto it = plugins_.rbegin(); it != plugins_.rend(); ++it) {
        unload(*it);
    }
    plugins_.clear();
}

std::string PluginManager::defaultPluginDir() const {
    const char* home = getenv("HOME");
    if (!home) home = getenv("USERPROFILE");
    if (!home) home = "/tmp";
    return std::string(home) + "/.cache/oraculo/plugins";
}

std::vector<std::string> PluginManager::searchPluginDir(const std::string& dir) const {
    std::vector<std::string> results;
    DIR* d = opendir(dir.c_str());
    if (!d) return results;

    struct dirent* entry;
    while ((entry = readdir(d)) != nullptr) {
        std::string name(entry->d_name);
        if (has_suffix(name, ".dylib") || has_suffix(name, ".so")) {
            results.push_back(dir + "/" + name);
        }
    }
    closedir(d);
    std::sort(results.begin(), results.end());
    return results;
}

bool PluginManager::loadPlugin(const std::string& path) {
    // Check if already loaded
    std::string abs_path = path;
    for (const auto& p : plugins_) {
        if (p->path == abs_path) {
            LOG_WARN("Plugin already loaded: %s", path.c_str());
            return true;
        }
    }

    return loadFromPath(abs_path);
}

bool PluginManager::loadFromPath(const std::string& path) {
    auto plugin = std::make_shared<LoadedPlugin>();
    plugin->path = path;

    // dlopen with RTLD_LOCAL to isolate plugin symbols
    plugin->handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!plugin->handle) {
        LOG_ERROR("Failed to load plugin %s: %s", path.c_str(), dlerror());
        return false;
    }

    // Resolve required symbols
    auto* info_ptr = reinterpret_cast<oraculo_plugin_info_t* (*)()>(
        dlsym(plugin->handle, "oraculo_plugin_info"));
    if (!info_ptr) {
        LOG_ERROR("Plugin %s missing oraculo_plugin_info: %s", path.c_str(), dlerror());
        dlclose(plugin->handle);
        return false;
    }
    plugin->info = info_ptr();
    if (!plugin->info) {
        LOG_ERROR("Plugin %s oraculo_plugin_info returned null", path.c_str());
        dlclose(plugin->handle);
        return false;
    }
    if (plugin->info->api_version != ORACULO_PLUGIN_API_VERSION) {
        LOG_ERROR("Plugin %s API version mismatch: got %d, expected %d",
                  path.c_str(), plugin->info->api_version, ORACULO_PLUGIN_API_VERSION);
        dlclose(plugin->handle);
        return false;
    }

    // Resolve skill lifecycle
    plugin->fn_create = reinterpret_cast<oraculo_skill_impl_t* (*)()>(
        dlsym(plugin->handle, "oraculo_skill_create"));
    plugin->fn_destroy = reinterpret_cast<void (*)(oraculo_skill_impl_t*)>(
        dlsym(plugin->handle, "oraculo_skill_destroy"));
    plugin->fn_execute = reinterpret_cast<oraculo_skill_result_t (*)(oraculo_skill_impl_t*, const oraculo_resources_t*)>(
        dlsym(plugin->handle, "oraculo_skill_execute"));
    plugin->fn_reset = reinterpret_cast<void (*)(oraculo_skill_impl_t*)>(
        dlsym(plugin->handle, "oraculo_skill_reset"));

    if (!plugin->fn_create || !plugin->fn_destroy || !plugin->fn_execute) {
        LOG_ERROR("Plugin %s missing required skill functions (create/destroy/execute)", path.c_str());
        dlclose(plugin->handle);
        return false;
    }

    plugins_.push_back(plugin);
    LOG_INFO("Plugin loaded: %s v%s (%s) from %s",
             plugin->info->name, plugin->info->version,
             plugin->info->description, path.c_str());
    return true;
}

void PluginManager::unload(std::shared_ptr<LoadedPlugin> plugin) {
    if (!plugin) return;

    if (plugin->handle) {
        LOG_INFO("Plugin unloaded: %s", plugin->info ? plugin->info->name : "unknown");
        dlclose(plugin->handle);
    }
    plugin->handle = nullptr;
    plugin->info = nullptr;
    plugin->fn_create = nullptr;
    plugin->fn_destroy = nullptr;
    plugin->fn_execute = nullptr;
    plugin->fn_reset = nullptr;
}

bool PluginManager::unloadPlugin(const std::string& name) {
    for (auto it = plugins_.begin(); it != plugins_.end(); ++it) {
        if ((*it)->name() == name) {
            unload(*it);
            plugins_.erase(it);
            return true;
        }
    }
    LOG_WARN("Plugin not found: %s", name.c_str());
    return false;
}

bool PluginManager::hotReload(const std::string& name) {
    auto plugin = findByName(name);
    if (!plugin) {
        LOG_WARN("Cannot hot-reload: plugin not loaded: %s", name.c_str());
        return false;
    }

    std::string path = plugin->path;
    unloadPlugin(name);
    return loadFromPath(path);
}

std::vector<std::string> PluginManager::listPlugins() const {
    std::vector<std::string> names;
    for (const auto& p : plugins_) {
        if (p->info) {
            names.push_back(std::string(p->info->name)
                + " v" + p->info->version
                + " [" + std::to_string(p->info->optimization_type) + "]"
                + " — " + p->info->description);
        }
    }
    return names;
}

std::unique_ptr<ISkill> PluginManager::createSkill(const std::string& name) {
    auto plugin = findByName(name);
    if (!plugin || !plugin->fn_create) return nullptr;
    return std::make_unique<PluginSkill>(plugin);
}

bool PluginManager::hasPlugin(const std::string& name) const {
    return findByName(name) != nullptr;
}

std::shared_ptr<LoadedPlugin> PluginManager::findByName(const std::string& name) const {
    for (const auto& p : plugins_) {
        if (p->info && p->info->name == name) return p;
    }
    return nullptr;
}

} // namespace oraculo
