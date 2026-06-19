#pragma once

#include <string>
#include <vector>
#include <memory>
#include <functional>
#include "PluginAPI.h"
#include "skills/ISkill.hpp"

namespace oraculo {

struct LoadedPlugin {
    std::string path;
    void* handle{nullptr};
    oraculo_plugin_info_t* info{nullptr};

    // Function pointers
    oraculo_skill_impl_t* (*fn_create)(){nullptr};
    void (*fn_destroy)(oraculo_skill_impl_t*){nullptr};
    oraculo_skill_result_t (*fn_execute)(oraculo_skill_impl_t*, const oraculo_resources_t*){nullptr};
    void (*fn_reset)(oraculo_skill_impl_t*){nullptr};

    bool valid() const { return handle != nullptr && info != nullptr; }
    std::string name() const { return info ? info->name : ""; }
};

class PluginSkill : public ISkill {
public:
    PluginSkill(std::shared_ptr<LoadedPlugin> plugin);
    ~PluginSkill() override;

    std::string name() const override;
    SkillResult execute(const SkillContext& ctx) override;
    MemoryBytes estimatedMemoryRequirement() const override;
    bool isCompatibleWith(const ResourceSnapshot& resources) const override;
    OptimizationType optimizationType() const override;

private:
    std::shared_ptr<LoadedPlugin> plugin_;
    oraculo_skill_impl_t* skill_handle_{nullptr};
};

class PluginManager {
public:
    PluginManager();
    ~PluginManager();

    bool loadPlugin(const std::string& path);
    bool unloadPlugin(const std::string& name);
    bool hotReload(const std::string& name);

    std::vector<std::string> listPlugins() const;
    std::vector<std::string> searchPluginDir(const std::string& dir) const;

    std::unique_ptr<ISkill> createSkill(const std::string& name);
    bool hasPlugin(const std::string& name) const;

    std::string defaultPluginDir() const;

private:
    std::vector<std::shared_ptr<LoadedPlugin>> plugins_;

    std::shared_ptr<LoadedPlugin> findByName(const std::string& name) const;
    bool loadFromPath(const std::string& path);
    void unload(std::shared_ptr<LoadedPlugin> plugin);
};

} // namespace oraculo
