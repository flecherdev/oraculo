#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <functional>
#include "core/Types.hpp"

namespace oraculo {

struct MemoryEntry {
    std::string id;
    std::string type;       // "spec", "decision", "pattern", "bugfix", "code", "interaction"
    std::string content;
    std::vector<std::string> tags;
    int64_t created_at{0};  // unix timestamp
    std::vector<float> embedding;
};

class MemoryStore {
public:
    explicit MemoryStore(const std::string& path = "");

    void addEntry(const MemoryEntry& entry);
    bool removeEntry(const std::string& id);
    std::vector<MemoryEntry> search(const std::string& query, int top_k = 5) const;
    std::vector<MemoryEntry> searchByTags(const std::vector<std::string>& tags, int top_k = 20) const;
    std::vector<MemoryEntry> recentEntries(int count = 10) const;
    const MemoryEntry* getEntry(const std::string& id) const;
    size_t size() const { return entries_.size(); }

    void save();
    void load();

    void setEmbedder(std::function<std::vector<float>(const std::string&)> embed_fn) {
        embed_fn_ = std::move(embed_fn);
    }

private:
    std::string path_;
    std::vector<MemoryEntry> entries_;
    std::function<std::vector<float>(const std::string&)> embed_fn_;

    static double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);
    std::vector<float> computeEmbedding(const std::string& text) const;
    double keywordScore(const std::string& text, const std::string& query) const;

    MemoryEntry* findEntry(const std::string& id);
};

} // namespace oraculo
