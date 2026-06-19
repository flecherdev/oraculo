#include "core/MemoryStore.hpp"
#include "core/Json.hpp"
#include "core/Logger.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <cctype>
#include <ctime>
#include <filesystem>
namespace fs = std::filesystem;

namespace oraculo {

MemoryStore::MemoryStore(const std::string& path) {
    if (path.empty()) {
        const char* home = std::getenv("HOME");
        path_ = std::string(home ? home : ".") + "/.cache/oraculo/memory.json";
    } else {
        path_ = path;
    }
    load();
}

void MemoryStore::addEntry(const MemoryEntry& entry) {
    MemoryEntry e = entry;
    if (e.id.empty()) {
        e.id = "mem_" + std::to_string(std::time(nullptr)) + "_" + std::to_string(entries_.size());
    }
    if (e.created_at == 0) {
        e.created_at = static_cast<int64_t>(std::time(nullptr));
    }
    if (e.embedding.empty() && embed_fn_) {
        e.embedding = embed_fn_(e.content);
    }
    entries_.push_back(std::move(e));
}

bool MemoryStore::removeEntry(const std::string& id) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->id == id) {
            entries_.erase(it);
            return true;
        }
    }
    return false;
}

MemoryEntry* MemoryStore::findEntry(const std::string& id) {
    for (auto& e : entries_) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

const MemoryEntry* MemoryStore::getEntry(const std::string& id) const {
    for (const auto& e : entries_) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

std::vector<MemoryEntry> MemoryStore::search(const std::string& query, int top_k) const {
    struct Scored {
        const MemoryEntry* entry;
        double score;
    };
    std::vector<Scored> scored;

    std::vector<float> query_embedding;
    if (embed_fn_) {
        query_embedding = embed_fn_(query);
    }

    for (const auto& e : entries_) {
        double score = 0.0;
        if (!query_embedding.empty() && !e.embedding.empty()) {
            // Vector similarity (weighted 70%)
            score += cosineSimilarity(query_embedding, e.embedding) * 0.7;
            // Keyword match boost (weighted 30%)
            score += keywordScore(e.content, query) * 0.3;
        } else {
            // Fallback: keyword-only search
            score = keywordScore(e.content, query);
        }
        // Boost entries with matching tags
        double tag_boost = 0.0;
        std::string qlower = query;
        for (auto& c : qlower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const auto& tag : e.tags) {
            std::string tlower = tag;
            for (auto& c : tlower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (qlower.find(tlower) != std::string::npos) {
                tag_boost += 0.3;
            }
        }
        score += tag_boost;

        if (score > 0.01) {
            scored.push_back({&e, score});
        }
    }

    std::sort(scored.begin(), scored.end(),
              [](const Scored& a, const Scored& b) { return a.score > b.score; });

    std::vector<MemoryEntry> results;
    int count = 0;
    for (const auto& s : scored) {
        if (count >= top_k) break;
        results.push_back(*s.entry);
        ++count;
    }
    return results;
}

std::vector<MemoryEntry> MemoryStore::searchByTags(const std::vector<std::string>& tags, int top_k) const {
    std::unordered_set<std::string> tag_set(tags.begin(), tags.end());
    std::vector<MemoryEntry> results;
    for (const auto& e : entries_) {
        for (const auto& t : e.tags) {
            if (tag_set.count(t) > 0) {
                results.push_back(e);
                break;
            }
        }
        if (static_cast<int>(results.size()) >= top_k) break;
    }
    return results;
}

std::vector<MemoryEntry> MemoryStore::recentEntries(int count) const {
    std::vector<MemoryEntry> results;
    int start = std::max(0, static_cast<int>(entries_.size()) - count);
    for (int i = start; i < static_cast<int>(entries_.size()); ++i) {
        results.push_back(entries_[i]);
    }
    return results;
}

void MemoryStore::save() {
    fs::path p(path_);
    fs::create_directories(p.parent_path());

    json::Array arr;
    for (const auto& e : entries_) {
        json::Object obj;
        obj["id"] = json::Value(e.id);
        obj["type"] = json::Value(e.type);
        obj["content"] = json::Value(e.content);
        obj["created_at"] = json::Value(e.created_at);

        json::Array tags;
        for (const auto& t : e.tags) {
            tags.push_back(json::Value(t));
        }
        obj["tags"] = json::Value(std::move(tags));

        if (!e.embedding.empty()) {
            json::Array emb;
            for (float f : e.embedding) {
                emb.push_back(json::Value(static_cast<double>(f)));
            }
            obj["embedding"] = json::Value(std::move(emb));
        }
        arr.push_back(json::Value(std::move(obj)));
    }

    json::Value root(std::move(arr));
    std::string json_str = root.serialize(2);

    std::ofstream out(path_);
    if (out.is_open()) {
        out << json_str;
        out.close();
    } else {
        LOG_WARN("MemoryStore: cannot write %s", path_.c_str());
    }
}

void MemoryStore::load() {
    std::ifstream in(path_);
    if (!in.is_open()) return;

    std::stringstream ss;
    ss << in.rdbuf();
    in.close();

    try {
        json::Value root = json::parse(ss.str());
        if (!root.is_array()) return;

        entries_.clear();
        for (size_t i = 0; i < root.size(); ++i) {
            const auto& item = root[i];
            MemoryEntry e;
            if (item["id"].is_string()) e.id = item["id"].as_string();
            if (item["type"].is_string()) e.type = item["type"].as_string();
            if (item["content"].is_string()) e.content = item["content"].as_string();
            if (item["created_at"].is_int()) e.created_at = item["created_at"].as_int();

            if (item["tags"].is_array()) {
                for (size_t j = 0; j < item["tags"].size(); ++j) {
                    if (item["tags"][j].is_string()) {
                        e.tags.push_back(item["tags"][j].as_string());
                    }
                }
            }

            if (item["embedding"].is_array()) {
                for (size_t j = 0; j < item["embedding"].size(); ++j) {
                    if (item["embedding"][j].is_float()) {
                        e.embedding.push_back(static_cast<float>(item["embedding"][j].as_float()));
                    }
                }
            }
            entries_.push_back(std::move(e));
        }
        LOG_INFO("MemoryStore: loaded %zu entries from %s", entries_.size(), path_.c_str());
    } catch (const std::exception& ex) {
        LOG_WARN("MemoryStore: failed to parse %s: %s", path_.c_str(), ex.what());
    }
}

std::vector<float> MemoryStore::computeEmbedding(const std::string& text) const {
    if (embed_fn_) return embed_fn_(text);
    return {};
}

double MemoryStore::cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? dot / denom : 0.0;
}

double MemoryStore::keywordScore(const std::string& text, const std::string& query) const {
    std::string tlower = text;
    for (auto& c : tlower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::string qlower = query;
    for (auto& c : qlower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    // Tokenize query into words
    std::istringstream qstream(qlower);
    std::string word;
    double score = 0.0;
    int matches = 0;
    int total = 0;
    while (qstream >> word) {
        ++total;
        // Remove punctuation
        word.erase(std::remove_if(word.begin(), word.end(), ::ispunct), word.end());
        if (word.empty()) continue;
        if (tlower.find(word) != std::string::npos) {
            ++matches;
            // Bonus for positional proximity (at start of content)
            if (tlower.find(word) < 100) score += 0.1;
        }
    }
    if (total > 0) {
        score += static_cast<double>(matches) / total;
    }
    return score;
}

} // namespace oraculo
