#include "core/ModelHub.hpp"
#include "core/ModelBackend.hpp"
#include "core/Logger.hpp"
#include "core/Json.hpp"

#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <thread>
#include <chrono>

// SHA256
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#elif defined(__linux__)
#include <openssl/sha.h>
#endif

namespace oraculo {

// ─── Trusted sources ────────────────────────────────────────────────────────

static const char* kTrustedOrgs[] = {
    "meta-llama",
    "mistralai",
    "microsoft",
    "google",
    "deepseek-ai",
    "01-ai",
    "google-deepmind",
    "CohereForAI",
    "upstage",
    "tiiuae",       // Falcon / TII
    "bigscience",   // BLOOM
    "stabilityai",
    "Qwen",
    "THUDM",        // ChatGLM / CodeGeeX
    "TheBloke",     // community quantizations (widely trusted)
    "bartowski",    // community quantizations
    "MaziyarPanahi", // community quantizations
    "hugging-quants", // official HF quantization hub
};

bool ModelHub::isSourceTrusted(const std::string& model_id) {
    // model_id format: "org/model" or "org/model/subfolder"
    auto slash = model_id.find('/');
    if (slash == std::string::npos) return false;
    std::string org = model_id.substr(0, slash);

    for (const char* trusted : kTrustedOrgs) {
        if (org == trusted) return true;
    }
    return false;
}

std::vector<std::string> ModelHub::trustedSources() {
    std::vector<std::string> src;
    for (const char* s : kTrustedOrgs) src.push_back(s);
    return src;
}

// ─── Constructor ────────────────────────────────────────────────────────────

std::string ModelHub::defaultCacheDir() const {
    const char* home = getenv("HOME");
    if (!home) home = getenv("USERPROFILE");
    if (!home) home = "/tmp";
    return std::string(home) + "/.cache/oraculo/models";
}

ModelHub::ModelHub() {
    cache_dir_ = defaultCacheDir();
    index_path_ = cache_dir_ + "/index.json";
    loadIndex();
    LOG_INFO("ModelHub initialized: cache=%s (%zu cached)", cache_dir_.c_str(), index_.size());
}

ModelHub::ModelHub(const std::string& cache_dir) {
    cache_dir_ = cache_dir;
    index_path_ = cache_dir_ + "/index.json";
    loadIndex();
    LOG_INFO("ModelHub initialized: cache=%s (%zu cached)", cache_dir_.c_str(), index_.size());
}

// ─── Cache index with file locking ──────────────────────────────────────────

static bool writeFileWithLock(const std::string& path, const std::string& content) {
    int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) return false;
    ::flock(fd, LOCK_EX);
    const char* data = content.data();
    size_t remaining = content.size();
    while (remaining > 0) {
        ssize_t written = ::write(fd, data, remaining);
        if (written <= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
            return false;
        }
        data += written;
        remaining -= static_cast<size_t>(written);
    }
    ::flock(fd, LOCK_UN);
    ::close(fd);
    return true;
}

static std::string readFileWithLock(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return "";
    ::flock(fd, LOCK_SH);
    std::string content;
    char buf[4096];
    ssize_t n;
    while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
        content.append(buf, static_cast<size_t>(n));
    }
    ::flock(fd, LOCK_UN);
    ::close(fd);
    return content;
}

bool ModelHub::loadIndex() {
    index_.clear();
    std::string content = readFileWithLock(index_path_);
    if (content.empty()) return false;

    auto root = json::parse(content);
    if (root.is_null() || !root.is_object()) return false;

    auto models = root["models"];
    if (!models.is_array()) return false;

    for (size_t i = 0; i < models.size(); ++i) {
        auto m = models[i];
        if (!m.is_object()) continue;
        ModelHubEntry e;
        e.model_id        = m["model_id"].as_string();
        e.filename         = m["filename"].as_string();
        e.source_url       = m["source_url"].as_string();
        e.sha256_expected  = m["sha256_expected"].as_string();
        e.sha256_actual    = m["sha256_actual"].as_string();
        e.file_size        = static_cast<MemoryBytes>(m["file_size"].as_int());
        e.cache_path       = m["cache_path"].as_string();
        e.verified         = m["verified"].as_bool();
        e.downloaded_at    = m["downloaded_at"].as_float();
        e.audit_passed     = m["audit_passed"].as_bool();
        e.audit_notes      = m["audit_notes"].as_string();

        // sibling_files (added in F3.5 — optional for backward compat)
        auto sib = m["sibling_files"];
        if (sib.is_array()) {
            for (size_t j = 0; j < sib.size(); ++j) {
                e.sibling_files.push_back(sib[j].as_string());
            }
        }

        index_.push_back(e);
    }
    return true;
}

bool ModelHub::saveIndex() {
    mkdir(cache_dir_.c_str(), 0755);

    json::Array arr;
    for (const auto& e : index_) {
        json::Object obj;
        obj["model_id"]        = json::Value(e.model_id);
        obj["filename"]         = json::Value(e.filename);
        obj["source_url"]       = json::Value(e.source_url);
        obj["sha256_expected"]  = json::Value(e.sha256_expected);
        obj["sha256_actual"]    = json::Value(e.sha256_actual);
        obj["file_size"]        = json::Value(static_cast<int64_t>(e.file_size));
        obj["cache_path"]       = json::Value(e.cache_path);
        obj["verified"]         = json::Value(e.verified);
        obj["downloaded_at"]    = json::Value(e.downloaded_at);
        obj["audit_passed"]     = json::Value(e.audit_passed);
        obj["audit_notes"]      = json::Value(e.audit_notes);

        // sibling_files
        json::Array sib_arr;
        for (const auto& s : e.sibling_files) {
            sib_arr.push_back(json::Value(s));
        }
        obj["sibling_files"] = json::Value(std::move(sib_arr));

        arr.push_back(json::Value(std::move(obj)));
    }

    json::Object root_obj;
    root_obj["models"] = json::Value(std::move(arr));
    root_obj["updated_at"] = json::Value(std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count());

    json::Value root(std::move(root_obj));
    std::string json_str = root.serialize(4);
    return writeFileWithLock(index_path_, json_str);
}

bool ModelHub::reloadIndex() {
    return loadIndex();
}

// ─── Cache helpers ──────────────────────────────────────────────────────────

std::string ModelHub::cachePathFor(const std::string& model_id,
                                    const std::string& filename) const
{
    // Replace / with _ to create flat cache filenames
    std::string safe = model_id;
    std::replace(safe.begin(), safe.end(), '/', '_');
    return cache_dir_ + "/" + safe + "__" + filename;
}

bool ModelHub::isCached(const std::string& model_id,
                         const std::string& filename) const
{
    for (const auto& e : index_) {
        if (e.model_id == model_id && e.filename == filename) return true;
    }
    return false;
}

// ─── HF URLs ────────────────────────────────────────────────────────────────

std::string ModelHub::hfApiUrl(const std::string& model_id) const {
    return "https://huggingface.co/api/models/" + model_id;
}

std::string ModelHub::hfDownloadUrl(const std::string& model_id,
                                     const std::string& filename) const
{
    return "https://huggingface.co/" + model_id + "/resolve/main/" + filename;
}

// ─── SHA256 ─────────────────────────────────────────────────────────────────

std::string ModelHub::computeSHA256(const std::string& path) {
    unsigned char hash[32] = {};
    bool ok = false;

#if defined(__APPLE__)
    FILE* f = fopen(path.c_str(), "rb");
    if (f) {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        unsigned char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
            CC_SHA256_Update(&ctx, buf, n);
        }
        CC_SHA256_Final(hash, &ctx);
        fclose(f);
        ok = true;
    }
#elif defined(__linux__)
    FILE* f = fopen(path.c_str(), "rb");
    if (f) {
        SHA256_CTX ctx;
        SHA256_Init(&ctx);
        unsigned char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
            SHA256_Update(&ctx, buf, n);
        }
        SHA256_Final(hash, &ctx);
        fclose(f);
        ok = true;
    }
#else
    // Fallback: call shasum via popen
    std::string cmd = "shasum -a 256 \"" + path + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe) {
        char line[128] = {};
        if (fgets(line, sizeof(line), pipe)) {
            std::string s(line);
            auto sp = s.find(' ');
            if (sp != std::string::npos) {
                s = s.substr(0, sp);
            }
            // convert hex string to bytes
            for (int i = 0; i < 32 && i * 2 + 1 < (int)s.size(); i++) {
                unsigned int b;
                sscanf(s.c_str() + i * 2, "%02x", &b);
                hash[i] = (unsigned char)b;
            }
            ok = true;
        }
        pclose(pipe);
    }
#endif

    if (!ok) {
        LOG_ERROR("SHA256 computation failed for %s", path.c_str());
        return "";
    }

    char hex[65] = {};
    for (int i = 0; i < 32; i++) {
        snprintf(hex + i * 2, 3, "%02x", hash[i]);
    }
    return std::string(hex);
}

// ─── HTTP download via curl ─────────────────────────────────────────────────

bool ModelHub::downloadFile(const std::string& url, const std::string& dest) {
    // Ensure directory exists
    size_t slash = dest.rfind('/');
    if (slash != std::string::npos) {
        std::string dir = dest.substr(0, slash);
        mkdir(dir.c_str(), 0755);
    }

    std::string cmd = "curl -sLf --connect-timeout 10 --max-time 1800 \""
                      + url + "\" -o \"" + dest + "\" 2>&1";
    LOG_INFO("Downloading: %s", url.c_str());

    int ret = std::system(cmd.c_str());
    if (ret != 0) {
        LOG_ERROR("Download failed (exit %d): %s", ret, url.c_str());
        unlink(dest.c_str());
        return false;
    }

    // Check file exists and has content
    struct stat st;
    if (stat(dest.c_str(), &st) != 0 || st.st_size == 0) {
        LOG_ERROR("Downloaded file is empty: %s", dest.c_str());
        unlink(dest.c_str());
        return false;
    }

    LOG_INFO("Downloaded: %s (%.1f MB)", dest.c_str(), st.st_size / (1024.0 * 1024.0));
    return true;
}

// ─── Download ───────────────────────────────────────────────────────────────

bool ModelHub::download(const std::string& model_id, const std::string& filename) {
    return download(model_id, filename, "");
}

bool ModelHub::download(const std::string& model_id, const std::string& filename,
                         const std::string& expected_sha256)
{
    // Check if already cached
    if (isCached(model_id, filename)) {
        auto* entry = find(model_id);
        if (entry && entry->verified) {
            LOG_INFO("Already cached and verified: %s/%s", model_id.c_str(), filename.c_str());
            return true;
        }
    }

    std::string url = hfDownloadUrl(model_id, filename);
    std::string dest = cachePathFor(model_id, filename);

    if (!downloadFile(url, dest)) return false;

    // Register in index
    ModelHubEntry entry;
    entry.model_id = model_id;
    entry.filename = filename;
    entry.source_url = url;
    entry.cache_path = dest;
    entry.sha256_expected = expected_sha256;

    struct stat st;
    if (stat(dest.c_str(), &st) == 0) {
        entry.file_size = static_cast<MemoryBytes>(st.st_size);
    }

    entry.sha256_actual = computeSHA256(dest);
    entry.downloaded_at = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    // Verify
    if (!expected_sha256.empty()) {
        entry.verified = (entry.sha256_actual == expected_sha256);
        if (!entry.verified) {
            LOG_WARN("SHA256 mismatch for %s/%s: expected=%s actual=%s",
                     model_id.c_str(), filename.c_str(),
                     expected_sha256.c_str(), entry.sha256_actual.c_str());
        }
    } else {
        entry.verified = true; // no expected hash to compare
    }

    // Remove old entry for same model+file
    index_.erase(std::remove_if(index_.begin(), index_.end(),
        [&](const ModelHubEntry& e) {
            return e.model_id == model_id && e.filename == filename;
        }), index_.end());

    index_.push_back(entry);
    saveIndex();

    LOG_INFO("Cached: %s/%s (%s, %s)",
             model_id.c_str(), filename.c_str(),
             entry.verified ? "verified" : "unverified",
             entry.sha256_actual.substr(0, 16).c_str());
    return true;
}

// ─── Verify ─────────────────────────────────────────────────────────────────

bool ModelHub::verify(const std::string& model_id) {
    auto* entry = find(model_id);
    if (!entry) {
        LOG_WARN("Not found in cache: %s", model_id.c_str());
        return false;
    }

    entry->sha256_actual = computeSHA256(entry->cache_path);
    if (entry->sha256_actual.empty()) {
        entry->verified = false;
        saveIndex();
        return false;
    }

    if (!entry->sha256_expected.empty()) {
        entry->verified = (entry->sha256_actual == entry->sha256_expected);
    } else {
        entry->verified = true;
    }

    saveIndex();
    LOG_INFO("Verify %s/%s: %s", model_id.c_str(), entry->filename.c_str(),
             entry->verified ? "PASSED" : "FAILED");
    return entry->verified;
}

bool ModelHub::verifyAll() {
    bool all_ok = true;
    for (auto& e : index_) {
        if (!verify(e.model_id)) all_ok = false;
    }
    return all_ok;
}

// ─── Audit ──────────────────────────────────────────────────────────────────

AuditResult ModelHub::audit(const std::string& model_id) {
    AuditResult result;
    auto* entry = find(model_id);

    if (!entry) {
        result.summary = "Model not found in cache: " + model_id;
        return result;
    }

    // 1. Check source trustworthiness
    result.source_trusted = isSourceTrusted(model_id);
    if (!result.source_trusted) {
        result.warnings.push_back("Source not in trusted list: " + model_id.substr(0, model_id.find('/')));
    }

    // 2. Verify SHA256
    entry->sha256_actual = computeSHA256(entry->cache_path);
    if (!entry->sha256_expected.empty()) {
        result.sha256_matched = (entry->sha256_actual == entry->sha256_expected);
        if (!result.sha256_matched) {
            result.warnings.push_back("SHA256 mismatch");
        }
    } else {
        result.sha256_matched = true; // no expected hash
        result.warnings.push_back("No expected SHA256 provided — integrity check limited");
    }

    // 3. Validate GGUF header
    result.gguf_valid = validateGGUFHeader(entry->cache_path, result.architecture_name,
                                            result.parameter_count);
    if (!result.gguf_valid) {
        result.warnings.push_back("Invalid or unreadable GGUF header");
    }

    // 4. Overall verdict
    result.passed = result.source_trusted && result.gguf_valid
                    && (entry->sha256_expected.empty() || result.sha256_matched);

    std::string arch_info = result.architecture_name.empty()
        ? "" : result.architecture_name + " " + std::to_string(result.parameter_count / 1000000) + "M";

    result.summary = std::string(result.passed ? "PASS" : "FAIL")
                   + " | src=" + std::string(result.source_trusted ? "trusted" : "untrusted")
                   + " sha256=" + std::string(result.sha256_matched ? "ok" : "mismatch")
                   + " gguf=" + std::string(result.gguf_valid ? "valid" : "invalid")
                   + " " + arch_info;

    // Update entry
    entry->audit_passed = result.passed;
    entry->audit_notes = result.summary;
    saveIndex();

    LOG_INFO("Audit %s/%s: %s", model_id.c_str(), entry->filename.c_str(),
             result.summary.c_str());

    return result;
}

AuditResult ModelHub::auditAll() {
    AuditResult combined;
    combined.passed = true;

    for (auto& e : index_) {
        auto r = audit(e.model_id);
        if (!r.passed) {
            combined.passed = false;
            combined.warnings.push_back(e.model_id + "/" + e.filename + ": " + r.summary);
        }
    }

    combined.summary = combined.passed
        ? "All " + std::to_string(index_.size()) + " models passed audit"
        : std::to_string(combined.warnings.size()) + " models failed audit";
    return combined;
}

// ─── Remote search (HuggingFace API) ────────────────────────────────────────

std::string ModelHub::fetchUrl(const std::string& url) const {
    std::string cmd = "curl -sL --connect-timeout 10 --max-time 30 \""
                      + url + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";

    std::string result;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), pipe)) > 0) {
        result.append(buf, n);
    }
    pclose(pipe);
    return result;
}

std::vector<RemoteModelInfo> ModelHub::searchRemote(const std::string& query) {
    std::vector<RemoteModelInfo> results;

    std::string url = "https://huggingface.co/api/models?search=" + query
                      + "&sort=downloads&direction=-1&limit=20";
    std::string json_str = fetchUrl(url);
    if (json_str.empty()) {
        LOG_ERROR("Remote search failed: no response from HF API");
        return results;
    }

    auto root = json::parse(json_str);
    if (!root.is_array()) {
        LOG_WARN("Remote search: unexpected response format");
        return results;
    }

    for (size_t i = 0; i < root.size(); ++i) {
        auto item = root[i];
        if (!item.is_object()) continue;

        RemoteModelInfo info;

        auto mid = item["modelId"];
        if (!mid.is_string()) {
            mid = item["id"];
        }
        if (!mid.is_string()) continue;
        info.model_id = mid.as_string();
        if (info.model_id.empty()) continue;

        auto d = item["downloads"];
        if (d.is_int()) info.downloads = static_cast<int>(d.as_int());
        auto l = item["likes"];
        if (l.is_int()) info.likes = static_cast<int>(l.as_int());

        auto pt = item["pipeline_tag"];
        if (pt.is_string()) info.pipeline_tag = pt.as_string();
        auto desc = item["description"];
        if (desc.is_string()) info.description = desc.as_string();

        // Extract sibling files
        auto siblings = item["siblings"];
        if (siblings.is_array()) {
            for (size_t j = 0; j < siblings.size(); ++j) {
                auto sib = siblings[j];
                if (sib.is_object()) {
                    auto rf = sib["rfilename"];
                    if (rf.is_string()) {
                        std::string rf_str = rf.as_string();
                        if (!rf_str.empty()) {
                            info.sibling_files.push_back(rf_str);
                        }
                    }
                }
            }
        }

        results.push_back(std::move(info));
    }

    LOG_INFO("Remote search for '%s': %zu results", query.c_str(), results.size());
    return results;
}

// ─── Download all (model + associated files) ───────────────────────────────

static const char* kDefaultSiblings[] = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
};

bool ModelHub::downloadAll(const std::string& model_id, const std::string& filename) {
    // First download the main GGUF file
    if (!download(model_id, filename)) {
        return false;
    }

    // Find the entry we just created
    auto* entry = find(model_id);
    if (!entry) return false;

    // Download standard sibling files
    for (const char* sib : kDefaultSiblings) {
        std::string sib_url = hfDownloadUrl(model_id, sib);
        std::string sib_dest = cachePathFor(model_id, sib);

        // Skip if already exists
        struct stat st;
        if (stat(sib_dest.c_str(), &st) == 0 && st.st_size > 0) {
            entry->sibling_files.push_back(sib_dest);
            continue;
        }

        if (downloadFile(sib_url, sib_dest)) {
            entry->sibling_files.push_back(sib_dest);
            LOG_INFO("Sibling downloaded: %s", sib_dest.c_str());
        } else {
            LOG_WARN("Sibling not available: %s", sib);
        }
    }

    saveIndex();
    LOG_INFO("DownloadAll for %s/%s: %zu siblings",
             model_id.c_str(), filename.c_str(), entry->sibling_files.size());
    return true;
}

// ─── GGUF validation ────────────────────────────────────────────────────────

bool ModelHub::validateGGUFHeader(const std::string& path, std::string& architecture,
                                   uint64_t& params)
{
    // Reuse existing GGUF header reader from ModelBackend
    auto gguf = read_gguf_header(path);
    if (!gguf.valid) return false;

    architecture = gguf.architecture_name;
    params = gguf.parameter_count;
    return true;
}

// ─── List / Find / Search / GetPath ─────────────────────────────────────────

std::vector<ModelHubEntry> ModelHub::listCached() const {
    return index_;
}

ModelHubEntry* ModelHub::find(const std::string& model_id) {
    for (auto& e : index_) {
        if (e.model_id == model_id) return &e;
    }
    return nullptr;
}

std::vector<ModelHubEntry> ModelHub::search(const std::string& query) const {
    std::vector<ModelHubEntry> results;
    std::string q = query;
    std::transform(q.begin(), q.end(), q.begin(), ::tolower);

    for (const auto& e : index_) {
        std::string id = e.model_id;
        std::transform(id.begin(), id.end(), id.begin(), ::tolower);
        if (id.find(q) != std::string::npos) {
            results.push_back(e);
        }
    }
    return results;
}

std::string ModelHub::getPath(const std::string& model_id) const {
    // Return path for the first match by model_id (any filename)
    for (const auto& e : index_) {
        if (e.model_id == model_id) return e.cache_path;
    }
    return "";
}

std::string ModelHub::getPath(const std::string& model_id,
                               const std::string& filename) const
{
    for (const auto& e : index_) {
        if (e.model_id == model_id && e.filename == filename) return e.cache_path;
    }
    return "";
}

// ─── Testing support ─────────────────────────────────────────────────────────

void ModelHub::addEntryForTesting(const ModelHubEntry& entry) {
    index_.push_back(entry);
    saveIndex();
}

} // namespace oraculo
