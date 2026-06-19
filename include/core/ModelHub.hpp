#pragma once

#include <string>
#include <vector>
#include "Types.hpp"

namespace oraculo {

struct ModelHubEntry {
    std::string model_id;          // "org/model"
    std::string filename;          // "model.Q4_K_M.gguf"
    std::string source_url;        // full HF URL
    std::string sha256_expected;   // from HF or manifest
    std::string sha256_actual;     // computed locally
    MemoryBytes file_size{0};
    std::string cache_path;
    bool verified{false};
    TimestampSec downloaded_at{0.0};
    bool audit_passed{false};
    std::string audit_notes;
    std::vector<std::string> sibling_files; // extra files downloaded (config, tokenizer, etc.)
};

struct AuditResult {
    bool passed{false};
    bool source_trusted{false};
    bool sha256_matched{false};
    bool gguf_valid{false};
    std::string architecture_name;
    uint64_t parameter_count{0};
    std::vector<std::string> warnings;
    std::string summary;
};

struct RemoteModelInfo {
    std::string model_id;
    int downloads{0};
    int likes{0};
    std::string pipeline_tag;
    std::string description;
    std::vector<std::string> sibling_files;
};

class ModelHub {
public:
    ModelHub();
    explicit ModelHub(const std::string& cache_dir);

    // Search and browse (local cache)
    std::vector<ModelHubEntry> listCached() const;
    std::vector<ModelHubEntry> search(const std::string& query) const;
    ModelHubEntry* find(const std::string& model_id);

    // Search HuggingFace remotely
    std::vector<RemoteModelInfo> searchRemote(const std::string& query);

    // Download from HuggingFace
    bool download(const std::string& model_id, const std::string& filename);
    bool download(const std::string& model_id, const std::string& filename,
                  const std::string& expected_sha256);

    // Download model + associated files (config, tokenizer, etc.)
    bool downloadAll(const std::string& model_id, const std::string& filename);

    // Verification
    bool verify(const std::string& model_id);
    bool verifyAll();

    // Audit — trusted source + GGUF integrity
    AuditResult audit(const std::string& model_id);
    AuditResult auditAll();

    // Access
    std::string getPath(const std::string& model_id) const;
    std::string getPath(const std::string& model_id, const std::string& filename) const;
    std::string cacheDir() const { return cache_dir_; }

    // Index management
    bool reloadIndex();
    size_t cachedCount() const { return index_.size(); }

    // Trusted sources
    static bool isSourceTrusted(const std::string& model_id);
    static std::vector<std::string> trustedSources();

    // SHA256 computation (exposed for testing)
    std::string computeSHA256(const std::string& path);

    // GGUF header validation (exposed for testing)
    bool validateGGUFHeader(const std::string& path, std::string& architecture,
                             uint64_t& params);

    // Testing support — add an entry directly to the in-memory index
    void addEntryForTesting(const ModelHubEntry& entry);

private:
    std::string cache_dir_;
    std::string index_path_;
    std::vector<ModelHubEntry> index_;

    std::string defaultCacheDir() const;
    bool loadIndex();
    bool saveIndex();
    std::string cachePathFor(const std::string& model_id,
                              const std::string& filename) const;
    std::string hfApiUrl(const std::string& model_id) const;
    std::string hfDownloadUrl(const std::string& model_id,
                               const std::string& filename) const;
    bool downloadFile(const std::string& url, const std::string& dest);
    bool isCached(const std::string& model_id, const std::string& filename) const;
    std::string fetchUrl(const std::string& url) const;
};

} // namespace oraculo
