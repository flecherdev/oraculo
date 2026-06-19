#pragma once

#include "Agent.hpp"

namespace oraculo {

class InferenceAgent : public Agent {
public:
    InferenceAgent();

    void execute(OrchestrationContext& ctx) override;
    ResourceScore evaluateResourceFit(const ResourceSnapshot& resources) const override;

    void setBatchSize(size_t batch_size);
    size_t batchSize() const { return batch_size_; }

private:
    size_t batch_size_{1};

    SkillResult runInferencePass(const OrchestrationContext& ctx);
};

} // namespace oraculo
