#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include "core/Types.hpp"

namespace oraculo {

struct WorkflowNode {
    std::string agent_name;
    std::vector<std::string> depends_on;
    bool optional{false};
    bool executed{false};
};

class WorkflowGraph {
public:
    WorkflowGraph();

    void addNode(const WorkflowNode& node);
    void removeNode(const std::string& agent_name);
    void clear();

    std::vector<std::string> resolveExecutionOrder() const;
    bool hasCycle() const;
    bool isExecutable() const;

    void markExecuted(const std::string& agent_name);
    void resetExecutionState();

    const std::unordered_map<std::string, WorkflowNode>& nodes() const { return nodes_; }

private:
    std::unordered_map<std::string, WorkflowNode> nodes_;

    bool dfsHasCycle(const std::string& node,
                     std::unordered_set<std::string>& visited,
                     std::unordered_set<std::string>& in_stack) const;

    void dfsTopological(const std::string& node,
                        std::unordered_set<std::string>& visited,
                        std::vector<std::string>& result) const;
};

} // namespace oraculo
