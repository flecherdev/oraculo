#include "orchestrator/WorkflowGraph.hpp"
#include <queue>
#include <algorithm>

namespace oraculo {

WorkflowGraph::WorkflowGraph() {}

void WorkflowGraph::addNode(const WorkflowNode& node) {
    nodes_[node.agent_name] = node;
}

void WorkflowGraph::removeNode(const std::string& agent_name) {
    nodes_.erase(agent_name);
}

void WorkflowGraph::clear() {
    nodes_.clear();
}

std::vector<std::string> WorkflowGraph::resolveExecutionOrder() const {
    if (hasCycle()) return {};

    std::vector<std::string> result;
    std::unordered_set<std::string> visited;

    for (const auto& [name, _] : nodes_) {
        if (visited.find(name) == visited.end()) {
            dfsTopological(name, visited, result);
        }
    }

    return result;
}

void WorkflowGraph::markExecuted(const std::string& agent_name) {
    auto it = nodes_.find(agent_name);
    if (it != nodes_.end()) {
        it->second.executed = true;
    }
}

void WorkflowGraph::resetExecutionState() {
    for (auto& [_, node] : nodes_) {
        node.executed = false;
    }
}

bool WorkflowGraph::hasCycle() const {
    std::unordered_set<std::string> visited;
    std::unordered_set<std::string> in_stack;

    for (const auto& [name, _] : nodes_) {
        if (dfsHasCycle(name, visited, in_stack)) return true;
    }

    return false;
}

bool WorkflowGraph::isExecutable() const {
    return !hasCycle() && !nodes_.empty();
}

bool WorkflowGraph::dfsHasCycle(
    const std::string& node,
    std::unordered_set<std::string>& visited,
    std::unordered_set<std::string>& in_stack) const
{
    if (in_stack.count(node)) return true;
    if (visited.count(node)) return false;

    visited.insert(node);
    in_stack.insert(node);

    auto it = nodes_.find(node);
    if (it != nodes_.end()) {
        for (const auto& dep : it->second.depends_on) {
            if (dfsHasCycle(dep, visited, in_stack)) return true;
        }
    }

    in_stack.erase(node);
    return false;
}

void WorkflowGraph::dfsTopological(
    const std::string& node,
    std::unordered_set<std::string>& visited,
    std::vector<std::string>& result) const
{
    visited.insert(node);

    auto it = nodes_.find(node);
    if (it != nodes_.end()) {
        for (const auto& dep : it->second.depends_on) {
            if (visited.find(dep) == visited.end()) {
                dfsTopological(dep, visited, result);
            }
        }
    }

    result.push_back(node);
}

} // namespace oraculo
