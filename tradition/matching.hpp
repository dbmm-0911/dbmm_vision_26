#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

namespace tradition::detail {
struct Edge {
    std::size_t u, v;
    float cost;
};

constexpr std::size_t kExactMatchingVertexLimit = 12;

// Exact matching on small connected components (<= exact_vertex_limit vertices),
// with bounded-time greedy fallback on dense clutter components to protect real-time FPS.
inline std::vector<std::size_t> optimalMatching(
    std::size_t count,
    const std::vector<Edge>& edges,
    std::size_t exact_vertex_limit = kExactMatchingVertexLimit) {
    using Indices = std::vector<std::size_t>;
    std::vector<Indices> incident(count);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        incident[edges[i].u].push_back(i);
        incident[edges[i].v].push_back(i);
    }
    struct Solution {
        double cost = 0;
        Indices chosen;
    };
    Indices result;
    std::vector<bool> seen(count);
    for (std::size_t root = 0; root < count; ++root) {
        if (seen[root] || incident[root].empty()) continue;
        Indices component{root};
        seen[root] = true;
        for (std::size_t i = 0; i < component.size(); ++i) {
            for (auto id : incident[component[i]]) {
                const auto& edge = edges[id];
                auto other = edge.u == component[i] ? edge.v : edge.u;
                if (seen[other]) continue;
                component.push_back(other);
                seen[other] = true;
            }
        }
        std::sort(component.begin(), component.end());

        if (component.size() > exact_vertex_limit) {
            // Bounded O(E log E) fallback for dense noise clusters.
            Indices comp_edges;
            for (auto u : component) {
                for (auto id : incident[u]) {
                    if (edges[id].u == u) comp_edges.push_back(id);
                }
            }
            std::sort(comp_edges.begin(), comp_edges.end(), [&](std::size_t a, std::size_t b) {
                return edges[a].cost < edges[b].cost;
            });
            std::vector<bool> used(count, false);
            for (auto id : comp_edges) {
                const auto& e = edges[id];
                if (!used[e.u] && !used[e.v]) {
                    used[e.u] = used[e.v] = true;
                    result.push_back(id);
                }
            }
            continue;
        }

        std::map<Indices, Solution> memo;
        auto solve = [&](auto& self, const Indices& active) -> Solution {
            if (active.size() < 2) return {};
            auto found = memo.find(active);
            if (found != memo.end()) return found->second;
            auto u = active.front();
            Indices rest(active.begin() + 1, active.end());
            Solution best = self(self, rest);
            for (auto id : incident[u]) {
                const auto& edge = edges[id];
                auto v = edge.u == u ? edge.v : edge.u;
                auto it = std::lower_bound(rest.begin(), rest.end(), v);
                if (it == rest.end() || *it != v) continue;
                Indices remaining = rest;
                remaining.erase(remaining.begin() + (it - rest.begin()));
                auto candidate = self(self, remaining);
                candidate.cost += edge.cost;
                candidate.chosen.push_back(id);
                if (candidate.chosen.size() > best.chosen.size() ||
                    (candidate.chosen.size() == best.chosen.size() && candidate.cost < best.cost))
                    best = std::move(candidate);
            }
            memo.emplace(active, best);
            return best;
        };
        auto best = solve(solve, component);
        result.insert(result.end(), best.chosen.begin(), best.chosen.end());
    }
    return result;
}
} // namespace tradition::detail
