#include "core/words/markov/transition_counts.h"

#include "core/words/error.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <numeric>
#include <tuple>

namespace Words::MarkovDetail {

namespace {

std::uint64_t Mix(std::uint64_t value) {
    // SplitMix64 finalizer, so the low bits also work for power-of-two tables.
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

std::uint64_t HashContext(const std::span<const TWordId> context) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto token : context) {
        hash = (hash ^ token) * 1099511628211ULL;
    }
    return Mix(hash);
}

bool AtCapacity(const std::size_t capacity, const std::size_t occupied) {
    return occupied >= capacity - capacity / 4;
}

template<class T>
std::vector<T> MakeLargerTable(const std::vector<T>& table) {
    if (table.size() > table.max_size() / 2) {
        throw Error("Markov counting table is too large");
    }
    return std::vector<T>(table.empty() ? 16 : table.size() * 2);
}

}  // namespace

TransitionCounter::TransitionCounter(const std::size_t order)
    : order(order) {
    if (order == 0) {
        throw ConfigError("Markov order must be positive");
    }
}

std::span<const TWordId> TransitionCounter::contextAt(const std::size_t id) const {
    return std::span(contexts).subspan(id * order, order);
}

std::size_t& TransitionCounter::findContextSlot(
    const std::span<std::size_t> slots, const std::span<const TWordId> context,
    const std::uint64_t hash) const {
    const auto mask = slots.size() - 1;
    auto index = static_cast<std::size_t>(hash) & mask;
    while (slots[index] != 0 && !std::ranges::equal(contextAt(slots[index] - 1), context)) {
        index = (index + 1) & mask;
    }
    return slots[index];
}

TransitionCounter::Edge& TransitionCounter::findEdgeSlot(
    const std::span<Edge> slots, const std::size_t contextId, const TWordId next) {
    const auto hash = Mix(static_cast<std::uint64_t>(contextId) ^
                          (static_cast<std::uint64_t>(next) * 0x9e3779b97f4a7c15ULL));
    const auto mask = slots.size() - 1;
    auto index = static_cast<std::size_t>(hash) & mask;
    while (slots[index].count != 0 &&
           (slots[index].contextId != contextId || slots[index].next != next)) {
        index = (index + 1) & mask;
    }
    return slots[index];
}

void TransitionCounter::growContextSlots() {
    auto larger = MakeLargerTable(contextSlots);
    const auto rows = contexts.size() / order;
    for (std::size_t id = 0; id < rows; ++id) {
        const auto context = contextAt(id);
        findContextSlot(larger, context, HashContext(context)) = id + 1;
    }
    contextSlots.swap(larger);
}

void TransitionCounter::growEdgeSlots() {
    auto larger = MakeLargerTable(edgeSlots);
    for (const auto& edge : edgeSlots) {
        if (edge.count != 0) {
            findEdgeSlot(larger, edge.contextId, edge.next) = edge;
        }
    }
    edgeSlots.swap(larger);
}

std::size_t TransitionCounter::internContext(const std::span<const TWordId> context) {
    if (contextSlots.empty()) {
        growContextSlots();
    }
    const auto hash = HashContext(context);
    auto* entry = &findContextSlot(contextSlots, context, hash);
    if (*entry != 0) {
        return *entry - 1;
    }

    const auto id = contexts.size() / order;
    if (order > contexts.max_size() - contexts.size()) {
        throw Error("too many Markov contexts");
    }
    if (AtCapacity(contextSlots.size(), id)) {
        growContextSlots();
        entry = &findContextSlot(contextSlots, context, hash);
    }
    contexts.insert(contexts.end(), context.begin(), context.end());
    *entry = id + 1;
    return id;
}

void TransitionCounter::add(const std::span<const TWordId> context, const TWordId next) {
    assert(context.size() == order);
    const auto id = internContext(context);
    if (edgeSlots.empty()) {
        growEdgeSlots();
    }
    auto* edge = &findEdgeSlot(edgeSlots, id, next);
    if (edge->count != 0) {
        if (edge->count == std::numeric_limits<std::uint64_t>::max()) {
            throw Error("Markov transition frequency is too large");
        }
        ++edge->count;
        return;
    }
    if (AtCapacity(edgeSlots.size(), edgeCount)) {
        growEdgeSlots();
        edge = &findEdgeSlot(edgeSlots, id, next);
    }
    *edge = {id, next, 1};
    ++edgeCount;
}

TransitionCounter::Transitions TransitionCounter::finish() && {
    if (edgeCount == 0) {
        throw Error("Markov corpus needs more tokens than the order");
    }

    std::vector<std::size_t>().swap(contextSlots);
    Transitions result;
    const auto rowCount = contexts.size() / order;
    if (rowCount > result.rowEnds.max_size()) {
        throw Error("too many Markov contexts");
    }
    // Reuse the row-end array for the permutation into v1 row order.
    result.rowEnds.resize(rowCount);
    std::iota(result.rowEnds.begin(), result.rowEnds.end(), std::size_t{0});
    std::ranges::sort(result.rowEnds, [&](const auto left, const auto right) {
        return std::ranges::lexicographical_compare(contextAt(left), contextAt(right));
    });

    {
        std::vector<std::size_t> rowForContext(rowCount);
        result.contextIds.reserve(contexts.size());
        for (std::size_t row = 0; row < rowCount; ++row) {
            const auto contextId = result.rowEnds[row];
            const auto ids = contextAt(contextId);
            result.contextIds.insert(result.contextIds.end(), ids.begin(), ids.end());
            rowForContext[contextId] = row;
        }
        std::vector<TWordId>().swap(contexts);

        // Compact occupied slots in place and replace discovery IDs with sorted row indices.
        std::size_t write = 0;
        for (auto edge : edgeSlots) {
            if (edge.count != 0) {
                edge.contextId = rowForContext[edge.contextId];
                edgeSlots[write++] = edge;
            }
        }
        edgeSlots.resize(write);
    }
    std::ranges::sort(edgeSlots, [](const auto& left, const auto& right) {
        return std::tie(left.contextId, left.next) < std::tie(right.contextId, right.next);
    });

    result.nextIds.reserve(edgeCount);
    result.cumulativeCounts.reserve(edgeCount);
    auto edge = edgeSlots.begin();
    for (std::size_t row = 0; row < rowCount; ++row) {
        std::uint64_t total = 0;
        for (; edge != edgeSlots.end() && edge->contextId == row; ++edge) {
            if (edge->count > std::numeric_limits<std::uint64_t>::max() - total) {
                throw Error("Markov context frequency is too large");
            }
            total += edge->count;
            result.nextIds.push_back(edge->next);
            result.cumulativeCounts.push_back(total);
        }
        result.rowEnds[row] = result.nextIds.size();
    }
    return result;
}

}  // namespace Words::MarkovDetail
