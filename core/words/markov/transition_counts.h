#pragma once

#include "core/words/data/types.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Words::MarkovDetail {

class TransitionCounter {
public:
    explicit TransitionCounter(std::size_t order);

    void add(std::span<const TWordId> context, TWordId next);

    struct Transitions {
        std::vector<TWordId> contextIds;
        std::vector<std::size_t> rowEnds;
        std::vector<TWordId> nextIds;
        std::vector<std::uint64_t> cumulativeCounts;
    };

    Transitions finish() &&;

private:
    struct Edge {
        std::size_t contextId{0};
        TWordId next{0};
        std::uint64_t count{0};
    };

    std::span<const TWordId> contextAt(std::size_t id) const;
    std::size_t internContext(std::span<const TWordId> context);
    std::size_t& findContextSlot(std::span<std::size_t> slots,
                                 std::span<const TWordId> context, std::uint64_t hash) const;
    static Edge& findEdgeSlot(std::span<Edge> slots, std::size_t contextId, TWordId next);
    void growContextSlots();
    void growEdgeSlots();

    std::size_t order;
    std::vector<TWordId> contexts;
    std::vector<std::size_t> contextSlots; // context ID plus one, zero marks an empty slot
    std::vector<Edge> edgeSlots; // a zero count marks an empty slot
    std::size_t edgeCount{0};
};

}  // namespace Words::MarkovDetail
