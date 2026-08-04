#include <atomic>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

struct Constraint {
    uint32_t empty_count;
    uint32_t spawn_index;
    uint32_t value;
};

static inline uint32_t mulberry_output(uint32_t &state, uint32_t max) {
    uint32_t s = state += 0x6D2B79F5u;
    uint32_t r = (s ^ (s >> 15)) * (s | 1u);
    r ^= r + (r ^ (r >> 7)) * (r | 61u);
    return (r ^ (r >> 14)) % max;
}

int main() {
    std::vector<Constraint> constraints;
    Constraint c{};
    while (std::cin >> c.empty_count >> c.spawn_index >> c.value) {
        constraints.push_back(c);
    }
    if (constraints.empty()) {
        std::cerr << "usage: echo '<empty_count> <spawn_index> <2|4> ...' | crack_rng\n";
        return 2;
    }

    std::atomic<uint64_t> found{std::numeric_limits<uint64_t>::max()};
    std::atomic<uint64_t> match_count{0};
    constexpr uint64_t limit = 1ULL << 32;

#pragma omp parallel for schedule(static)
    for (uint64_t candidate = 0; candidate < limit; ++candidate) {
        uint32_t state = static_cast<uint32_t>(candidate);
        bool matches = true;
        for (const auto &x : constraints) {
            if (mulberry_output(state, x.empty_count) != x.spawn_index) {
                matches = false;
                break;
            }
            const uint32_t value =
                mulberry_output(state, 10000u) < 9000u ? 2u : 4u;
            if (value != x.value) {
                matches = false;
                break;
            }
        }
        if (matches) {
            match_count.fetch_add(1, std::memory_order_relaxed);
            uint64_t expected = std::numeric_limits<uint64_t>::max();
            found.compare_exchange_strong(expected, candidate);
        }
    }

    const uint64_t result = found.load();
    if (result == std::numeric_limits<uint64_t>::max()) {
        std::cout << "no-match\n";
        return 1;
    }
    uint32_t after = static_cast<uint32_t>(result);
    for (const auto &x : constraints) {
        (void)mulberry_output(after, x.empty_count);
        (void)mulberry_output(after, 10000u);
    }
    std::cout << "matches=" << match_count.load()
              << " state_before=" << result << " state_after=" << after << "\n";
    return 0;
}
