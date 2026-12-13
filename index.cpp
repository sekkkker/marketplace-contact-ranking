// Build a contiguous time-ordered user history for each category and region.
#include "records.hpp"
#include <iostream>
#include <numeric>
#include <tuple>

int main(int argc, char **argv) {
    if (argc != 2)
        throw std::runtime_error("Expected cache directory");
    const std::string dir = std::string(argv[1]) + "/";
    auto history = load<RawEvent>(dir + "history.bin");
    // Catalog attributes decide eligibility, even if an old event reports a
    // different region. This also keeps message exclusions global per user/item.
    {
        const auto items = load<Item>(dir + "items.bin");
        size_t size = 1;
        while (size < items.size() * 1.65)
            size *= 2;
        std::vector<int> slots(size, -1);
        auto lookup = [&](int id) -> int & {
            size_t k = (uint32_t(id) * 2654435761u) & (size - 1);
            while (slots[k] >= 0 && items[slots[k]].id != id)
                k = (k + 1) & (size - 1);
            return slots[k];
        };
        for (size_t j = 0; j < items.size(); ++j)
            lookup(items[j].id) = j;
        for (auto &e : history) {
            int k = lookup(e.id);
            if (k >= 0) {
                e.group = items[k].group;
                e.code = items[k].loc * 4 + e.code % 4;
            }
        }
    }
    const int groups = load<int>(dir + "categories.bin").size();
    std::vector<int> offsets(groups + 1);
    for (const auto &e : history)
        if (e.group >= 0)
            ++offsets[e.group + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    save(dir + "offsets.bin", offsets);
    std::sort(history.begin(), history.end(), [](const RawEvent &a, const RawEvent &b) {
        return std::tie(a.user, a.time, a.code, a.id) < std::tie(b.user, b.time, b.code, b.id);
    });
    std::vector<Event> events(offsets.back());
    int next = 0;
    for (size_t j = history.size(); j-- > 0;) {
        const auto &e = history[j];
        if (j + 1 == history.size() || e.user != history[j + 1].user)
            next = 0;
        if (e.group >= 0)
            events[--offsets[e.group + 1]] = {e.user, e.id, e.time, e.code, next};
        if (e.code % 4 == VIEW)
            next = e.time;
    }
    history.clear();
    history.shrink_to_fit();
    save(dir + "events.bin", events);
    std::cout << "Indexed " << events.size() << " events" << std::endl;
}
