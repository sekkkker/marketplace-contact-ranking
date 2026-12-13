#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int DAY = 86400;
enum Action { VIEW, FAVORITE, MESSAGE };
struct Item {
    int group, id, loc;
};
struct Query {
    int group, row, user, anchor, time;
};
struct RawEvent {
    int user, id, time, group, code;
};
// After indexing, time is in seconds and next is the next view across all categories.
// next must be censored at each historical cutoff before calculating dwell time.
struct Event {
    int user, id, time, code, next;
    int type() const { return code % 4; }
    int loc() const { return code / 4; }
};
static_assert(sizeof(int) == 4 && sizeof(Event) == 20 && sizeof(Query) == 20);

template <typename T> std::vector<T> load(const std::string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open " + path);
    size_t bytes = in.tellg();
    if (bytes % sizeof(T))
        throw std::runtime_error("Truncated " + path);
    std::vector<T> v(bytes / sizeof(T));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(v.data()), bytes))
        throw std::runtime_error("Cannot read " + path);
    return v;
}
template <typename T> void save(const std::string &path, const std::vector<T> &v) {
    std::ofstream out(path, std::ios::binary);
    if (!out.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T)))
        throw std::runtime_error("Cannot write " + path);
}
