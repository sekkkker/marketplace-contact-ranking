// Retrieval and feature extraction for a single (microcategory, region) at a time.
// The segment is the only unit shared between snapshots. Its events are immutable.
#include "records.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <utility>
using namespace std;

namespace {
constexpr int HOUR = 3600, TOP = 100;
constexpr int NEVER = -40 * DAY;
struct User {
    int begin, end;
};
struct Task {
    int user, row, anchor, time;
    vector<int> relevant;
};

// Aggregate independent visitors separately from repeated clicks.
struct Stats {
    int views = 0, users = 0, fav = 0, msg = 0, v6 = 0, v24 = 0, v72 = 0, f24 = 0, m24 = 0;
    int first = 0, last = NEVER, last_f = NEVER, last_m = NEVER, previous = -1, longs = 0;
    float dwell = 0, pop = 0;
    void add(const Event &e, int u, int cut) {
        int age = cut - e.time;
        first = min(first, e.time);
        last = max(last, e.time);
        if (previous != u) {
            ++users;
            previous = u;
        }
        if (e.type() == VIEW) {
            ++views;
            v6 += age <= 6 * HOUR;
            v24 += age <= DAY;
            v72 += age <= 3 * DAY;
            if (e.next < cut && e.next > e.time) {
                dwell += min(e.next - e.time, 120);
                longs += e.next - e.time >= 30 && e.next - e.time <= 300;
            }
        } else if (e.type() == FAVORITE) {
            ++fav;
            f24 += age <= DAY;
            last_f = max(last_f, e.time);
        } else {
            ++msg;
            m24 += age <= DAY;
            last_m = max(last_m, e.time);
        }
    }
    void finish(int cut) {
        pop = (v6 * 2.f + v24 + v72 * .4f + users * .08f + f24 * 4 + m24 * 14 + fav * .42f +
               msg * 1.6f) /
              powf(1 + (cut - last) / 86400.f, .55f);
    }
};
struct Personal {
    int views = 0, fav = 0, msg = 0, first = 0, last = NEVER, last_f = NEVER;
    int last_dwell = -1, max_dwell = -1, gap = -1, sessions = 0, order = 0, v24 = 0;
    void add(const Event &e, int cut, int pos) {
        if (e.time - last > 1800)
            ++sessions;
        if (last != NEVER)
            gap = e.time - last;
        first = min(first, e.time);
        last = e.time;
        order = pos;
        if (e.type() == VIEW) {
            ++views;
            v24 += cut - e.time <= DAY;
            last_dwell = e.next < cut ? e.next - e.time : -1;
            if (last_dwell >= 0 && last_dwell <= 600)
                max_dwell = max(max_dwell, last_dwell);
        } else if (e.type() == FAVORITE) {
            ++fav;
            last_f = e.time;
        } else
            ++msg;
    }
    float strength(int cut) const {
        return (1 + log1pf(views) + 2.2f * min(1, fav) + 1.4f * min(1, msg) +
                .25f * min(4, sessions)) /
               (1 + (cut - last) / float(2 * DAY));
    }
};
// Accumulated links from a buyer's recent items to one candidate. A person
// contributes at most once to the pair count for each seed.
struct Links {
    int last_seed = -1, last_user = -1, support = 0, anchors = 0, pairs = 0, direct = 0,
        forward = 0;
    int favorites = 0, messages = 0, recent = 0, near = 0, same_msg = 0;
    float weighted = 0, best = 0, from_anchor = 0, from_strong = 0, close = 0, to_msg = 0;
};
struct Candidate {
    int query = -1;
    Personal own;
    Links link;
    float score = 0;
};
struct Location {
    int size = 0, interactions = 0;
    vector<int> popular;
    Personal self;
};

struct Segment {
    int category, group, n, maxloc = 0;
    const Item *items;
    vector<Event> ev;
    vector<User> users;
    unordered_map<int, int> codes;
    vector<int> loc;
    vector<Query> queries;

    Segment(int cat, int g, const Item *a, int count, vector<Event> &&events,
            vector<Query> &&requests)
        : category(cat), group(g), n(count), items(a), ev(std::move(events)),
          queries(std::move(requests)) {
        codes.reserve(n + ev.size() / 5);
        for (int i = 0; i < n; ++i) {
            codes.emplace(a[i].id, i);
            loc.push_back(a[i].loc);
        }
        for (int j = 0; j < int(ev.size()); ++j) {
            auto &e = ev[j];
            if (j == 0 || e.user != ev[j - 1].user)
                users.push_back({j, j});
            users.back().end = j + 1;
            auto [it, inserted] = codes.emplace(e.id, int(loc.size()));
            if (inserted)
                loc.push_back(e.loc());
            e.id = it->second;
        }
        maxloc = *max_element(loc.begin(), loc.end());
    }
    vector<Task> tasks(int day) const {
        vector<Task> result;
        const int cut = -day * DAY;
        size_t k = 0;
        for (int u = 0; u < int(users.size()); ++u) {
            auto [begin, end] = users[u];
            if (day == 0) {
                if (k == queries.size() || queries[k].user != ev[begin].user)
                    continue;
                auto q = queries[k++];
                result.push_back({u, q.row, codes.at(q.anchor), q.time, {}});
                continue;
            }
            if (ev[end - 1].time < cut || ev[begin].time >= cut)
                continue;
            // Last active view in [cut-6h,cut), then unique contacts in [cut,cut+24h).
            int pos = end - 1;
            while (pos >= begin && ev[pos].time >= cut)
                --pos;
            int j = pos;
            while (j >= begin && ev[j].time >= cut - 6 * HOUR &&
                   (ev[j].type() != VIEW || ev[j].id >= n))
                --j;
            if (j < begin || ev[j].time < cut - 6 * HOUR)
                continue;
            Task q{u, ev[begin].user, ev[j].id, ev[j].time, {}};
            for (int t = pos + 1; t < end && ev[t].time < cut + DAY; ++t) {
                const auto &e = ev[t];
                if (e.type() != MESSAGE || e.id >= n || e.id == q.anchor)
                    continue;
                if (find(q.relevant.begin(), q.relevant.end(), e.id) != q.relevant.end())
                    continue;
                bool known = false;
                for (int r = begin; r <= pos; ++r)
                    if (ev[r].id == e.id && ev[r].type() == MESSAGE) {
                        known = true;
                        break;
                    }
                if (!known)
                    q.relevant.push_back(e.id);
            }
            if (!q.relevant.empty())
                result.push_back(std::move(q));
        }
        if (day == 0 && k != queries.size())
            throw runtime_error("Unmatched request");
        return result;
    }
};

// Binary stream record. The feature column names come from the same feature list
// as the compiled expressions, see features.inc and model.py.
struct Row {
    int day, group, query, item, label, relevant, rank;
#define FEATURE(name, expr) float name;
#include "features.inc"
#undef FEATURE
};
mutex output_lock;
void emit(vector<Row> &out) {
    lock_guard<mutex> lock(output_lock);
    cout.write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(Row));
    out.clear();
}

struct Snapshot {
    const Segment &s;
    int day, cut;
    vector<Stats> stat;
    vector<Candidate> pool;
    vector<Location> geo;
    vector<int> offsets, postings, top, touched, seeds, seen_locations;
    vector<Row> buffer;
    int serial = 0;

    Snapshot(const Segment &seg, int d)
        : s(seg), day(d), cut(-d * DAY), stat(s.loc.size()), pool(s.loc.size()), geo(s.maxloc + 1),
          offsets(s.loc.size() + 1) {
        // Count and then fill a compressed inverted index in user/time order.
        for (int u = 0; u < int(s.users.size()); ++u) {
            const auto [b, e] = s.users[u];
            for (int j = b; j < e && s.ev[j].time < cut; ++j) {
                const auto &x = s.ev[j];
                stat[x.id].add(x, u, cut);
                ++offsets[x.id + 1];
            }
        }
        partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        postings.resize(offsets.back());
        for (int j = 0; j < int(s.ev.size()); ++j) {
            const auto &e = s.ev[j];
            if (e.time < cut)
                postings[cursor[e.id]++] = j;
        }
        for (int i = 0; i < s.n; ++i) {
            auto &a = stat[i];
            a.finish(cut);
            auto &l = geo[s.loc[i]];
            ++l.size;
            l.interactions += a.views;
            l.popular.push_back(i);
            top.push_back(i);
        }
        auto by_pop = [&](int a, int b) {
            return stat[a].pop != stat[b].pop ? stat[a].pop > stat[b].pop : a < b;
        };
        auto trim = [&](vector<int> &ids, size_t k) {
            k = min(k, ids.size());
            partial_sort(ids.begin(), ids.begin() + k, ids.end(), by_pop);
            ids.resize(k);
        };
        trim(top, min(s.n, 320));
        for (auto &l : geo)
            trim(l.popular, 90);
        buffer.reserve(8192);
    }
    Candidate &touch(int id) {
        auto &c = pool[id];
        if (c.query != serial) {
            c = Candidate{};
            c.query = serial;
            touched.push_back(id);
        }
        return c;
    }

    void neighbors(int seed, int anchor, int user, float weight) {
        const int lo = offsets[seed], hi = offsets[seed + 1];
        const int limit = seed == anchor ? 1000 : 360;
        const int stride = max(1, (hi - lo + limit - 1) / limit);
        const float norm = weight / sqrtf(5.f + (hi - lo) / float(stride));
        int prev = 0;
        bool started = false;
        for (int p = lo; p < hi; p += stride) {
            const int j = postings[p];
            const Event &pivot = s.ev[j];
            if (pivot.user == user || (started && prev == pivot.user && pivot.type() == VIEW))
                continue;
            prev = pivot.user;
            started = true;
            // Two directions, with a tighter weight for adjacent and recent visits.
            for (int step : {-1, 1}) {
                for (int k = 1; k <= 18; ++k) {
                    const int r = j + step * k;
                    if (r < 0 || r >= int(s.ev.size()))
                        break;
                    const auto &e = s.ev[r];
                    if (e.user != pivot.user || e.time >= cut)
                        break;
                    int dt = abs(e.time - pivot.time);
                    if (dt > 3 * DAY)
                        break;
                    if (e.id >= s.n || e.id == seed || e.id == anchor)
                        continue;
                    auto &x = touch(e.id).link;
                    if (x.last_seed != seed) {
                        ++x.support;
                        x.last_seed = seed;
                        x.last_user = user;
                    }
                    bool fresh = x.last_user != e.user;
                    if (fresh) {
                        ++x.pairs;
                        x.anchors += seed == anchor;
                        x.forward += step == 1;
                        x.last_user = e.user;
                        x.recent += cut - e.time < 2 * DAY;
                    }
                    x.direct += k == 1;
                    x.near += dt <= 120;
                    x.favorites += e.type() == FAVORITE;
                    x.messages += e.type() == MESSAGE;
                    x.same_msg += e.type() == MESSAGE && pivot.type() == MESSAGE;
                    float proximity = 1.f / ((1.f + .17f * k) * (1.f + dt / 5400.f));
                    float w = norm * (.12f + proximity) * (step == 1 ? 1.2f : 1.f) *
                              (1.f + (.5f * (pivot.type() != VIEW))) /
                              (1.f + (cut - e.time) / float(12 * DAY));
                    if (e.type() == MESSAGE)
                        x.to_msg += w;
                    if (e.type() != VIEW)
                        w *= 1.7f;
                    else if (!fresh)
                        w *= .35f;
                    x.weighted += w;
                    x.best = max(w, x.best);
                    if (seed == anchor)
                        x.from_anchor += w;
                    if (pool[seed].own.fav || pool[seed].own.msg)
                        x.from_strong += w;
                    if (dt <= 600)
                        x.close += w;
                }
            }
        }
    }

    void generate(const Task &q);
};

void Snapshot::generate(const Task &q) {
    ++serial;
    touched.clear();
    seeds.clear();
    seen_locations.clear();
    auto [begin, end] = s.users[q.user];
    const int anchor = q.anchor, aloc = s.loc[anchor];
    const auto &a = stat[anchor];
    Personal totals;
    int pos = 0, unique = 0;
    for (int j = begin; j < end && s.ev[j].time < cut; ++j) {
        const auto &e = s.ev[j];
        ++pos;
        auto &self = touch(e.id).own;
        if (self.last == NEVER) {
            seeds.push_back(e.id);
            ++unique;
        }
        self.add(e, cut, pos);
        totals.add(e, cut, pos);
        auto &local = geo[s.loc[e.id]].self;
        if (local.last == NEVER)
            seen_locations.push_back(s.loc[e.id]);
        local.add(e, cut, pos);
    }
    auto &pivot = touch(anchor).own;
    auto strength = [&](int i) { return i == anchor ? 20.f : pool[i].own.strength(cut); };
    const int ns = min(16, int(seeds.size()));
    partial_sort(seeds.begin(), seeds.begin() + ns, seeds.end(), [&](int i, int j) {
        float x = strength(i), y = strength(j);
        return x == y ? i < j : x > y;
    });
    for (int k = 0; k < ns; ++k) {
        int i = seeds[k];
        neighbors(i, anchor, s.ev[begin].user, i == anchor ? 1.65f : .45f * strength(i));
    }

    auto allowed = [&](int i) {
        return i < s.n && i != anchor && (pool[i].query != serial || !pool[i].own.msg);
    };
    vector<int> popular;
    for (int i : top)
        if (allowed(i)) {
            touch(i);
            if (popular.size() < 10)
                popular.push_back(i);
            if (top.size() > 140 && i == top[139] && popular.size() == 10)
                break;
        }
    // Local retrieval is useful even for previously unseen, small towns.
    sort(seen_locations.begin(), seen_locations.end(), [&](int i, int j) {
        if (i == aloc || j == aloc)
            return i == aloc && j != aloc;
        auto x = geo[i].self.strength(cut), y = geo[j].self.strength(cut);
        return x == y ? i < j : x > y;
    });
    for (int j = 0; j < min(4, int(seen_locations.size())); ++j)
        for (int i : geo[seen_locations[j]].popular)
            touch(i);
    auto remove_blocked = [&]() {
        touched.erase(remove_if(touched.begin(), touched.end(), [&](int i) { return !allowed(i); }),
                      touched.end());
    };
    remove_blocked();
    if (touched.size() < TOP && s.n > int(top.size())) {
        for (int i = 0; i < s.n && touched.size() < TOP; ++i)
            if (allowed(i))
                touch(i);
    }
    const float maxpop = popular.empty() ? 0.f : stat[popular[0]].pop;
    for (int i : touched) {
        auto &cand = pool[i];
        const auto &v = stat[i];
        const auto &l = geo[s.loc[i]];
        const auto &p = cand.own;
        float locality = 1.f + 1.6f * (aloc == s.loc[i]) + min(1.6f, .2f * l.self.views);
        float cf = (cand.link.weighted + 1.5f * cand.link.to_msg) / powf(8.f + v.users, .31f);
        float trend = v.pop / (maxpop + 1);
        float quality = (2.f + v.fav + 4.f * v.msg) / (15.f + v.users);
        cand.score = (p.last != NEVER ? 12.f + p.strength(cut) : 0.f) +
                     locality * (cf + .22f * trend) * (.7f + min(1.f, quality));
    }
    auto better = [&](int i, int j) {
        return pool[i].score == pool[j].score ? i < j : pool[i].score > pool[j].score;
    };
    const int size = min(TOP, int(touched.size()));
    partial_sort(touched.begin(), touched.begin() + size, touched.end(), better);
    touched.resize(size);
    // Keep the entire popularity baseline inside the evaluation pool.
    int tail = size;
    for (int i : popular)
        if (find(touched.begin(), touched.end(), i) == touched.end()) {
            do {
                --tail;
            } while (find(popular.begin(), popular.end(), touched[tail]) != popular.end());
            touched[tail] = i;
        }
    sort(touched.begin(), touched.end(), better);
    const float best = size ? pool[touched[0]].score : 0.f;
    for (int rank = 0; rank < size; ++rank) {
        int i = touched[rank];
        const int label = find(q.relevant.begin(), q.relevant.end(), i) != q.relevant.end();
        // Uniform sampling of negatives only on fit days. Never remove a positive
        // or use labels to add missed items to the candidate set.
        if (day >= 2 && !label) {
            uint32_t hash = uint32_t(q.row) * 2654435761u + uint32_t(s.items[i].id) * 2246822519u;
            hash = (hash ^ (hash >> 16)) * 0x7feb352du;
            if ((hash ^ (hash >> 15)) % 5 != 0)
                continue;
        }
        const auto &v = stat[i];
        const auto &c = pool[i];
        const auto &p = c.own;
        const auto &x = c.link;
        const auto &l = geo[s.loc[i]];
        const auto &local = l.self;
        auto it = find(popular.begin(), popular.end(), i);
        const int pop_rank = it == popular.end() ? 11 : int(it - popular.begin()) + 1;
        auto age = [&](int t) { return t == NEVER || t == 0 ? -1 : cut - t; };
        Row row{
            day, s.group, q.row, s.items[i].id, label, int(q.relevant.size()), rank + 1,
#define FEATURE(name, expr) static_cast<float>(expr),
#include "features.inc"
#undef FEATURE
        };
        buffer.push_back(row);
    }
    for (int i : seen_locations)
        geo[i].self = Personal{};
    if (buffer.size() >= 7500)
        emit(buffer);
}

void execute(const string &dir, const vector<int> &days, int threads) {
    const auto categories = load<int>(dir + "categories.bin");
    const auto offsets = load<int>(dir + "offsets.bin");
    const auto items = load<Item>(dir + "items.bin");
    const auto queries = load<Query>(dir + "queries.bin");
    const int groups = categories.size();
    vector<int> order(groups), item_start(groups + 1), query_start(groups + 1);
    for (auto &i : items)
        ++item_start[i.group + 1];
    for (auto &q : queries)
        ++query_start[q.group + 1];
    partial_sum(item_start.begin(), item_start.end(), item_start.begin());
    partial_sum(query_start.begin(), query_start.end(), query_start.begin());
    iota(order.begin(), order.end(), 0);
    auto size = [&](int g) { return offsets[g + 1] - offsets[g]; };
    sort(order.begin(), order.end(),
         [&](int i, int j) { return size(i) == size(j) ? i < j : size(i) > size(j); });
    atomic<int> cursor{0}, finished{0};
    auto worker = [&]() {
        ifstream input(dir + "events.bin", ios::binary);
        int k;
        while ((k = cursor.fetch_add(1)) < groups) {
            const int g = order[k];
            if (days[0] == 0 && query_start[g] == query_start[g + 1])
                continue;
            vector<Event> ev(size(g));
            input.seekg(size_t(offsets[g]) * sizeof(Event));
            if (!input.read(reinterpret_cast<char *>(ev.data()), ev.size() * sizeof(Event)))
                throw runtime_error("Bad events file");
            vector<Query> requests(queries.begin() + query_start[g],
                                   queries.begin() + query_start[g + 1]);
            Segment segment(categories[g], g, items.data() + item_start[g],
                            item_start[g + 1] - item_start[g], std::move(ev), std::move(requests));
            for (int day : days) {
                auto list = segment.tasks(day);
                if (list.empty())
                    continue;
                Snapshot snapshot(segment, day);
                for (const auto &task : list)
                    snapshot.generate(task);
                emit(snapshot.buffer);
            }
            int done = ++finished;
            if (done % 250 == 0 || done == 10 || done == 50)
                cerr << "Processed " << done << " segments\n";
        }
    };
    vector<thread> workers;
    for (int i = 0; i < threads; ++i)
        workers.emplace_back(worker);
    for (auto &t : workers)
        t.join();
}
} // namespace

int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
    if (argc < 4)
        throw runtime_error("Usage: candidates CACHE THREADS DAYS...");
    vector<int> days;
    for (int i = 3; i < argc; ++i)
        days.push_back(stoi(argv[i]));
    execute(string(argv[1]) + "/", days, stoi(argv[2]));
    cout.flush();
    return cout.good() ? 0 : 1;
}
