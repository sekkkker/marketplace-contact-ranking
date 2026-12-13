// Retrieval and feature extraction for a single (microcategory, region) at a time.
// The segment is the only unit shared between snapshots. Its events are immutable.
#include "records.hpp"
#include <atomic>
#include <cmath>

#include <iostream>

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
    float short_users = 0, rare_messages = 0, rare_favorites = 0, interest = 0;
    int unique24 = 0, prev24 = -1, v1 = 0, m72 = 0, f72 = 0, m6 = 0, f6 = 0;
    int dwell_n = 0, skipped = 0, returning = 0, last_visit = NEVER;
    float inv_sqrt = 0;
    void add(const Event &e, int u, int cut) {
        int age = cut - e.time;
        first = min(first, e.time);
        last = max(last, e.time);
        if (age <= DAY && prev24 != u) {
            ++unique24;
            prev24 = u;
        }
        v1 += age <= HOUR && e.type() == VIEW;
        m72 += age <= 3 * DAY && e.type() == MESSAGE;
        f72 += age <= 3 * DAY && e.type() == FAVORITE;
        m6 += age <= 6 * HOUR && e.type() == MESSAGE;
        f6 += age <= 6 * HOUR && e.type() == FAVORITE;
        if (previous == u && e.time - last_visit > 1800)
            ++returning;
        last_visit = e.time;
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
                ++dwell_n;
                skipped += e.next - e.time <= 6;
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
    int last_view = NEVER, first_f = NEVER, last_contact = NEVER, after_f = 0;
    int v6 = 0, recent_sessions = 0, early = 0, days = 0, positive_dwell = 0;
    int dwell_sum = 0, dwell_n = 0, prior_msg = 0, prior_fav = 0, fav_pos = 0;
    int last_dwell = -1, max_dwell = -1, gap = -1, sessions = 0, order = 0, v24 = 0;
    void add(const Event &e, int cut, int pos) {
        if (last == NEVER || (cut - e.time) / DAY != (cut - last) / DAY)
            ++days;
        if (cut - e.time <= DAY && e.time - last > 1800)
            ++recent_sessions;
        if (e.time - last > 1800)
            ++sessions;
        if (last != NEVER)
            gap = e.time - last;
        first = min(first, e.time);
        last = e.time;
        order = pos;
        if (e.type() == VIEW) {
            ++views;
            v6 += cut - e.time <= 6 * HOUR;
            last_view = e.time;
            after_f += fav > 0;
            v24 += cut - e.time <= DAY;
            last_dwell = e.next < cut ? e.next - e.time : -1;
            if (last_dwell >= 0 && last_dwell <= 600) {
                dwell_sum += min(120, last_dwell);
                ++dwell_n;
                early += last_dwell <= 5;
                positive_dwell += last_dwell >= 25;
            }
            if (last_dwell >= 0 && last_dwell <= 600)
                max_dwell = max(max_dwell, last_dwell);
        } else if (e.type() == FAVORITE) {
            if (!fav)
                first_f = e.time;
            ++fav;
            fav_pos = pos;
            last_f = e.time;
        } else {
            ++msg;
            last_contact = e.time;
        }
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
    int coviewers = 0, directions = 0, quick = 0, quick_forward = 0, strong = 0, contacted = 0;
    float cur_sum = 0, cur_load = 0, best_pair = 0, best_lift = 0, affinity = 0, with_contact = 0;
    float with_saved = 0, with_recent = 0, with_last = 0, forward_sum = 0, fresh_sum = 0,
          important = 0;
    float weighted = 0, best = 0, from_anchor = 0, from_strong = 0, close = 0, to_msg = 0;
};
// Shared interests accumulate over distinct seed listings, not repeated clicks.
struct Peer {
    int query = -1, last_seed = -1, matches = 0, position = 0, anchor_pos = -1;
    float overlap = 0, affinity = 0, best = 0;
};
struct Vote {
    int last_peer = -1, count = 0, multi = 0, shared = 0, contacts = 0, saves = 0, recent = 0;
    float mass = 0, highest = 0, weighted = 0, msg = 0, saved = 0, near = 0, fresh = 0, quality = 0;
};
struct Candidate {
    int query = -1;
    Personal own;
    Links link;
    Vote votes;
    float score = 0, collaborative = 0, personal = 0;
    int msg_before = 0, saved_before = 0, close_after = 0, transition = 0;
    int first_position = 0, gap_before = -1, prev_time = NEVER;
    int rank_cf = 0, rank_self = 0, rank_last = 0, rank_fav = 0, rank_quality = 0;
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
    vector<int> owner, ends, peers;
    vector<Peer> peer;
    vector<float> user_norm;
    int serial = 0;

    Snapshot(const Segment &seg, int d)
        : s(seg), day(d), cut(-d * DAY), stat(s.loc.size()), pool(s.loc.size()), geo(s.maxloc + 1),
          offsets(s.loc.size() + 1) {
        owner.resize(s.ev.size());
        ends.resize(s.users.size());
        peer.resize(s.users.size());
        user_norm.resize(s.users.size());
        // Count and then fill a compressed inverted index in user/time order.
        for (int u = 0; u < int(s.users.size()); ++u) {
            const auto [b, e] = s.users[u];
            int stop = b, nm = 0, nf = 0;
            for (; stop < e && s.ev[stop].time < cut; ++stop) {
                const auto &x = s.ev[stop];
                nm += x.type() == MESSAGE;
                nf += x.type() == FAVORITE;
            }
            ends[u] = stop;
            const float norm = 1.f / sqrtf(12.f + stop - b);
            user_norm[u] = norm;
            const float msg = 1.f / sqrtf(.7f + nm), fav = 1.f / sqrtf(.7f + nf);
            for (int j = b; j < stop; ++j) {
                const auto &x = s.ev[j];
                auto &v = stat[x.id];
                if (v.previous != u)
                    v.short_users += norm;
                if (x.type() == MESSAGE)
                    v.rare_messages += msg;
                if (x.type() == FAVORITE)
                    v.rare_favorites += fav;
                v.add(x, u, cut);
                ++offsets[x.id + 1];
                owner[j] = u;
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
        for (auto &v : stat) {
            v.inv_sqrt = 1.f / sqrtf(8.f + v.users);
            v.interest =
                (.9f + v.rare_messages * 6.f + v.rare_favorites * 1.6f + v.returning * .12f) /
                (10 + v.users);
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
                        x.coviewers = 0;
                        x.cur_sum = 0;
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
                    if (fresh) {
                        ++x.coviewers;
                        auto &sp = pool[seed].own;
                        const float focus = user_norm[owner[j]];
                        float link =
                            focus * (dt < 300 ? 1.f : (dt < 7200 ? .55f : .2f)) / (1.f + .07f * k);
                        x.cur_sum += link;
                        x.best_pair = max(x.best_pair, x.cur_sum * stat[seed].inv_sqrt);
                        x.best_lift = max(x.best_lift, x.coviewers / (3.f + stat[seed].users));
                        x.strong += sp.fav > 0 || sp.msg > 0;
                        x.contacted += sp.msg > 0;
                        x.quick += dt <= 90;
                        x.quick_forward += dt <= 300 && step > 0;
                        x.directions += dt <= 1800 && step > 0;
                        x.affinity += link * stat[seed].inv_sqrt;
                        x.cur_load += focus;
                        x.with_contact += link * (sp.msg > 0);
                        x.with_saved += link * (sp.fav > 0);
                        x.with_recent += link * (cut - sp.last < 6 * HOUR);
                        x.with_last += link * (seed == anchor);
                        x.forward_sum += link * (step > 0);
                        x.fresh_sum += link / (1.f + (cut - e.time) / float(2 * DAY));
                        x.important += link * (pivot.type() != VIEW);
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

    // A second retrieval channel. Buyers with several rare items in common
    // can bridge long sessions and suggest new listings outside the direct window.
    void similar_buyers(const Task &q, int count) {
        peers.clear();
        for (int t = 0; t < count; ++t) {
            const int id = seeds[t];
            auto &p = pool[id].own;
            const float preference = (id == q.anchor ? 2.2f : 1.f) + 1.2f * (p.fav > 0) +
                                     1.4f * (p.msg > 0) + .3f * min(3, p.sessions) +
                                     .2f * min(4, p.views);
            const float w =
                preference * stat[id].inv_sqrt / (1.f + (cut - p.last) / float(5 * DAY));
            int lo = offsets[id], hi = offsets[id + 1];
            int limit = t < 5 ? 1500 : (t < 20 ? 450 : 160);
            int stride = max(1, (hi - lo + limit - 1) / limit);
            for (int k = lo; k < hi; k += stride) {
                int j = postings[k], u = owner[j];
                if (u == q.user)
                    continue;
                auto &b = peer[u];
                if (b.query != serial) {
                    b = Peer{};
                    b.query = serial;
                    peers.push_back(u);
                }
                const auto &ev = s.ev[j];
                float z = w *
                          (ev.type() == MESSAGE ? 1.65f : (ev.type() == FAVORITE ? 1.35f : 1.f)) /
                          (1.f + (cut - ev.time) / float(18 * DAY));
                if (b.last_seed != id) {
                    b.last_seed = id;
                    ++b.matches;
                    b.overlap += z;
                }
                if (id == q.anchor)
                    b.anchor_pos = j;
                if (z > b.best) {
                    b.best = z;
                    b.position = j;
                }
            }
        }
        for (int u : peers) {
            auto &b = peer[u];
            b.affinity = b.overlap * user_norm[u] * (1.f + .18f * min(b.matches, 6));
        }
        int keep = min(260, int(peers.size()));
        partial_sort(peers.begin(), peers.begin() + keep, peers.end(), [&](int i, int j) {
            return peer[i].affinity != peer[j].affinity ? peer[i].affinity > peer[j].affinity
                                                        : i < j;
        });
        for (int t = 0; t < keep; ++t) {
            const int u = peers[t];
            const auto &b = peer[u];
            int radius = t < 50 ? 85 : 30;
            const int lo = max(s.users[u].begin, b.position - radius);
            const int hi = min(ends[u], b.position + radius + 1);
            // Quadratic weighting emphasizes a few informative neighbors.
            float sim = b.affinity * (.035f + b.affinity);
            for (int j = lo; j < hi; ++j) {
                const auto &e = s.ev[j];
                if (e.id >= s.n || e.id == q.anchor)
                    continue;
                auto &v = touch(e.id).votes;
                float d = abs(e.time - s.ev[b.position].time);
                if (b.anchor_pos >= 0)
                    d = min(d, float(abs(e.time - s.ev[b.anchor_pos].time)));
                float closeness = 1.f / (1.f + d / 7200.f);
                float fresh = 1.f / (1.f + (cut - e.time) / float(3 * DAY));
                if (v.last_peer != u) {
                    ++v.count;
                    v.multi += b.matches >= 2;
                    v.recent += cut - e.time <= 2 * DAY;
                    v.shared = max(v.shared, b.matches);
                    v.mass += sim;
                    v.highest = max(v.highest, sim);
                    v.fresh += sim * fresh;
                    v.near += sim * closeness;
                    v.quality += user_norm[u];
                    v.last_peer = u;
                }
                float val = sim * (.25f + closeness) * (.35f + fresh);
                if (e.type() == MESSAGE) {
                    v.msg += val;
                    ++v.contacts;
                }
                if (e.type() == FAVORITE) {
                    v.saved += val;
                    ++v.saves;
                }
                v.weighted += val;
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
    int contact_after_save = 0, contact_revisit = 0, contact_later = 0, contact_quick = 0;
    int n_related = 0, recent_contact = 0;
    float user_avg_interest = 0, user_like_interest = 0, user_messaged_interest = 0;
    float user_avg_pop = 0, user_like_pop = 0, user_messaged_pop = 0;
    for (int j = begin; j < end && s.ev[j].time < cut; ++j) {
        const auto &e = s.ev[j];
        ++pos;
        auto &self = touch(e.id).own;
        if (self.last == NEVER) {
            seeds.push_back(e.id);
            ++unique;
        }
        auto &c = pool[e.id];
        const float audience = log1pf(stat[e.id].users);
        if (!c.first_position) {
            c.first_position = pos;
            user_avg_interest += stat[e.id].interest;
            user_avg_pop += audience;
        }
        if (e.type() == MESSAGE) {
            contact_after_save += self.fav > 0;
            contact_revisit += self.views >= 2;
            contact_later += self.first && e.time - self.first > 3600;
            contact_quick += self.first && e.time - self.first < 120;
            recent_contact += cut - e.time <= DAY;
            user_messaged_interest += stat[e.id].interest;
            user_messaged_pop += audience;
        }
        if (e.type() == FAVORITE) {
            user_like_interest += stat[e.id].interest;
            user_like_pop += audience;
        }
        if (e.type() == VIEW) {
            c.prev_time = self.last_view;
            c.gap_before = totals.last_view == NEVER ? -1 : e.time - totals.last_view;
            c.msg_before = totals.msg;
            c.saved_before = totals.fav;
            c.transition = totals.last_contact != NEVER && e.time - totals.last_contact < 180;
        }
        if (e.type() != VIEW && pos >= 2) {
            int from = max(begin, j - 6);
            for (int h = j - 1; h >= from && e.time - s.ev[h].time <= 900; --h) {
                if (s.ev[h].id != e.id)
                    ++pool[s.ev[h].id].close_after;
            }
        }
        self.prior_msg = totals.msg;
        self.prior_fav = totals.fav;
        self.add(e, cut, pos);
        totals.add(e, cut, pos);
        auto &local = geo[s.loc[e.id]].self;
        if (local.last == NEVER)
            seen_locations.push_back(s.loc[e.id]);
        local.add(e, cut, pos);
    }
    for (int id : seeds)
        n_related += pool[id].own.fav > 0 || pool[id].own.msg > 0;
    auto &pivot = touch(anchor).own;
    auto strength = [&](int i) { return i == anchor ? 20.f : pool[i].own.strength(cut); };
    const int ns = min(20, int(seeds.size()));
    const int n_peers = min(64, int(seeds.size()));
    partial_sort(seeds.begin(), seeds.begin() + n_peers, seeds.end(), [&](int i, int j) {
        float x = strength(i), y = strength(j);
        return x == y ? i < j : x > y;
    });
    for (int k = 0; k < ns; ++k) {
        int i = seeds[k];
        neighbors(i, anchor, s.ev[begin].user, i == anchor ? 1.65f : .45f * strength(i));
    }

    similar_buyers(q, n_peers);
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
        const auto &votes = cand.votes;
        float knn = (votes.weighted + votes.msg * 2.f + votes.saved * .6f) * v.inv_sqrt;
        float coverage = (votes.count + .8f * votes.multi) / (8.f + v.users);
        float recency = 1.f / (1.f + (cut - v.last) / float(6 * DAY));
        float novelty = (1.f + v.v24) / (4.f + v.v72);
        cand.collaborative = locality *
                             (.28f * cf + 1.6f * sqrtf(knn) + .65f * coverage + .085f * trend) *
                             (.45f + min(.9f, v.interest) + min(.6f, quality) * .5f) *
                             (.55f + recency) * (.55f + novelty);
        if (p.last != NEVER) {
            cand.personal =
                (1.f + min(p.views, 6) * .18f + min(4, p.sessions) * .5f + 3.f * (p.fav > 0) +
                 .6f * (p.max_dwell >= 18) + .3f * (p.after_f > 0)) /
                (1.f + (cut - p.last) / float(2 * DAY));
        }
        cand.score = cand.collaborative;
    }
    // Reserve room for discovery even when the buyer has viewed hundreds of items.
    vector<int> history;
    for (int id : touched)
        if (pool[id].personal > 0)
            history.push_back(id);
    auto rank_by = [&](auto &ids, auto score, auto field, int limit) {
        auto compare = [&](int i, int j) {
            auto x = score(i), y = score(j);
            return x == y ? i < j : x > y;
        };
        limit = min(limit, int(ids.size()));
        partial_sort(ids.begin(), ids.begin() + limit, ids.end(), compare);
        for (int k = 0; k < limit; ++k)
            pool[ids[k]].*field = k + 1;
    };
    rank_by(history, [&](int i) { return pool[i].own.last; }, &Candidate::rank_last, 100);
    rank_by(history, [&](int i) { return pool[i].own.last_f; }, &Candidate::rank_fav, 100);
    rank_by(history, [&](int i) { return pool[i].personal; }, &Candidate::rank_self, 100);
    rank_by(touched, [&](int i) { return pool[i].collaborative; }, &Candidate::rank_cf, 200);
    float best_cf = touched.empty() ? 0.f : pool[touched[0]].collaborative;
    for (int id : history) {
        auto &c = pool[id];
        if (c.rank_self && c.rank_self <= 42)
            c.score += 5.f + c.personal;
        else
            c.score *= .65f;
    }
    auto better = [&](int i, int j) {
        return pool[i].score == pool[j].score ? i < j : pool[i].score > pool[j].score;
    };
    const int size = min(TOP, int(touched.size()));
    partial_sort(touched.begin(), touched.begin() + size, touched.end(), better);
    touched.resize(size);
    // Retain three popular fallback listings in the learned candidate pool.
    const auto popularity_order = popular;
    if (popular.size() > 3)
        popular.resize(3);
    int tail = size;
    for (int i : popular)
        if (find(touched.begin(), touched.end(), i) == touched.end()) {
            do {
                --tail;
            } while (find(popular.begin(), popular.end(), touched[tail]) != popular.end());
            touched[tail] = i;
        }
    popular = popularity_order;
    rank_by(touched, [&](int i) { return stat[i].interest; }, &Candidate::rank_quality, TOP);
    sort(touched.begin(), touched.end(), better);
    const float best = size ? pool[touched[0]].score : 0.f;
    for (int rank = 0; rank < size; ++rank) {
        int i = touched[rank];
        const int label = find(q.relevant.begin(), q.relevant.end(), i) != q.relevant.end();
        // Uniform sampling of negatives only on fit days. Never remove a positive
        // or use labels to add missed items to the candidate set.
        if (day >= 3 && !label) {
            uint32_t hash = uint32_t(q.row) * 2654435761u + uint32_t(s.items[i].id) * 2246822519u;
            hash = (hash ^ (hash >> 16)) * 0x7feb352du;
            if ((hash ^ (hash >> 15)) % 9 != 0)
                continue;
        }
        const auto &v = stat[i];
        const auto &c = pool[i];
        const auto &p = c.own;
        const auto &z = c.votes;
        const auto &x = c.link;
        const auto &l = geo[s.loc[i]];
        const auto &local = l.self;
        auto it = find(popular.begin(), popular.end(), i);
        const int pop_rank = it == popular.end() ? 11 : int(it - popular.begin()) + 1;
        auto age = [&](int t) { return t == NEVER || t == 0 ? -1 : cut - t; };
        float mean_pop = user_avg_pop / max(1, unique);
        float mean_interest = user_avg_interest / max(1, unique);
        float audience = log1pf(v.users);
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
