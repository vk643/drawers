#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <vector>

constexpr int K = 16;

template<int N>
void softmax(const float *s, float *w) {
    auto max = *std::max_element(s, s + N);
    float sum = 0;
    for (int i = 0; i < N; ++i) { w[i] = std::exp(s[i] - max); sum += w[i]; }
    for (int i = 0; i < N; ++i) w[i] /= sum;
}

void unit_l2(float *w) {
    float norm = 0;
    for (int i = 0; i < K; ++i) norm += w[i] * w[i];
    norm = std::sqrt(norm);
    for (int i = 0; i < K; ++i) w[i] /= norm;
}

extern "C" void binary_select(const float *z, const int64_t *pairs, int heads, int bits,
                              int64_t *id, float *w) {
    for (int h = 0; h < heads; ++h) {
        for (int table = 0; table < 4; ++table) {
            int home = 0, first = -1, second = -1;
            float cost1 = INFINITY, cost2 = INFINITY;
            for (int bit = 0; bit < bits; ++bit) {
                const int b = 1 << (bits - 1 - bit);
                const auto offset = ((h * 4 + table) * bits + bit) * 2;
                const auto u = z[h * 32 + pairs[offset]] - z[h * 32 + pairs[offset + 1]];
                if (u > 0) home |= b;
                const float cost = std::abs(u);
                if (cost < cost1) {
                    cost2 = cost1; second = first; cost1 = cost; first = b;
                } else if (cost < cost2) {
                    cost2 = cost; second = b;
                }
            }
            const int base = (table << bits);
            const int out = h*16 + table*4;
            id[out] = base + home;
            id[out+1] = base + (home ^ first);
            id[out+2] = base + (home ^ second);
            id[out+3] = base + (home ^ first ^ second);
            const float s[] = {0, -cost1, -cost2, -(cost1 + cost2)};
            softmax<4>(s, w + out);
        }
        unit_l2(w + h*K);
    }
}

struct Entry { float score; int row, rank, cell; };
bool below(const Entry &a, const Entry &b) {
    return a.score == b.score ? a.cell > b.cell : a.score < b.score;
}

template<class T>
std::array<int, K> best(const T *scores, int n) {
    std::array<int,K> out;
    std::iota(out.begin(),out.end(),0);
    auto better=[scores](int a,int b) {
        return scores[a]==scores[b] ? a<b : scores[a]>scores[b];
    };
    // Small fixed-size heap. Only competitive scores cost O(log K).
    std::make_heap(out.begin(),out.end(),better);
    for (int i=K;i<n;++i) {
        if (better(i,out.front())) {
            std::pop_heap(out.begin(),out.end(),better);
            out.back()=i;
            std::push_heap(out.begin(),out.end(),better);
        }
    }
    std::sort(out.begin(),out.end(),better);
    return out;
}

extern "C" void product_select(const float *scores, int heads, int n, int64_t *id, float *w) {
    for (int h=0;h<heads;++h) {
        const auto *left=scores+h*n, *right=scores+(heads+h)*n;
        auto l=best(left,n), r=best(right,n);
        std::array<Entry,K> heap;
        const auto make=[&](int row,int rank) {
            return Entry{left[l[row]]+right[r[rank]],row,rank,l[row]*n+r[rank]};
        };
        for (int row=0;row<K;++row) heap[row]=make(row,0);
        auto end=heap.end();
        std::make_heap(heap.begin(),end,below);
        float values[K];
        for (int k=0;k<K;++k) {
            std::pop_heap(heap.begin(),end,below);
            auto e=*--end;
            id[h*K+k]=e.cell;
            values[k]=e.score;
            if (e.rank+1<K) {
                *end++=make(e.row,e.rank+1);
                std::push_heap(heap.begin(),end,below);
            }
        }
        softmax<K>(values,w+h*K);
        unit_l2(w+h*K);
    }
}
