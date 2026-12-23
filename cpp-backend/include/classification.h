#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

struct Classification {
    std::vector<float> scores;
    std::vector<int> indices;
    std::vector<float> probabilities;
    long long inference_us;
};

// All ImageNet classes contribute to the denominator, including the 995 not displayed.
inline Classification classify(const float* data, size_t count, long long us) {
    if (count != 1000 || !std::all_of(data, data + count, [](float x){return std::isfinite(x);}))
        throw std::runtime_error("Unexpected ResNet output");
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin()+5, order.end(), [&](int a, int b){
        return data[a] == data[b] ? a < b : data[a] > data[b];
    });
    const double peak = data[order.front()];
    double total = 0;
    for (size_t i=0; i<count; ++i) total += std::exp(data[i]-peak);
    Classification result{{},{},{},us};
    for (int i=0; i<5; ++i) {
        int id = order[i];
        result.indices.push_back(id);
        result.scores.push_back(data[id]);
        result.probabilities.push_back(static_cast<float>(std::exp(data[id]-peak)/total));
    }
    return result;
}
