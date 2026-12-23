#include "../include/classification.h"
#include <cassert>
#include <limits>

int main() {
    std::vector<float> data(1000, 9999);
    auto a=classify(data.data(), data.size(), 12);
    assert(a.indices[0]==0 && a.indices.back()==4 && a.inference_us==12);
    assert(std::abs(a.probabilities[0]-0.001)<1e-8);
    data[42]=10020;
    auto b=classify(data.data(), data.size(), 1);
    assert(b.indices[0]==42 && b.probabilities[0]>.999);
    data[999]=std::numeric_limits<float>::quiet_NaN();
    try { classify(data.data(),1000,1); return 1; } catch (const std::runtime_error&) {}
    try { classify(data.data(),4,1); return 1; } catch (const std::runtime_error&) {}
}
