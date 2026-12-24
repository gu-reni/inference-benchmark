#ifndef INFERENCE_ENGINE_H
#define INFERENCE_ENGINE_H

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include "classification.h"
#include <vector>
#include <string>
#include <chrono>

class InferenceEngine {
public:
    explicit InferenceEngine(const std::string& model_path);
    ~InferenceEngine() = default;
    struct Profile { long long preprocess_us=0, postprocess_us=0; };
    Classification infer(const cv::Mat& img, Profile* profile=nullptr);

private:
    Ort::Env env{nullptr};
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory_info{nullptr};
    
    static constexpr const char* input_name = "input";
    static constexpr const char* output_name = "output";
    
    static constexpr int64_t batch_size = 1;
    static constexpr int64_t channels = 3;
    static constexpr int64_t input_height = 224;
    static constexpr int64_t input_width = 224;
};

#endif