#include "inference_engine.h"
#include <iostream>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <numeric>

InferenceEngine::InferenceEngine(const std::string& model_path)
    : env(ORT_LOGGING_LEVEL_WARNING, "InferenceEngine"),
      session(nullptr),
      memory_info(nullptr) {

    Ort::SessionOptions session_options;

    int num_cores = 2;
    if (const auto* value = std::getenv("ORT_INTRA_THREADS")) {
        if (value[0] < '1' || value[0] > '4' || value[1] != '\0')
            throw std::invalid_argument("ORT_INTRA_THREADS must be 1..4");
        num_cores = value[0] - '0';
    }
    session_options.SetIntraOpNumThreads(num_cores);
    // Do not spend the shared CPU quota spinning while the queue is empty.
    session_options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    std::cout << "Set IntraOp threads: " << num_cores << std::endl;

    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    try {
        session = Ort::Session(env, model_path.c_str(), session_options);
        std::cout << "Model loaded successfully: " << model_path << std::endl;
    } catch (const Ort::Exception& e) {
        std::cerr << "Failed to load model: " << e.what() << std::endl;
        throw;
    }
}

Classification InferenceEngine::infer(const cv::Mat& img, Profile* profile) {
    const auto begin=std::chrono::steady_clock::now();
    cv::Mat resized, float_img, rgb_img, blob;
    cv::resize(img, resized, cv::Size(input_width, input_height));
    resized.convertTo(float_img, CV_32FC3, 1.0 / 255.0);
    cv::cvtColor(float_img, rgb_img, cv::COLOR_BGR2RGB);

    if (!rgb_img.isContinuous()) {
        rgb_img = rgb_img.clone();
    }

    blob = cv::dnn::blobFromImage(rgb_img);

    float mean[3] = {0.485f, 0.456f, 0.406f};
    float std[3] = {0.229f, 0.224f, 0.225f};
    float* data = blob.ptr<float>();
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < input_height * input_width; ++i) {
            data[c * input_height * input_width + i] = (data[c * input_height * input_width + i] - mean[c]) / std[c];
        }
    }

    std::vector<int64_t> input_shape = {batch_size, channels, input_height, input_width};
    size_t input_tensor_size = batch_size * channels * input_height * input_width;

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        blob.ptr<float>(),
        input_tensor_size,
        input_shape.data(),
        input_shape.size()
    );

    std::vector<Ort::Value> output_tensors;
    auto start = std::chrono::steady_clock::now();

    try {
        output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            &input_name, &input_tensor, 1,
            &output_name, 1
        );
    } catch (const Ort::Exception& e) {
        std::cerr << "Inference failed: " << e.what() << std::endl;
        throw;
    }

    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    auto result=classify(output_data, output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount(), duration);
    if (profile) {
        const auto finish=std::chrono::steady_clock::now();
        profile->preprocess_us=std::chrono::duration_cast<std::chrono::microseconds>(start-begin).count();
        profile->postprocess_us=std::chrono::duration_cast<std::chrono::microseconds>(finish-end).count();
    }
    return result;
}
