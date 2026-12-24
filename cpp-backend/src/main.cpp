#include "inference_engine.h"
#include <httplib.h>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <sstream>
#include <iomanip>
#include <chrono>

std::string vector_to_json_array(const std::vector<float>& vec) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        oss << std::setprecision(9) << vec[i];
        if (i != vec.size() - 1) oss << ",";
    }
    oss << "]";
    return oss.str();
}

std::string vector_to_json_array_int(const std::vector<int>& vec) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        oss << vec[i];
        if (i != vec.size() - 1) oss << ",";
    }
    oss << "]";
    return oss.str();
}

int main(int argc, char* argv[]) {
    setenv("OPENCV_IO_MAX_IMAGE_PIXELS","8000000",1);
    std::string model_path = "../models/resnet18_ir9.onnx";
    if (argc > 1) {
        model_path = argv[1];
    }

    std::cout << "Initializing InferenceEngine with model: " << model_path << std::endl;
    InferenceEngine engine(model_path);

    // 热身与用户请求分开，固定工作线程上限，避免在小型主机无限扩展。
    engine.infer(cv::Mat::zeros(224, 224, CV_8UC3));
    // A single, operator-configured asset. No client-supplied file paths.
    std::string example;
    if (const auto* path=std::getenv("DEMO_SAMPLE")) {
        std::ifstream input(path,std::ios::binary|std::ios::ate);
        const auto size=input.tellg();
        if (size<=0 || size>10*1024*1024) return 2;
        example.resize(static_cast<size_t>(size));
        input.seekg(0);
        if (!input.read(example.data(),size)) return 2;
    }
    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(2); };
    svr.set_payload_max_length(10 * 1024 * 1024);

    svr.Post("/api/inference", [&](const httplib::Request& req, httplib::Response& res) {
        const bool demo=req.get_param_value("example")=="1";
        if (demo && !req.body.empty()) {
            res.status=400;
            res.set_content(R"({"error":"Unexpected request body"})","application/json");
            return;
        }
        const auto& bytes=demo?example:req.body;
        if (bytes.empty()) {
            res.status = 400;
            res.set_content(R"({"error":"Empty image"})", "application/json");
            return;
        }
        try {
            if (bytes.compare(0,2,"\xff\xd8")!=0 && bytes.compare(0,8,"\x89PNG\r\n\x1a\n")!=0) {
                res.status=400;
                res.set_content(R"({"error":"Expected JPEG or PNG"})","application/json");
                return;
            }
            auto begin=std::chrono::steady_clock::now();
            std::vector<char> img_data(bytes.begin(), bytes.end());
            cv::Mat img;
            try { img = cv::imdecode(img_data, cv::IMREAD_COLOR); }
            catch (const cv::Exception&) { img.release(); }

            if (img.empty() || img.total()>8000000) {
                res.status = 400;
                res.set_content(R"({"error": "Invalid image data"})", "application/json");
                return;
            }

            auto decoded=std::chrono::steady_clock::now();
            auto decode_us=std::chrono::duration_cast<std::chrono::microseconds>(decoded-begin).count();
            InferenceEngine::Profile profile;
            auto [top5_values, top5_indices, probabilities, time_us] = engine.infer(img,&profile);

            std::ostringstream json;
            json << "{";
            json << R"("timings_us":{"decode":)" << decode_us
                 << R"(,"preprocess":)" << profile.preprocess_us
                 << R"(,"model":)" << time_us
                 << R"(,"postprocess":)" << profile.postprocess_us << "},";
            json << "\"top5_values\":" << vector_to_json_array(top5_values) << ",";
            json << "\"top5_indices\":" << vector_to_json_array_int(top5_indices) << ",";
            json << "\"top5_probabilities\":" << vector_to_json_array(probabilities) << ",";
            json << "\"inference_time_us\":" << time_us;
            json << "}";

            res.set_content(json.str(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            std::cerr << e.what() << std::endl;
            std::string err = R"({"error":"Inference failed"})";
            res.set_content(err, "application/json");
        }
    });

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok","model":"ResNet18","runtime":"ONNX Runtime","classes":1000,"profile":1})", "application/json");
    });

    const char* host = std::getenv("BIND_ADDRESS");
    if (!host) host = "0.0.0.0";
    int port = argc > 2 ? std::stoi(argv[2]) : 8080;
    if (port < 1 || port > 65535) return 2;
    return svr.listen(host, port) ? 0 : 1;
}
