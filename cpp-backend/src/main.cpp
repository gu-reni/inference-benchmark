#include "inference_engine.h"
#include <httplib.h>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <cstdlib>
#include <sstream>
#include <iomanip>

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
    std::string model_path = "../models/resnet18.onnx";
    if (argc > 1) {
        model_path = argv[1];
    }
    
    std::cout << "Initializing InferenceEngine with model: " << model_path << std::endl;
    InferenceEngine engine(model_path);
    
    // 热身与用户请求分开，固定工作线程上限，避免在小型主机无限扩展。
    engine.infer(cv::Mat::zeros(224, 224, CV_8UC3));
    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(2); };
    svr.set_payload_max_length(10 * 1024 * 1024);
    
    svr.Post("/api/inference", [&](const httplib::Request& req, httplib::Response& res) {
        if (req.body.empty()) {
            res.status = 400;
            res.set_content(R"({"error":"Empty image"})", "application/json");
            return;
        }
        try {
            std::vector<char> img_data(req.body.begin(), req.body.end());
            cv::Mat img;
            try { img = cv::imdecode(img_data, cv::IMREAD_COLOR); }
            catch (const cv::Exception&) { img.release(); }
            
            if (img.empty()) {
                res.status = 400;
                res.set_content(R"({"error": "Invalid image data"})", "application/json");
                return;
            }
            
            auto [top5_values, top5_indices, probabilities, time_us] = engine.infer(img);
            
            std::ostringstream json;
            json << "{";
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
        res.set_content(R"({"status": "ok"})", "application/json");
    });
    
    const char* host = std::getenv("BIND_ADDRESS");
    if (!host) host = "0.0.0.0";
    int port = argc > 2 ? std::stoi(argv[2]) : 8080;
    if (port < 1 || port > 65535) return 2;
    return svr.listen(host, port) ? 0 : 1;
}
