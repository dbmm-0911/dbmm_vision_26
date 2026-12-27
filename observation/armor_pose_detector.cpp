#include "../tradition/detector.hpp"
// 模块：YOLO11 装甲板角点检测。不同推理后端共享图像预处理、候选解码和灯条精修。
#include "armor_pose_detector.hpp"
#include "light_bar_refinement.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

#ifdef IMCA_WITH_OPENVINO
#include <openvino/openvino.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#endif

#ifdef IMCA_WITH_TENSORRT_RTX
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

namespace ekf {
namespace {

// 检测输出协议：每个候选包含框、目标分数，以及四个关键点的坐标和分数。
constexpr int kKeypointCount = 4;
constexpr int kValuesPerKeypoint = 3;
constexpr int kPredictionWidth = 5 + kKeypointCount * kValuesPerKeypoint;

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

const char* detector_backend_name(DetectorBackend backend) {
    switch (backend) {
        case DetectorBackend::Tradition: return "Tradition";
        case DetectorBackend::Cuda: return "TensorRT RTX CUDA";
        case DetectorBackend::OpenVino: return "OpenVINO CPU";
    }
    return "Unknown";
}

struct ArmorPoseDetector::Backend {
    virtual ~Backend() = default;
    virtual void set_input(const cv::Mat& blob) = 0;
    virtual cv::Mat forward() = 0;
};

#ifdef IMCA_WITH_OPENVINO
struct ArmorPoseDetector::OpenVinoBackend final : Backend {
    explicit OpenVinoBackend(const DetectorConfig& config)
        : input_shape{1, 3, static_cast<std::size_t>(config.input_size.height),
                      static_cast<std::size_t>(config.input_size.width)} {
        auto model = core.read_model(config.model_path);
        const auto floating = [](const ov::element::Type& type) {
            return type == ov::element::f32 || type == ov::element::f16;
        };
        if (model->inputs().size() != 1 || model->outputs().size() != 1 ||
            model->input().get_partial_shape() != ov::PartialShape(input_shape) ||
            !floating(model->input().get_element_type()) || !floating(model->output().get_element_type())) {
            throw std::runtime_error("unexpected OpenVINO pose model input or output");
        }
        // 推理请求接收 8 位张量，由 OpenVINO 转成浮点并按模型输入比例归一化。
        ov::preprocess::PrePostProcessor preprocess(model);
        preprocess.input().tensor().set_element_type(ov::element::u8);
        preprocess.input().preprocess().convert_element_type(ov::element::f32)
            .scale(static_cast<float>(1.0 / config.pixel_scale));
        // 由预处理器适配 FP16/FP32 模型，解码器始终读取 FP32。
        preprocess.output().tensor().set_element_type(ov::element::f32);
        auto compiled = core.compile_model(preprocess.build(), "CPU",
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::hint::inference_precision(ov::element::f32),
            ov::inference_num_threads(cv::getNumThreads()));
        request = compiled.create_infer_request();
    }

    void set_input(const cv::Mat& blob) override {
        request.set_input_tensor(ov::Tensor(ov::element::u8, input_shape, blob.data));
    }

    cv::Mat forward() override {
        request.infer();
        auto output = request.get_output_tensor();
        const auto shape = output.get_shape();
        if (shape.size() != 3 || shape[0] != 1 ||
            shape[1] != kPredictionWidth || shape[2] > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("unexpected OpenVINO pose model output shape");
        }
        const int size[]{1, static_cast<int>(shape[1]), static_cast<int>(shape[2])};
        // 推理请求持有输出内存，本帧解码在下一次推理之前完成。
        return cv::Mat(3, size, CV_32F, output.data<float>());
    }

    ov::Core core;
    ov::Shape input_shape;
    ov::InferRequest request;
};
#endif

#ifdef IMCA_WITH_TENSORRT_RTX
struct ArmorPoseDetector::TensorRtBackend final : Backend {
    explicit TensorRtBackend(const DetectorConfig& config) : scale(config.pixel_scale) {
        std::ifstream file(config.cuda_engine_path, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0) {
            throw std::runtime_error("cannot open TensorRT RTX engine: " + config.cuda_engine_path);
        }
        std::vector<char> contents(static_cast<std::size_t>(file.tellg()));
        file.seekg(0);
        if (!file.read(contents.data(), static_cast<std::streamsize>(contents.size()))) {
            throw std::runtime_error("cannot read TensorRT RTX engine: " + config.cuda_engine_path);
        }
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) {
            throw std::runtime_error("cannot create TensorRT RTX runtime");
        }
        engine.reset(runtime->deserializeCudaEngine(contents.data(), contents.size()));
        if (!engine || engine->getNbIOTensors() != 2) {
            throw std::runtime_error("expected a TensorRT RTX engine with one input and one output");
        }
        const char* input = nullptr;
        const char* output = nullptr;
        for (int i = 0; i < engine->getNbIOTensors(); ++i) {
            const char* name = engine->getIOTensorName(i);
            if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
                input = name;
            } else if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
                output = name;
            }
        }
        if (!input || !output || engine->getTensorDataType(input) != nvinfer1::DataType::kFLOAT ||
            engine->getTensorDataType(output) != nvinfer1::DataType::kFLOAT ||
            engine->getTensorFormat(input) != nvinfer1::TensorFormat::kLINEAR ||
            engine->getTensorFormat(output) != nvinfer1::TensorFormat::kLINEAR) {
            throw std::runtime_error("expected linear FP32 tensor I/O for the TensorRT RTX engine");
        }
        // 缓冲区按静态尺寸分配，因此引擎必须匹配配置的单张输入尺寸和关键点输出格式。
        const auto in = engine->getTensorShape(input);
        const auto out = engine->getTensorShape(output);
        if (in.nbDims != 4 || in.d[0] != 1 || in.d[1] != 3 ||
            in.d[2] != config.input_size.height || in.d[3] != config.input_size.width ||
            out.nbDims != 3 || out.d[0] != 1 ||
            (out.d[1] != kPredictionWidth && out.d[2] != kPredictionWidth) ||
            out.d[1] <= 0 || out.d[1] > INT_MAX || out.d[2] <= 0 || out.d[2] > INT_MAX) {
            throw std::runtime_error("unexpected TensorRT RTX pose tensor shape");
        }
        context.reset(engine->createExecutionContext());
        if (!context) {
            throw std::runtime_error("cannot create TensorRT RTX execution context");
        }
        const int input_shape[]{1, 3, config.input_size.height, config.input_size.width};
        const int output_shape[]{1, static_cast<int>(out.d[1]), static_cast<int>(out.d[2])};
        input_bytes = static_cast<std::size_t>(3) * in.d[2] * in.d[3] * sizeof(float);
        output_bytes = static_cast<std::size_t>(out.d[1]) * out.d[2] * sizeof(float);
        // 页锁定主机内存用于异步传输，主机和设备缓冲均在构造时分配并按帧复用。
        check(cudaStreamCreateWithFlags(&buffers.stream, cudaStreamNonBlocking), "create stream");
        check(cudaMallocHost(&buffers.host_input, input_bytes), "allocate host input");
        check(cudaMallocHost(&buffers.host_output, output_bytes), "allocate host output");
        check(cudaMalloc(&buffers.device_input, input_bytes), "allocate device input");
        check(cudaMalloc(&buffers.device_output, output_bytes), "allocate device output");
        if (!context->setTensorAddress(input, buffers.device_input) ||
            !context->setTensorAddress(output, buffers.device_output)) {
            throw std::runtime_error("cannot bind TensorRT RTX tensors");
        }
        host_input = cv::Mat(4, input_shape, CV_32F, buffers.host_input);
        host_output = cv::Mat(3, output_shape, CV_32F, buffers.host_output);
    }

    void set_input(const cv::Mat& blob) override {
        blob.convertTo(host_input, CV_32F, scale);
        check(cudaMemcpyAsync(buffers.device_input, buffers.host_input, input_bytes,
                              cudaMemcpyHostToDevice, buffers.stream), "copy model input");
    }

    cv::Mat forward() override {
        if (!context->enqueueV3(buffers.stream)) {
            throw std::runtime_error("TensorRT RTX inference failed");
        }
        check(cudaMemcpyAsync(buffers.host_output, buffers.device_output, output_bytes,
                              cudaMemcpyDeviceToHost, buffers.stream), "copy model output");
        // 同一流依次完成输入拷贝、推理和输出拷贝。同步完成后 CPU 才能读取输出。
        check(cudaStreamSynchronize(buffers.stream), "finish inference");
        return host_output;
    }

private:
    static void check(cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("TensorRT RTX: ") + operation + ": " +
                                     cudaGetErrorString(status));
        }
    }

    struct Logger final : nvinfer1::ILogger {
        void log(Severity severity, const char* message) noexcept override {
            if (severity <= Severity::kWARNING) {
                std::cerr << "TensorRT RTX: " << message << '\n';
            }
        }
    };

    struct Buffers {
        cudaStream_t stream = nullptr;
        void* host_input = nullptr;
        void* host_output = nullptr;
        void* device_input = nullptr;
        void* device_output = nullptr;

        ~Buffers() {
            if (stream) {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
            if (device_input) cudaFree(device_input);
            if (device_output) cudaFree(device_output);
            if (host_input) cudaFreeHost(host_input);
            if (host_output) cudaFreeHost(host_output);
        }
    };

    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    Buffers buffers;
    cv::Mat host_input;
    cv::Mat host_output;
    double scale;
    std::size_t input_bytes = 0;
    std::size_t output_bytes = 0;
};
#endif

ArmorPoseDetector::ArmorPoseDetector(const DetectorConfig& config) : config_(config) {
    switch (config.backend) {
    case DetectorBackend::Tradition:
        return;
    case DetectorBackend::Cuda:
#ifdef IMCA_WITH_TENSORRT_RTX
        backend_ = std::make_unique<TensorRtBackend>(config);
        return;
#else
        throw std::runtime_error("CUDA engine requires -DIMCA_WITH_TENSORRT_RTX=ON");
#endif
    case DetectorBackend::OpenVino:
#ifdef IMCA_WITH_OPENVINO
        backend_ = std::make_unique<OpenVinoBackend>(config);
        return;
#else
        throw std::runtime_error("OpenVINO requires -DIMCA_WITH_OPENVINO=ON");
#endif
    }
    throw std::invalid_argument("Unknown detector backend");
}

ArmorPoseDetector::~ArmorPoseDetector() = default;

const char* ArmorPoseDetector::backend_name() const {
    return detector_backend_name(config_.backend);
}

void ArmorPoseDetector::warm_up() {
    if (config_.backend == DetectorBackend::Tradition) return;
    // 用全零输入提前推理一次，把后端初始化和模型分配移到首帧处理前。
    const int shape[] = {1, 3, config_.input_size.height, config_.input_size.width};
    const cv::Mat blob(4, shape, CV_8U, cv::Scalar::all(0));
    backend_->set_input(blob);
    backend_->forward();
}

void ArmorPoseDetector::prepare(const cv::Mat& bgr, PreparedInput& input, DetectorTimings& timings) const {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        throw std::invalid_argument("ArmorPoseDetector::prepare expects a non-empty CV_8UC3 BGR image");
    }
    if (config_.backend == DetectorBackend::Tradition) return;
    auto started = Clock::now();
    make_letterbox(bgr, input);
    timings.letterbox_ms = elapsed_ms(started);

    started = Clock::now();
    // 打包时将 BGR 转为 RGB，生成 [1, 3, H, W] 的 8 位张量。各后端再负责浮点转换和归一化。
    cv::dnn::blobFromImage(input.letterboxed_, input.blob_, 1.0, config_.input_size,
                           cv::Scalar(), true, false, CV_8U);
    timings.blob_ms = elapsed_ms(started);
}

std::vector<ArmorDetection> ArmorPoseDetector::infer(
    const cv::Mat& bgr, const PreparedInput& input, DetectorTimings& timings) {
    const auto started = Clock::now();
    if (config_.backend == DetectorBackend::Tradition) {
        timings.forward_started = started;
        tradition::Config tcfg;
        tcfg.target_color = config_.light_bar.target_color == 1 ? tradition::Color::Red
                          : config_.light_bar.target_color == 2 ? tradition::Color::Blue
                                                                : tradition::Color::Any;
        tcfg.min_length = config_.tradition_min_length_px;
        tcfg.min_value = config_.tradition_min_value;
        tcfg.side_min_value = config_.tradition_side_min_value;
        const auto plates = tradition::detect(bgr, tcfg);
        timings.forward_finished = Clock::now();
        std::vector<ArmorDetection> detections;
        detections.reserve(plates.size());
        for (const auto& plate : plates) {
            const float confidence = 1.0F / (1.0F + plate.cost);
            if (!std::isfinite(confidence) || confidence < config_.confidence_threshold) {
                continue;
            }
            auto& d = detections.emplace_back();
            d.keypoints = plate.corners;
            d.box = cv::boundingRect(cv::Mat(d.keypoints)) & cv::Rect({}, bgr.size());
            d.confidence = confidence;
            d.geometric_candidate = true;
            d.light_refined = true;
            d.light_color = plate.color;
        }
        timings.decode_ms = elapsed_ms(timings.forward_finished);
        return detections;
    }
    backend_->set_input(input.blob_);
    timings.forward_started = Clock::now();
    timings.set_input_ms = elapsed_ms(started, timings.forward_started);
    const cv::Mat output = backend_->forward();
    timings.forward_finished = Clock::now();

    auto detections = decode(output, input, bgr.size());
    for(auto geometric:detect_light_pairs(bgr,config_.light_bar)){
        bool merged=false;
        for(auto& d:detections){const double intersection=(d.box&geometric.box).area();if(intersection/std::max(1.,double(std::min(d.box.area(),geometric.box.area())))>.4){
            d.keypoints=geometric.keypoints;d.keypoint_confidence=geometric.keypoint_confidence;d.light_refined=true;d.light_color=geometric.light_color;merged=true;break;}}
        if(!merged)detections.push_back(geometric);
    }
    timings.decode_ms = elapsed_ms(timings.forward_finished);
    return detections;
}

void ArmorPoseDetector::make_letterbox(const cv::Mat& source, PreparedInput& input) const {
    // 等比缩放后居中补边，保存比例与偏移，解码时可逆变换回原图坐标。
    const float scale = std::min(static_cast<float>(config_.input_size.width) / source.cols,
                                 static_cast<float>(config_.input_size.height) / source.rows);
    const int resized_width = static_cast<int>(std::round(source.cols * scale));
    const int resized_height = static_cast<int>(std::round(source.rows * scale));
    const int pad_x = (config_.input_size.width - resized_width) / 2;
    const int pad_y = (config_.input_size.height - resized_height) / 2;

    // 复用最终输入缓冲，直接缩放到中心 ROI，省去中间图像及边框复制。
    input.letterboxed_.create(config_.input_size, source.type());
    input.letterboxed_.setTo(cv::Scalar::all(config_.padding_value));
    auto destination = input.letterboxed_(cv::Rect(pad_x, pad_y, resized_width, resized_height));
    cv::resize(source, destination, destination.size());
    input.scale_ = scale;
    input.pad_x_ = pad_x;
    input.pad_y_ = pad_y;
}

std::vector<ArmorDetection> ArmorPoseDetector::decode(const cv::Mat& output,
    const PreparedInput& input,cv::Size source_size) const {
    return decode_armor_pose_output(output,config_,source_size,input.scale_,input.pad_x_,input.pad_y_);
}

void draw_armor_detections(cv::Mat& bgr, const std::vector<ArmorDetection>& detections,
                           const VisualStyle& style) {
    for (const auto& detection : detections) {
        for (int i = 0; i < kKeypointCount; ++i) {
            const cv::Point point(detection.keypoints[i]);
            const cv::Point next(detection.keypoints[(i + 1) % kKeypointCount]);
            cv::line(bgr, point, next,
                     style.prediction_color, style.line_width, cv::LINE_AA);
            cv::circle(bgr, point, style.point_radius, style.observation_color, cv::FILLED, cv::LINE_AA);
        }
        const std::string label = detection.armor_class != ArmorClass::Unknown
            ? cv::format("%s %.2f",
                         detection.class_label.empty() ? armor_class_name(detection.armor_class)
                                                       : detection.class_label.c_str(),
                         detection.class_confidence)
            : cv::format("armor %.2f", detection.confidence);
        cv::putText(bgr, label, detection.box.tl() + cv::Point(0, -style.label_gap),
                    cv::FONT_HERSHEY_SIMPLEX, style.detection_font_scale, style.prediction_color, style.line_width, cv::LINE_AA);
    }
}

}  // namespace ekf
