// 模块：YOLO11 装甲板角点检测。不同推理后端共享图像预处理、候选解码和灯条精修。
#include "armor_pose_detector.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#ifdef EKF_WITH_OPENVINO
#include <openvino/openvino.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#endif

#ifdef EKF_WITH_TENSORRT_RTX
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
        case DetectorBackend::Cuda: return "CUDA";
        case DetectorBackend::Cpu: return "OpenCV CPU";
        case DetectorBackend::OpenVino: return "OpenVINO CPU";
    }
    return "Unknown";
}

struct ArmorPoseDetector::OpenVinoBackend {
#ifdef EKF_WITH_OPENVINO
    explicit OpenVinoBackend(const DetectorConfig& config)
        : input_shape{1, 3, static_cast<std::size_t>(config.input_size.height),
                      static_cast<std::size_t>(config.input_size.width)} {
        auto model = core.read_model(config.model_path);
        if (model->inputs().size() != 1 || model->input().get_partial_shape() != ov::PartialShape(input_shape) ||
            model->input().get_element_type() != ov::element::f32 || model->outputs().size() != 1 ||
            model->output().get_element_type() != ov::element::f32) {
            throw std::runtime_error("unexpected OpenVINO pose model input or output");
        }
        // 推理请求接收 8 位张量，由 OpenVINO 转成浮点并按模型输入比例归一化。
        ov::preprocess::PrePostProcessor preprocess(model);
        preprocess.input().tensor().set_element_type(ov::element::u8);
        preprocess.input().preprocess().convert_element_type(ov::element::f32)
            .scale(static_cast<float>(1.0 / config.pixel_scale));
        auto compiled = core.compile_model(preprocess.build(), "CPU",
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::hint::inference_precision(ov::element::f32),
            ov::inference_num_threads(cv::getNumThreads()));
        request = compiled.create_infer_request();
    }

    ov::Core core;
    ov::Shape input_shape;
    ov::InferRequest request;
#endif
};

struct ArmorPoseDetector::TensorRtBackend {
#ifdef EKF_WITH_TENSORRT_RTX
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

    void set_input(const cv::Mat& blob) {
        blob.convertTo(host_input, CV_32F, scale);
        check(cudaMemcpyAsync(buffers.device_input, buffers.host_input, input_bytes,
                              cudaMemcpyHostToDevice, buffers.stream), "copy model input");
    }

    cv::Mat forward() {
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
#endif
};

ArmorPoseDetector::ArmorPoseDetector(const DetectorConfig& config)
    : config_(config) {
    if (config_.backend == DetectorBackend::Cuda && !config_.cuda_engine_path.empty()) {
#ifdef EKF_WITH_TENSORRT_RTX
        tensorrt_ = std::make_unique<TensorRtBackend>(config_);
        return;
#else
        std::cerr << "TensorRT RTX support is disabled in this build; using OpenCV CUDA\n";
#endif
    }
    if (config_.backend == DetectorBackend::OpenVino) {
#ifdef EKF_WITH_OPENVINO
        openvino_ = std::make_unique<OpenVinoBackend>(config_);
        return;
#else
        throw std::runtime_error("OpenVINO backend requires -DEKF_WITH_OPENVINO=ON");
#endif
    }

    net_ = cv::dnn::readNetFromONNX(config.model_path);
    if (net_.empty()) {
        throw std::runtime_error("failed to load pose model: " + config.model_path);
    }
    if (config_.backend == DetectorBackend::Cpu) {
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        return;
    }
    // 选择 CUDA 时，在构造阶段检查后端可用性。
    const auto cuda_targets = cv::dnn::getAvailableTargets(cv::dnn::DNN_BACKEND_CUDA);
    const auto target = config_.cuda_fp16 ? cv::dnn::DNN_TARGET_CUDA_FP16 : cv::dnn::DNN_TARGET_CUDA;
    if (std::find(cuda_targets.begin(), cuda_targets.end(), target) == cuda_targets.end()) {
        throw std::runtime_error(config_.cuda_fp16
            ? "CUDA FP16 is unavailable; set detector.cuda_fp16 to 0 to use CUDA FP32"
            : "OpenCV was built without CUDA DNN support; rebuild/install OpenCV with CUDA enabled");
    }
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
    net_.setPreferableTarget(target);
}

ArmorPoseDetector::~ArmorPoseDetector() = default;

const char* ArmorPoseDetector::backend_name() const {
    if (tensorrt_) return "TensorRT RTX CUDA";
    if (config_.backend == DetectorBackend::Cuda) {
        return config_.cuda_fp16 ? "CUDA FP16" : "CUDA FP32";
    }
    return detector_backend_name(config_.backend);
}

void ArmorPoseDetector::set_input(const cv::Mat& blob) {
#ifdef EKF_WITH_TENSORRT_RTX
    if (tensorrt_) {
        tensorrt_->set_input(blob);
        return;
    }
#endif
#ifdef EKF_WITH_OPENVINO
    if (openvino_) {
        openvino_->request.set_input_tensor(
            ov::Tensor(ov::element::u8, openvino_->input_shape, blob.data));
        return;
    }
#endif
    net_.setInput(blob, "", config_.pixel_scale);
}

cv::Mat ArmorPoseDetector::forward() {
#ifdef EKF_WITH_TENSORRT_RTX
    if (tensorrt_) {
        return tensorrt_->forward();
    }
#endif
#ifdef EKF_WITH_OPENVINO
    if (openvino_) {
        openvino_->request.infer();
        auto output = openvino_->request.get_output_tensor();
        const auto shape = output.get_shape();
        if (shape.size() != 3 || shape[0] != 1 ||
            shape[1] != kPredictionWidth || shape[2] > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("unexpected OpenVINO pose model output shape");
        }
        const int size[]{1, static_cast<int>(shape[1]), static_cast<int>(shape[2])};
        // 推理请求持有输出内存，本帧解码在下一次推理之前完成。
        return cv::Mat(3, size, CV_32F, output.data<float>());
    }
#endif
    return net_.forward();
}

void ArmorPoseDetector::warm_up() {
    // 用全零输入提前推理一次，把后端初始化和模型分配移到首帧处理前。
    const int shape[] = {1, 3, config_.input_size.height, config_.input_size.width};
    const cv::Mat blob(4, shape, CV_8U, cv::Scalar::all(0));
    set_input(blob);
    forward();
}

void ArmorPoseDetector::prepare(const cv::Mat& bgr, PreparedInput& input, DetectorTimings& timings) const {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        throw std::invalid_argument("ArmorPoseDetector::prepare expects a non-empty CV_8UC3 BGR image");
    }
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
    set_input(input.blob_);
    timings.forward_started = Clock::now();
    timings.set_input_ms = elapsed_ms(started, timings.forward_started);
    const cv::Mat output = forward();
    timings.forward_finished = Clock::now();

    auto detections = decode(output, input, bgr.size());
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

    cv::resize(source, input.resized_, cv::Size(resized_width, resized_height));
    cv::copyMakeBorder(input.resized_, input.letterboxed_,
                       pad_y, config_.input_size.height - resized_height - pad_y,
                       pad_x, config_.input_size.width - resized_width - pad_x,
                       cv::BORDER_CONSTANT, cv::Scalar::all(config_.padding_value));
    input.scale_ = scale;
    input.pad_x_ = pad_x;
    input.pad_y_ = pad_y;
}

std::vector<ArmorDetection> ArmorPoseDetector::decode(const cv::Mat& output,
                                                       const PreparedInput& input,
                                                       cv::Size source_size) const {
    if (output.empty() || output.dims < 2 || output.dims > 3) {
        throw std::runtime_error("unexpected YOLO pose output rank");
    }
    // 每个候选固定含 17 个值，候选数 N 由模型输出决定。支持 [1, 17, N] 和 [1, N, 17]。
    const int rows = output.dims == 3 ? output.size[1] : output.size[0];
    const int columns = output.dims == 3 ? output.size[2] : output.size[1];
    const bool channels_first = rows == kPredictionWidth;
    if (!channels_first && columns != kPredictionWidth) {
        throw std::runtime_error("unexpected YOLO pose output shape (expected 17 values per candidate)");
    }
    const int candidate_count = channels_first ? columns : rows;
    const float* values = output.ptr<float>();
    // 统一访问候选维优先和属性维优先两种布局，后续解码共用同一套逻辑。
    const auto at = [&](int candidate, int channel) {
        return channels_first ? values[channel * candidate_count + candidate]
                              : values[candidate * kPredictionWidth + channel];
    };

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<std::array<cv::Point2f, kKeypointCount>> keypoints;
    for (int i = 0; i < candidate_count; ++i) {
        const float confidence = at(i, 4);
        if (!std::isfinite(confidence) || confidence < config_.confidence_threshold) {
            continue;
        }
        // 坐标先减去填边再除以缩放比例，宽高只需要除以缩放比例。
        const float center_x = (at(i, 0) - input.pad_x_) / input.scale_;
        const float center_y = (at(i, 1) - input.pad_y_) / input.scale_;
        const float width = at(i, 2) / input.scale_;
        const float height = at(i, 3) / input.scale_;
        const int left = std::clamp(static_cast<int>(std::round(center_x - width / 2)),
                                    0, source_size.width - 1);
        const int top = std::clamp(static_cast<int>(std::round(center_y - height / 2)),
                                   0, source_size.height - 1);
        const int right = std::clamp(static_cast<int>(std::round(center_x + width / 2)),
                                     0, source_size.width - 1);
        const int bottom = std::clamp(static_cast<int>(std::round(center_y + height / 2)),
                                      0, source_size.height - 1);
        if (right <= left || bottom <= top) {
            continue;
        }

        boxes.emplace_back(left, top, right - left, bottom - top);
        scores.push_back(confidence);
        std::array<cv::Point2f, kKeypointCount> points;
        for (int keypoint = 0; keypoint < kKeypointCount; ++keypoint) {
            const int base = 5 + keypoint * kValuesPerKeypoint;
            points[keypoint] = {
                (at(i, base) - input.pad_x_) / input.scale_,
                (at(i, base + 1) - input.pad_y_) / input.scale_};
        }
        keypoints.push_back(points);
    }

    // 非极大值抑制（NMS）在映射回原图的检测框上去除重叠候选。
    std::vector<int> kept;
    cv::dnn::NMSBoxes(boxes, scores, config_.confidence_threshold, config_.nms_threshold, kept);
    std::vector<ArmorDetection> detections;
    detections.reserve(kept.size());
    // NMS 返回的是过滤后候选的下标，框、角点与分数均按同一批索引读取。
    for (const int index : kept) {
        ArmorDetection detection;
        detection.confidence = scores[index];
        detection.box = boxes[index];
        for (int keypoint = 0; keypoint < kKeypointCount; ++keypoint) {
            const auto& point = keypoints[index][keypoint];
            detection.keypoints[keypoint] = {
                std::clamp(point.x, 0.0F, static_cast<float>(source_size.width - 1)),
                std::clamp(point.y, 0.0F, static_cast<float>(source_size.height - 1))};
            const float keypoint_score = at(index, 5 + keypoint * kValuesPerKeypoint + 2);
            detection.keypoint_confidence[keypoint] = std::isfinite(keypoint_score)
                ? std::clamp(keypoint_score, 0.0F, 1.0F)
                : 0.0F;
        }
        detections.push_back(detection);
    }
    return detections;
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
        const std::string label = cv::format("armor %.2f", detection.confidence);
        cv::putText(bgr, label, detection.box.tl() + cv::Point(0, -style.label_gap),
                    cv::FONT_HERSHEY_SIMPLEX, style.detection_font_scale, style.prediction_color, style.line_width, cv::LINE_AA);
    }
}

}  // namespace ekf
