cmake_minimum_required(VERSION 3.18)
project(imca_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui dnn calib3d)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(PANGOCAIRO REQUIRED IMPORTED_TARGET pangocairo)

set(MVSDK_ROOT "" CACHE PATH "MindVision SDK root")
find_path(MVSDK_INCLUDE_DIR CameraApi.h HINTS "${MVSDK_ROOT}/include" "$ENV{MVCAMSDK_DIR}/include" REQUIRED)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(MVSDK_ARCH_DIRS arm64 aarch64)
else()
    set(MVSDK_ARCH_DIRS x64 amd64)
endif()
find_library(MVSDK_LIBRARY NAMES MVSDK mvSDK CameraApi
    HINTS "${MVSDK_ROOT}/lib" "$ENV{MVCAMSDK_DIR}/lib"
    PATH_SUFFIXES ${MVSDK_ARCH_DIRS} REQUIRED)

option(BUILD_TESTING "Build offline regression tests" OFF)
include(CTest)
add_subdirectory(io)

add_library(imca_frames STATIC src/camera_transform.cpp)
target_include_directories(imca_frames PUBLIC include)
target_link_libraries(imca_frames PUBLIC opencv_core Threads::Threads)

add_library(imca_tracking_math STATIC src/plate_association.cpp src/robot_tracker.cpp)
target_include_directories(imca_tracking_math PUBLIC include)
target_link_libraries(imca_tracking_math PUBLIC Eigen3::Eigen opencv_calib3d)

add_library(imca_detection STATIC
    observation/armor_pose_detector.cpp
    observation/armor_classifier.cpp
    tradition/detector.cpp
    observation/armor_pose_decode.cpp
    observation/light_bar_refinement.cpp
    observation/light_bar_detection.cpp)
target_include_directories(imca_detection PUBLIC include observation)
target_link_libraries(imca_detection PUBLIC opencv_dnn opencv_imgproc)

add_library(imca_outpost STATIC
    outpost/phase_tracker.cpp
    outpost/lifecycle.cpp
    outpost/observation.cpp)
target_include_directories(imca_outpost PUBLIC include)
target_link_libraries(imca_outpost PUBLIC imca_tracking_math)

add_library(imca_observation STATIC
    observation/pnp_solver.cpp
    observation/observation_frame.cpp
    observation/observation_pipeline.cpp)
target_include_directories(imca_observation PUBLIC include observation)
target_link_libraries(imca_observation PUBLIC imca_frames imca_detection imca_outpost opencv_calib3d)

add_library(imca_tracking STATIC
    src/target_tracker.cpp
    src/track_pool.cpp
    src/decision_engine.cpp)
target_include_directories(imca_tracking PUBLIC include)
target_link_libraries(imca_tracking PUBLIC imca_outpost)

add_library(imca_control STATIC
    src/control_scheduler.cpp
    src/xyz_mpc.cpp
    src/gimbal_mpc.cpp
    src/aim_reference.cpp
    src/actuator_mpc.cpp)
target_include_directories(imca_control PUBLIC include)
target_link_libraries(imca_control PUBLIC imca_frames imca_tracking_math)

# Recording consumes snapshots from all three layers. None of them depends on recording.
add_library(imca_recording STATIC src/frame_recording.cpp)
target_include_directories(imca_recording PUBLIC include observation)
target_link_libraries(imca_recording PUBLIC imca_observation imca_tracking imca_control opencv_imgcodecs)

add_library(imca_vision_core STATIC
    src/app_config.cpp
    src/observation_adapter.cpp
    src/model_view.cpp
    src/xyz_preview.cpp
    src/gimbal_view.cpp)
target_include_directories(imca_vision_core PUBLIC include observation)
target_link_libraries(imca_vision_core PUBLIC imca_observation imca_tracking imca_control imca_recording opencv_highgui
    PRIVATE PkgConfig::PANGOCAIRO)

option(IMCA_WITH_OPENVINO "Enable OpenVINO CPU inference" OFF)
if(IMCA_WITH_OPENVINO)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)
    target_compile_definitions(imca_detection PRIVATE IMCA_WITH_OPENVINO)
    target_link_libraries(imca_detection PRIVATE openvino::runtime)
    add_executable(openvino_inference_test EXCLUDE_FROM_ALL tests/inference_test.cpp)
    target_compile_definitions(openvino_inference_test PRIVATE TEST_OPENVINO)
    target_link_libraries(openvino_inference_test PRIVATE imca_vision_core)
endif()

set(TENSORRT_RTX_ROOT "$ENV{TENSORRT_RTX_ROOT}" CACHE PATH "TensorRT RTX SDK directory")
find_path(TENSORRT_RTX_INCLUDE_DIR NvInfer.h
    HINTS "${TENSORRT_RTX_ROOT}" "$ENV{HOME}/.local/opt/TensorRT-RTX-1.7.1.116"
    PATH_SUFFIXES include)
find_library(TENSORRT_RTX_LIBRARY tensorrt_rtx
    HINTS "${TENSORRT_RTX_ROOT}" "$ENV{HOME}/.local/opt/TensorRT-RTX-1.7.1.116"
    PATH_SUFFIXES lib lib64)
set(_trt_default OFF)
if(TENSORRT_RTX_LIBRARY OR TENSORRT_RTX_ROOT)
    set(_trt_default ON)
endif()
option(IMCA_WITH_TENSORRT_RTX "Use TensorRT RTX for CUDA engine inference" ${_trt_default})
if(IMCA_WITH_TENSORRT_RTX)
    if(NOT TENSORRT_RTX_INCLUDE_DIR OR NOT TENSORRT_RTX_LIBRARY)
        message(FATAL_ERROR "Set TENSORRT_RTX_ROOT to the TensorRT RTX SDK directory")
    endif()
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(imca_detection PRIVATE IMCA_WITH_TENSORRT_RTX)
    target_include_directories(imca_detection SYSTEM PRIVATE "${TENSORRT_RTX_INCLUDE_DIR}")
    target_link_libraries(imca_detection PRIVATE CUDA::cudart "${TENSORRT_RTX_LIBRARY}")
    message(STATUS "TensorRT RTX: ${TENSORRT_RTX_LIBRARY}, CUDA ${CUDAToolkit_VERSION}")
    add_executable(tensorrt_inference_test EXCLUDE_FROM_ALL tests/inference_test.cpp)
    target_link_libraries(tensorrt_inference_test PRIVATE imca_vision_core)
endif()


add_library(imca_camera STATIC camera/capture_frame_reader.cpp)
target_include_directories(imca_camera PUBLIC include ${OpenCV_INCLUDE_DIRS} PRIVATE "${MVSDK_INCLUDE_DIR}")
target_link_libraries(imca_camera PUBLIC hi229_serial imca_frames PRIVATE "${MVSDK_LIBRARY}")

add_executable(recording_replay src/recording_replay.cpp)
target_include_directories(recording_replay PRIVATE include)
target_link_libraries(recording_replay PRIVATE opencv_highgui opencv_imgcodecs)

add_executable(imca_vision src/main.cpp)
target_compile_definitions(imca_vision PRIVATE
    IMCA_CAMERA_CONFIG_PATH="${PROJECT_SOURCE_DIR}/camera/mind_camera.cfg"
    IMCA_DEFAULT_CONFIG_PATH="${PROJECT_SOURCE_DIR}/yaml/imca_vision.yaml")
target_link_libraries(imca_vision PRIVATE imca_vision_core imca_camera)

add_executable(mindvision_capture camera/capture.cpp)
target_include_directories(mindvision_capture PRIVATE "${MVSDK_INCLUDE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(mindvision_capture PRIVATE "${MVSDK_LIBRARY}" ${OpenCV_LIBS})

foreach(camera_target imca_camera mindvision_capture)
    target_compile_definitions(${camera_target} PRIVATE
        IMCA_CAMERA_CONFIG_PATH="${PROJECT_SOURCE_DIR}/camera/mind_camera.cfg")
endforeach()

add_executable(camera_projection_test EXCLUDE_FROM_ALL tests/camera_projection_test.cpp)
target_link_libraries(camera_projection_test PRIVATE imca_vision_core)

if(BUILD_TESTING)
    set(vision_config "${PROJECT_SOURCE_DIR}/yaml/imca_vision.yaml")
    function(add_module_test name module)
        add_executable(${name} tests/${name}.cpp)
        target_link_libraries(${name} PRIVATE ${module})
        add_test(NAME ${name} COMMAND ${name} ${ARGN})
    endfunction()

    function(add_vision_test name)
        add_module_test(${name} imca_vision_core ${ARGN})
    endfunction()

    add_vision_test(aim_actuator_test "${vision_config}")
    add_vision_test(ekf_model_test "${vision_config}")
    add_vision_test(gimbal_closed_loop_test)
    add_vision_test(camera_serial_test "${vision_config}")
    target_include_directories(camera_serial_test PRIVATE "${MVSDK_INCLUDE_DIR}")
    target_link_libraries(camera_serial_test PRIVATE imca_camera util)
    add_vision_test(xyz_mpc_test)
    add_vision_test(gimbal_mpc_test)
    add_vision_test(aim_reference_test "${vision_config}")
    add_vision_test(control_scheduler_test "${vision_config}")
    add_module_test(outpost_phase_test imca_outpost)
    add_module_test(outpost_policy_test imca_outpost)
    add_module_test(camera_coordinates_test imca_frames)
    add_module_test(armor_decode_test imca_detection)
    add_vision_test(tradition_test "${vision_config}")
    add_module_test(frame_recording_test imca_recording)
    find_package(OpenCV REQUIRED COMPONENTS videoio)
    add_vision_test(video_recording_test "${vision_config}" "${PROJECT_SOURCE_DIR}/camera/mind_camera.cfg")
    target_link_libraries(video_recording_test PRIVATE opencv_videoio)
    add_vision_test(light_detection_test "${vision_config}" "${PROJECT_SOURCE_DIR}/tests/fixtures/oblique_strips.png")
    set_target_properties(camera_projection_test PROPERTIES EXCLUDE_FROM_ALL FALSE)
    add_test(NAME camera_projection_test COMMAND camera_projection_test "${vision_config}")
    add_module_test(pnp_yaw_test imca_observation)
    add_vision_test(observation_pipeline_test "${vision_config}")
    add_vision_test(tracking_handover_test "${vision_config}")
    add_vision_test(armor_classifier_test "${vision_config}")
    add_vision_test(outpost_tracker_test "${vision_config}")
    add_vision_test(decision_pipeline_test "${vision_config}")
endif()
