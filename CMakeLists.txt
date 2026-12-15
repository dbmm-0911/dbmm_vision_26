cmake_minimum_required(VERSION 3.16)

project(EKF LANGUAGES CXX)

option(EKF_WITH_OPENVINO "Enable the OpenVINO CPU detector backend" OFF)
option(EKF_WITH_TENSORRT_RTX "Enable the optional TensorRT RTX engine for CUDA detection" OFF)
set(EKF_TENSORRT_RTX_ROOT "" CACHE PATH "TensorRT RTX SDK directory")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui dnn calib3d)
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(PANGOCAIRO REQUIRED IMPORTED_TARGET pangocairo)

add_executable(EKF
    src/app_config.cpp
    src/armor_pose_detector.cpp
    src/light_bar_refinement.cpp
    src/main.cpp
    src/model_view.cpp
    src/observation_frame.cpp
    src/plate_association.cpp
    src/pnp_solver.cpp
    src/simulator_frame_reader.cpp
)

add_library(robot_tracking src/robot_tracker.cpp src/stationary_detector.cpp)
target_include_directories(robot_tracking PUBLIC ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(robot_tracking PUBLIC Eigen3::Eigen opencv_core opencv_calib3d)
target_link_libraries(EKF PRIVATE robot_tracking)

target_include_directories(EKF
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(EKF
    PRIVATE
        Eigen3::Eigen
        ${OpenCV_LIBS}
        PkgConfig::PANGOCAIRO
        Threads::Threads
)

target_compile_definitions(EKF
    PRIVATE
        EKF_DEFAULT_CONFIG_PATH="${PROJECT_SOURCE_DIR}/yaml/ekf.yaml"
)

if(EKF_WITH_OPENVINO)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)
    target_link_libraries(EKF PRIVATE openvino::runtime)
    target_compile_definitions(EKF PRIVATE EKF_WITH_OPENVINO)
endif()

if(EKF_WITH_TENSORRT_RTX)
    find_package(CUDAToolkit REQUIRED)
    find_path(TENSORRT_RTX_INCLUDE_DIR NvInfer.h HINTS "${EKF_TENSORRT_RTX_ROOT}/include")
    find_library(TENSORRT_RTX_LIBRARY tensorrt_rtx HINTS "${EKF_TENSORRT_RTX_ROOT}/lib")
    if(NOT TENSORRT_RTX_INCLUDE_DIR OR NOT TENSORRT_RTX_LIBRARY)
        message(FATAL_ERROR "Set EKF_TENSORRT_RTX_ROOT to the extracted TensorRT RTX SDK")
    endif()
    target_include_directories(EKF SYSTEM PRIVATE "${TENSORRT_RTX_INCLUDE_DIR}")
    target_link_libraries(EKF PRIVATE CUDA::cudart "${TENSORRT_RTX_LIBRARY}")
    target_compile_definitions(EKF PRIVATE EKF_WITH_TENSORRT_RTX)
endif()

add_library(xy_mpc src/xy_mpc.cpp)
target_include_directories(xy_mpc PUBLIC ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(xy_mpc PUBLIC Eigen3::Eigen opencv_core)

add_library(xy_simulation src/xy_simulation.cpp)
target_link_libraries(xy_simulation PUBLIC xy_mpc opencv_imgproc)
target_link_libraries(EKF PRIVATE xy_simulation)

add_library(xyz_mpc src/xyz_mpc.cpp)
target_include_directories(xyz_mpc PUBLIC ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(xyz_mpc PUBLIC Eigen3::Eigen opencv_core)

add_library(gimbal_mpc src/gimbal_mpc.cpp src/gimbal_view.cpp)
target_link_libraries(gimbal_mpc PUBLIC xy_mpc xyz_mpc opencv_imgproc)
target_link_libraries(EKF PRIVATE gimbal_mpc)

add_executable(gimbal_motion_demo examples/gimbal_motion_demo.cpp)
target_link_libraries(gimbal_motion_demo PRIVATE gimbal_mpc opencv_highgui opencv_imgcodecs)

add_library(xyz_simulation src/xyz_simulation.cpp)
target_link_libraries(xyz_simulation PUBLIC xyz_mpc opencv_imgproc)
target_link_libraries(EKF PRIVATE xyz_simulation)

add_executable(xyz_mpc_demo examples/xyz_mpc_demo.cpp)
target_link_libraries(xyz_mpc_demo PRIVATE xyz_simulation opencv_imgcodecs)

add_executable(xyz_motion_demo examples/xyz_motion_demo.cpp)
target_link_libraries(xyz_motion_demo PRIVATE xyz_mpc opencv_highgui opencv_imgproc opencv_imgcodecs)

add_executable(xy_mpc_demo examples/xy_mpc_demo.cpp)
target_link_libraries(xy_mpc_demo PRIVATE xy_simulation opencv_imgcodecs)

add_executable(xy_motion_demo examples/xy_motion_demo.cpp)
target_link_libraries(xy_motion_demo PRIVATE xy_mpc opencv_highgui opencv_imgproc opencv_imgcodecs)

include(CTest)
add_executable(stationary_ab experiments/stationary_ab.cpp src/app_config.cpp)
target_link_libraries(stationary_ab PRIVATE robot_tracking gimbal_mpc)
target_compile_definitions(stationary_ab PRIVATE EKF_EXPERIMENT_CONFIG_PATH="${PROJECT_SOURCE_DIR}/yaml/ekf.yaml")

if(BUILD_TESTING)
    add_executable(stationary_detector_test tests/stationary_detector_test.cpp)
    target_link_libraries(stationary_detector_test PRIVATE robot_tracking)
    add_test(NAME stationary_detector_test COMMAND stationary_detector_test)
    add_test(NAME stationary_ab_test COMMAND stationary_ab --test)
    add_executable(gimbal_closed_loop_test tests/gimbal_closed_loop_test.cpp)
    target_link_libraries(gimbal_closed_loop_test PRIVATE gimbal_mpc)
    add_test(NAME gimbal_closed_loop_test COMMAND gimbal_closed_loop_test)
    add_test(NAME gimbal_motion_demo_test COMMAND gimbal_motion_demo --test)
    add_executable(gimbal_mpc_test tests/gimbal_mpc_test.cpp)
    target_link_libraries(gimbal_mpc_test PRIVATE gimbal_mpc)
    add_test(NAME gimbal_mpc_test COMMAND gimbal_mpc_test)
    add_executable(gimbal_ipc_test tests/gimbal_ipc_test.cpp src/simulator_frame_reader.cpp)
    target_link_libraries(gimbal_ipc_test PRIVATE gimbal_mpc opencv_imgproc)
    add_test(NAME gimbal_ipc_test COMMAND gimbal_ipc_test)
    add_test(NAME xyz_motion_demo_test COMMAND xyz_motion_demo --test)
    add_executable(xyz_mpc_test tests/xyz_mpc_test.cpp)
    target_link_libraries(xyz_mpc_test PRIVATE xyz_simulation)
    add_test(NAME xyz_mpc_test COMMAND xyz_mpc_test)
    add_test(NAME xy_motion_demo_test COMMAND xy_motion_demo --test)
    add_executable(xy_mpc_test tests/xy_mpc_test.cpp)
    target_link_libraries(xy_mpc_test PRIVATE xy_simulation)
    add_test(NAME xy_mpc_test COMMAND xy_mpc_test)
endif()
