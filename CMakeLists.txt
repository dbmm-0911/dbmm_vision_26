cmake_minimum_required(VERSION 3.16)

project(EKF LANGUAGES CXX)

# The periodic reference/optimization path needs optimized code to meet its age gate.
# Explicit Debug and multi-config generator selections remain available.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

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

add_library(armor_decode src/armor_pose_decode.cpp)
target_include_directories(armor_decode PUBLIC ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(armor_decode PUBLIC opencv_core opencv_dnn)

add_executable(EKF
    src/app_config.cpp
    src/frame_recording.cpp
    src/control_scheduler.cpp
    src/armor_pose_detector.cpp
    src/light_bar_refinement.cpp src/light_bar_detection.cpp
    src/main.cpp
    src/model_view.cpp
    src/observation_frame.cpp
    src/plate_association.cpp
    src/pnp_solver.cpp
    src/robot_tracker.cpp
    src/simulator_frame_reader.cpp
)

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

add_executable(p0_replay
    tools/p0_replay.cpp src/app_config.cpp src/armor_pose_detector.cpp
    src/light_bar_refinement.cpp src/light_bar_detection.cpp src/pnp_solver.cpp src/observation_frame.cpp
    src/robot_tracker.cpp src/plate_association.cpp src/frame_recording.cpp)
target_include_directories(p0_replay PRIVATE ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(p0_replay PRIVATE Eigen3::Eigen ${OpenCV_LIBS} Threads::Threads)

if(EKF_WITH_OPENVINO)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)
    target_link_libraries(EKF PRIVATE openvino::runtime)
    target_compile_definitions(EKF PRIVATE EKF_WITH_OPENVINO)
    target_link_libraries(p0_replay PRIVATE openvino::runtime)
    target_compile_definitions(p0_replay PRIVATE EKF_WITH_OPENVINO)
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
    target_include_directories(p0_replay SYSTEM PRIVATE "${TENSORRT_RTX_INCLUDE_DIR}")
    target_link_libraries(p0_replay PRIVATE CUDA::cudart "${TENSORRT_RTX_LIBRARY}")
    target_compile_definitions(p0_replay PRIVATE EKF_WITH_TENSORRT_RTX)
endif()

add_library(xyz_mpc src/xyz_mpc.cpp)
target_include_directories(xyz_mpc PUBLIC ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(xyz_mpc PUBLIC Eigen3::Eigen opencv_core)

add_library(gimbal_mpc src/gimbal_mpc.cpp src/gimbal_view.cpp src/aim_reference.cpp src/actuator_mpc.cpp src/gimbal_kinematics.cpp src/fire_control.cpp)
target_link_libraries(gimbal_mpc PUBLIC xyz_mpc opencv_imgproc)
target_link_libraries(EKF PRIVATE gimbal_mpc armor_decode)
target_link_libraries(p0_replay PRIVATE gimbal_mpc armor_decode)

add_executable(vision_probe tools/vision_probe.cpp src/armor_pose_detector.cpp src/app_config.cpp
    src/robot_tracker.cpp src/light_bar_refinement.cpp src/light_bar_detection.cpp src/pnp_solver.cpp)
target_link_libraries(vision_probe PRIVATE armor_decode gimbal_mpc opencv_calib3d opencv_imgcodecs)

add_executable(ekf_truth_replay tools/ekf_truth_replay.cpp src/app_config.cpp src/robot_tracker.cpp)
target_link_libraries(ekf_truth_replay PRIVATE gimbal_mpc opencv_calib3d)

add_executable(tracking_replay tools/tracking_replay.cpp src/app_config.cpp
    src/pnp_solver.cpp src/observation_frame.cpp src/robot_tracker.cpp src/plate_association.cpp)
target_link_libraries(tracking_replay PRIVATE gimbal_mpc opencv_calib3d)

add_executable(gimbal_live_validate tools/gimbal_live_validate.cpp src/app_config.cpp src/control_scheduler.cpp
    src/observation_frame.cpp src/robot_tracker.cpp src/simulator_frame_reader.cpp)
target_link_libraries(gimbal_live_validate PRIVATE gimbal_mpc Threads::Threads opencv_calib3d)

add_executable(gimbal_motion_demo examples/gimbal_motion_demo.cpp)
target_link_libraries(gimbal_motion_demo PRIVATE gimbal_mpc opencv_highgui opencv_imgcodecs)

add_library(xyz_simulation src/xyz_simulation.cpp)
target_link_libraries(xyz_simulation PUBLIC xyz_mpc opencv_imgproc)
target_link_libraries(EKF PRIVATE xyz_simulation)

add_executable(xyz_mpc_demo examples/xyz_mpc_demo.cpp)
target_link_libraries(xyz_mpc_demo PRIVATE xyz_simulation opencv_imgcodecs)

add_executable(xyz_motion_demo examples/xyz_motion_demo.cpp)
target_link_libraries(xyz_motion_demo PRIVATE xyz_mpc opencv_highgui opencv_imgproc opencv_imgcodecs)

include(CTest)
if(BUILD_TESTING)
    add_executable(pnp_yaw_test tests/pnp_yaw_test.cpp src/pnp_solver.cpp)
    target_link_libraries(pnp_yaw_test PRIVATE gimbal_mpc opencv_calib3d)
    add_test(NAME pnp_yaw_test COMMAND pnp_yaw_test)
    add_executable(ekf_model_test tests/ekf_model_test.cpp src/app_config.cpp src/robot_tracker.cpp)
    target_link_libraries(ekf_model_test PRIVATE gimbal_mpc opencv_calib3d)
    add_test(NAME ekf_model_test COMMAND ekf_model_test "${PROJECT_SOURCE_DIR}/yaml/ekf_only.yaml")
    add_executable(tracking_handover_test tests/tracking_handover_test.cpp src/app_config.cpp
        src/pnp_solver.cpp src/observation_frame.cpp src/robot_tracker.cpp src/plate_association.cpp)
    target_link_libraries(tracking_handover_test PRIVATE gimbal_mpc opencv_calib3d)
    add_test(NAME tracking_handover_test COMMAND tracking_handover_test "${PROJECT_SOURCE_DIR}/yaml/ekf_sim_fire.yaml")
    add_executable(light_detection_test tests/light_detection_test.cpp src/light_bar_detection.cpp src/light_bar_refinement.cpp src/app_config.cpp src/robot_tracker.cpp)
    target_link_libraries(light_detection_test PRIVATE gimbal_mpc opencv_calib3d opencv_imgcodecs)
    add_test(NAME light_detection_test COMMAND light_detection_test "${PROJECT_SOURCE_DIR}/yaml/ekf.yaml" "${PROJECT_SOURCE_DIR}/tests/fixtures/oblique_strips.png")
    add_executable(fire_kinematics_test tests/fire_kinematics_test.cpp)
    target_link_libraries(fire_kinematics_test PRIVATE gimbal_mpc)
    add_test(NAME fire_kinematics_test COMMAND fire_kinematics_test)
    add_executable(armor_decode_test tests/armor_decode_test.cpp)
    target_link_libraries(armor_decode_test PRIVATE armor_decode)
    add_test(NAME armor_decode_test COMMAND armor_decode_test)
    add_executable(aim_actuator_test tests/aim_actuator_test.cpp src/app_config.cpp src/robot_tracker.cpp)
    target_link_libraries(aim_actuator_test PRIVATE gimbal_mpc opencv_calib3d)
    add_test(NAME aim_actuator_test COMMAND aim_actuator_test "${PROJECT_SOURCE_DIR}/yaml/ekf.yaml")
    add_executable(control_scheduler_test tests/control_scheduler_test.cpp src/control_scheduler.cpp src/app_config.cpp src/robot_tracker.cpp)
    target_include_directories(control_scheduler_test PRIVATE ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(control_scheduler_test PRIVATE gimbal_mpc Threads::Threads opencv_calib3d)
    add_test(NAME control_scheduler_test COMMAND control_scheduler_test "${PROJECT_SOURCE_DIR}/yaml/ekf.yaml")
    add_executable(p0_recording_test tests/p0_recording_test.cpp src/frame_recording.cpp src/pnp_solver.cpp)
    target_include_directories(p0_recording_test PRIVATE ${PROJECT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(p0_recording_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
    add_test(NAME p0_recording_test COMMAND p0_recording_test)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME flat_spin_replay_test COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/flat_spin_replay_test.py"
            $<TARGET_FILE:tracking_replay> "${PROJECT_SOURCE_DIR}/yaml/ekf_only.yaml" "${PROJECT_SOURCE_DIR}/tests/fixtures/flat_spin_corners.jsonl")
        add_test(NAME aim_record_replay_test COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/aim_record_replay_test.py" "${PROJECT_SOURCE_DIR}/tools/validate_aim_records.py")
    endif()
    set(EKF_P0_SIMULATOR_ASSET "${PROJECT_SOURCE_DIR}/../bevy_robomaster_simulator/assets/vehicle.glb" CACHE FILEPATH "GLB for optional P0 asset replay test")
    if(Python3_FOUND AND EXISTS "${EKF_P0_SIMULATOR_ASSET}")
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy" RESULT_VARIABLE P0_NUMPY_STATUS OUTPUT_QUIET ERROR_QUIET)
        if(P0_NUMPY_STATUS EQUAL 0)
            add_test(NAME p0_asset_replay_test COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/p0_replay_test.py"
                "${PROJECT_SOURCE_DIR}/tools/export_p0_fixture.py" "${EKF_P0_SIMULATOR_ASSET}" $<TARGET_FILE:p0_replay> "${PROJECT_SOURCE_DIR}/yaml/ekf.yaml")
        endif()
    endif()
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
endif()
