cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(hi229 LANGUAGES CXX)
    include(CTest)
endif()

find_package(Threads REQUIRED)
add_library(hi229_serial serial_port.cpp yuntai_pose_receive.cpp yuntai_pose_send.cpp)
target_compile_features(hi229_serial PUBLIC cxx_std_20)
target_include_directories(hi229_serial PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hi229_serial PUBLIC Threads::Threads)

add_executable(yuntai_pose_receive yuntai_pose_receive_main.cpp)
target_link_libraries(yuntai_pose_receive PRIVATE hi229_serial)

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui PATHS /usr/lib/x86_64-linux-gnu/cmake/opencv4 NO_DEFAULT_PATH)
add_executable(yuntai_pose_plot yuntai_pose_plot.cpp)
target_link_libraries(yuntai_pose_plot PRIVATE hi229_serial ${OpenCV_LIBS})
target_include_directories(yuntai_pose_plot PRIVATE ${OpenCV_INCLUDE_DIRS})

add_executable(yuntai_pose_send yuntai_pose_send_main.cpp)
target_link_libraries(yuntai_pose_send PRIVATE hi229_serial)


if(BUILD_TESTING)
    add_executable(hi229_serial_test ../tests/hi229_serial_test.cpp)
    target_link_libraries(hi229_serial_test PRIVATE hi229_serial)
    add_test(NAME hi229_serial_test COMMAND hi229_serial_test)
    set_tests_properties(hi229_serial_test PROPERTIES TIMEOUT 10)

    add_executable(yuntai_pose_send_test ../tests/yuntai_pose_send_test.cpp)
    target_link_libraries(yuntai_pose_send_test PRIVATE hi229_serial util)
    add_test(NAME yuntai_pose_send_test COMMAND yuntai_pose_send_test)
    set_tests_properties(yuntai_pose_send_test PROPERTIES TIMEOUT 10)
endif()
