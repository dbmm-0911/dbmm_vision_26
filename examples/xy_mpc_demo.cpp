#include "xy_simulation.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>

int main(int argc, char** argv) {
    ekf::XYSimulation simulation;
    std::uint64_t ns;
    double x, y;
    while (std::cin >> ns >> x >> y) simulation.record(ns,{x,y});
    if (simulation.history().empty() || !std::cin.eof()) {
        std::cerr << "Expected whitespace-separated timestamp_ns x_m y_m rows on stdin\n";
        return 1;
    }
    std::cout << "time,x,y,ref_x,ref_y,error_m\n";
    for (const auto& s : simulation.history())
        std::cout << s.time << ',' << s.position[0] << ',' << s.position[1] << ','
                  << s.reference[0] << ',' << s.reference[1] << ',' << s.error << '\n';
    if (argc == 2 && !cv::imwrite(argv[1], simulation.panel())) return 1;
}
