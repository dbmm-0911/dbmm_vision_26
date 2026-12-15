#include "xyz_simulation.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "Usage: xyz_mpc_demo [panel.png] < centers.txt\n";
        return 1;
    }
    ekf::XYZSimulation simulation;
    std::uint64_t ns;
    double x, y, z;
    const auto invalid_input = [] {
        std::cerr << "Expected whitespace-separated timestamp_ns x_m y_m z_m rows on stdin\n";
        return 1;
    };
    while (std::cin >> ns) {
        if (!(std::cin >> x >> y >> z) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            return invalid_input();
        simulation.record(ns,{{x,y,z},{}});
    }
    if (simulation.history().empty() || !std::cin.eof()) return invalid_input();
    std::cout << "time,x,y,z,ref_x,ref_y,ref_z,error_m\n";
    for (const auto& s : simulation.history())
        std::cout << s.time << ',' << s.platform.position[0] << ',' << s.platform.position[1] << ','
                  << s.platform.position[2] << ',' << s.reference.position[0] << ','
                  << s.reference.position[1] << ',' << s.reference.position[2] << ',' << s.error << '\n';
    if (argc == 2 && !cv::imwrite(argv[1], simulation.panel())) return 1;
}
