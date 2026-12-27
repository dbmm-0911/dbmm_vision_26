#include "matching.hpp"
#include "detector.hpp"
#include <opencv2/imgproc.hpp>

int main() {
    cv::Mat frame = cv::Mat::zeros(240, 480, CV_8UC3);
    auto bar = [&](int x, int y) {
        cv::line(frame, {x-2,y-20}, {x+2,y+20}, {255,180,0}, 5);
    };
    bar(120, 70);
    bar(310, 70);
    // Only the two inner lights are visible.
    CV_Assert(tradition::detect(frame).empty());
    bar(30, 70);
    bar(400, 70);
    // A third plate on another row overlaps the first in x.
    bar(60, 180);
    bar(160, 180);
    auto armors = tradition::detect(frame);
    CV_Assert(armors.size() == 3);
    for (const auto& armor : armors) {
        const auto& p = armor.corners;
        CV_Assert(p[0].y < p[1].y && p[3].y < p[2].y);
        CV_Assert(p[0].x < p[1].x && p[3].x < p[2].x);
        CV_Assert(p[3].x - p[0].x >= 89 && p[3].x - p[0].x <= 101);
    }
    frame.setTo(0);
    bar(30, 70);
    bar(80, 70);
    bar(130, 70);
    CV_Assert(tradition::detect(frame).empty());

    // The second plate has only a faint, foreshortened outer light.
    frame.setTo(0);
    bar(40, 80);
    bar(130, 80);
    bar(320, 80);
    CV_Assert(tradition::detect(frame).size() == 1);
    cv::line(frame, {386, 63}, {386, 97}, {95, 65, 0}, 1);
    for (int direction : {1, -1}) {
        if (direction < 0) cv::flip(frame, frame, 1);
        std::vector<tradition::Light> lights;
        cv::Mat mask;
        auto recovered = tradition::detect(frame, &lights, &mask);
        CV_Assert(recovered.size() == 2 && lights.size() == 4);
        CV_Assert(mask.at<uchar>(80, direction > 0 ? 386 : 93));
        for (const auto& a : recovered) {
            float span = a.corners[3].x - a.corners[0].x;
            CV_Assert(span > 60 && span < 100);
        }
    }
    // A weak bar inside the gap must never form a second plate.
    frame.setTo(0);
    bar(40, 80);
    bar(130, 80);
    bar(320, 80);
    cv::line(frame, {254, 63}, {254, 97}, {95, 65, 0}, 1);
    CV_Assert(tradition::detect(frame).size() == 1);

    // B-C has the best individual cost; A-B and C-D cover all four lights.
    frame.setTo(0);
    for (int x : {40, 115, 225, 300}) bar(x, 80);
    auto both = tradition::detect(frame);
    CV_Assert(both.size() == 2);
    for (const auto& a : both)
        CV_Assert(std::abs(a.corners[3].x - a.corners[0].x - 75) < 1);

    // Two side plates, no regular edge, then one and two regular plates above.
    frame.setTo(0);
    bar(120, 180);
    bar(310, 180);
    for (int x : {54, 376})
        cv::line(frame, {x, 163}, {x, 197}, {95, 65, 0}, 1);
    for (int n = 0; n <= 2; ++n) {
        if (n > 0) {
            bar(40 + (n-1)*230, 50);
            bar(130 + (n-1)*230, 50);
        }
        std::vector<tradition::Light> found;
        auto plates = tradition::detect(frame, &found);
        CV_Assert(plates.size() == size_t(n + 2) && found.size() == plates.size()*2);
        for (const auto& a : plates)
            CV_Assert(a.corners[3].x - a.corners[0].x < 100);
    }

    // Reject dim fragments and bright but truncated outer bars.
    frame.setTo(0);
    bar(40, 80);
    bar(130, 80);
    bar(320, 80);
    frame(cv::Rect(385, 70, 2, 20)).setTo(cv::Scalar(32, 28, 28));
    frame(cv::Rect(385, 76, 2, 8)).setTo(cv::Scalar(57, 28, 25));
    CV_Assert(tradition::detect(frame).size() == 1);
    cv::line(frame, {386, 68}, {386, 92}, {255, 180, 0}, 1);
    CV_Assert(tradition::detect(frame).size() == 1);

    // Lowering V would otherwise extend the short contour from 24 to 36 px.
    cv::line(frame, {386, 62}, {386, 98}, {95, 65, 0}, 1);
    cv::line(frame, {386, 68}, {386, 92}, {255, 180, 0}, 1);
    CV_Assert(tradition::detect(frame).size() == 1);

    // A continuous 27/45 pair passes at the boundary. A three-row gap
    // closed by morphology must not count as continuous raw evidence.
    frame.setTo(0);
    cv::line(frame, {100, 60}, {100, 105}, {255, 180, 0}, 1);
    cv::line(frame, {172, 69}, {172, 96}, {255, 180, 0}, 1);
    CV_Assert(tradition::detect(frame).size() == 1);
    frame(cv::Rect(172, 80, 1, 3)).setTo(0);
    CV_Assert(tradition::detect(frame).empty());
    cv::line(frame, {172, 69}, {172, 96}, {95, 65, 0}, 1);
    CV_Assert(tradition::detect(frame).empty());
    frame.setTo(0);
    cv::line(frame, {100, 60}, {100, 105}, {255, 180, 0}, 1);
    cv::line(frame, {205, 69}, {205, 96}, {255, 180, 0}, 1);
    CV_Assert(tradition::detect(frame).empty());

    // For equal cardinality, 2+2 beats 1+9 even though 1 is the cheapest edge.
    using tradition::detail::optimalMatching;
    auto ids = optimalMatching(4, {{0,1,1}, {2,3,9}, {0,2,2}, {1,3,2}});
    std::sort(ids.begin(), ids.end());
    CV_Assert(ids == std::vector<size_t>({2, 3}));
}
