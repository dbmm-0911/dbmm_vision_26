#include "matching.hpp"
#include "detector.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace tradition {
namespace {
constexpr float minLengthRatio = 0.70f;

bool compatibleLengths(const Light& a, const Light& b) {
    return std::min(a.length, b.length) >= minLengthRatio * std::max(a.length, b.length);
}

void buildColorMask(const cv::Mat& hsv, Color color, int vMin, cv::Mat& out) {
    if (color == Color::Blue) {
        cv::inRange(hsv, cv::Scalar(82, 45, vMin), cv::Scalar(125, 255, 255), out);
        return;
    }
    // Red wraps around hue 0 / 179; strictly honor vMin as the brightness floor.
    cv::Mat low, high;
    cv::inRange(hsv, cv::Scalar(0, 45, vMin), cv::Scalar(22, 255, 255), low);
    cv::inRange(hsv, cv::Scalar(162, 45, vMin), cv::Scalar(179, 255, 255), high);
    cv::bitwise_or(low, high, out);
}

// Fit axis and endpoints on original un-dilated foreground pixels inside the
// contour bounding box so morphological closing/dilation cannot inflate PnP corners.
bool refineBarFromRaw(const cv::Mat& rawFg, const cv::Rect& roi,
                      cv::Point2f& center, cv::Point2f& top, cv::Point2f& bottom,
                      float& length, float& width, float& tilt) {
    std::vector<cv::Point2f> pts;
    const cv::Mat patch = rawFg(roi);
    pts.reserve(static_cast<std::size_t>(cv::countNonZero(patch)));
    for (int y = 0; y < patch.rows; ++y) {
        const auto* row = patch.ptr<uchar>(y);
        for (int x = 0; x < patch.cols; ++x) {
            if (row[x]) pts.emplace_back(static_cast<float>(roi.x + x), static_cast<float>(roi.y + y));
        }
    }
    if (pts.size() < 5) return false;
    const cv::PCA pca(cv::Mat(pts).reshape(1), cv::Mat(), cv::PCA::DATA_AS_ROW);
    cv::Point2f axis(pca.eigenvectors.at<float>(0, 0), pca.eigenvectors.at<float>(0, 1));
    if (axis.y < 0.0f) axis = -axis;
    const cv::Point2f normal(axis.y, -axis.x);
    const cv::Point2f mean(pca.mean.at<float>(0, 0), pca.mean.at<float>(0, 1));
    float lo = 1e9f, hi = -1e9f, nlo = 1e9f, nhi = -1e9f;
    for (const auto& p : pts) {
        const cv::Point2f d = p - mean;
        const float along = d.dot(axis);
        const float across = d.dot(normal);
        lo = std::min(lo, along);
        hi = std::max(hi, along);
        nlo = std::min(nlo, across);
        nhi = std::max(nhi, across);
    }
    const float rawLen = hi - lo;
    const float rawWidth = std::max(1.0f, nhi - nlo + 1.0f);
    if (rawLen < 1.0f) return false;
    center = mean + axis * (0.5f * (lo + hi));
    top = mean + axis * lo;
    bottom = mean + axis * hi;
    length = rawLen;
    width = rawWidth;
    tilt = static_cast<float>(std::atan2(-axis.x, axis.y) * 180.0 / CV_PI);
    return true;
}

std::vector<Light> extractSingleColor(const cv::Mat& frame, Color color, const Config& cfg,
                                      cv::Mat& mask, bool side = false, cv::Mat* rawColor = nullptr) {
    cv::Mat hsv, colorMask, white, rawFg;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    const int vMin = side ? cfg.side_min_value : cfg.min_value;
    buildColorMask(hsv, color, vMin, colorMask);
    // Retain clipped white cores, then check target color coverage per light.
    cv::inRange(hsv, cv::Scalar(0, 0, 230), cv::Scalar(179, 50, 255), white);
    if (rawColor) *rawColor = colorMask;
    cv::bitwise_or(colorMask, white, rawFg);
    rawFg.copyTo(mask);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {3, 5}));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {1, 5}));
    cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, {3, 1}));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<Light> lights;
    const int colorCode = (color == Color::Red) ? 1 : 2;
    for (const auto& contour : contours) {
        auto box = cv::minAreaRect(contour);
        float length = std::max(box.size.width, box.size.height);
        float width = std::min(box.size.width, box.size.height);
        if (length < cfg.min_length || width < 0.5f || length / width < 1.42f || length / width > 45 ||
            cv::contourArea(contour) < 0.35f * length * width) continue;
        float tilt = box.angle - (box.size.width > box.size.height ? 90.f : 0.f);
        tilt = std::remainder(tilt, 180.f);
        if (std::abs(tilt) > 30) continue;
        const cv::Rect rect = cv::boundingRect(contour);
        if (cv::countNonZero(colorMask(rect)) < 0.18f * length * width) continue;

        float rad = tilt * static_cast<float>(CV_PI) / 180.f;
        cv::Point2f axis(-std::sin(rad), std::cos(rad));
        auto half = axis * (length / 2.f);
        cv::Point2f center = box.center, top = box.center - half, bottom = box.center + half;
        // Refine endpoints from original un-dilated pixels while keeping morphology-only fallback
        // safe if raw pixels are slightly clipped.
        cv::Point2f pcaCenter, pcaTop, pcaBottom;
        float pcaLen = 0.f, pcaWidth = 0.f, pcaTilt = 0.f;
        if (refineBarFromRaw(rawFg, rect, pcaCenter, pcaTop, pcaBottom, pcaLen, pcaWidth, pcaTilt) &&
            pcaLen >= cfg.min_length * 0.85f && std::abs(pcaTilt) <= 32.f) {
            center = pcaCenter;
            top = pcaTop;
            bottom = pcaBottom;
            length = pcaLen;
            width = std::min(width, pcaWidth);
            tilt = pcaTilt;
        }
        lights.push_back({center, top, bottom, length, width, tilt, colorCode});
    }
    std::sort(lights.begin(), lights.end(), [](const Light& a, const Light& b) {
        return a.center.x < b.center.x;
    });
    return lights;
}

struct Candidate {
    Light left, right;
    cv::Rect roi;
    cv::Mat mask;
};

struct Graph {
    std::vector<Light> nodes;
    std::vector<detail::Edge> edges;
    std::vector<Candidate> candidates;
};

bool blocked(const Light& a, const Light& b, const std::vector<Light>& bars, bool side) {
    float height = side ? std::max(a.length, b.length) : (a.length + b.length) / 2;
    float margin = side ? 0.1f : 0.f;
    for (const auto& mid : bars) {
        float t = (mid.center.x - a.center.x) / (b.center.x - a.center.x);
        if (t <= margin || t >= 1 - margin) continue;
        float y = a.center.y + t * (b.center.y - a.center.y);
        if (mid.length >= height / 2 && std::abs(mid.center.y - y) < height / 2)
            return true;
    }
    return false;
}

// A foreshortened light can be continuous even when its length ratio
// falls just below the normal threshold. Inspect only original target-color pixels:
// neither morphology nor a lower side-search threshold counts as evidence.
bool clearShortLight(const Light& a, const Light& b, float aspect, float angle,
                     const cv::Mat& rawColor) {
    const auto& shorter = a.length < b.length ? a : b;
    float longer = std::max(a.length, b.length);
    if (shorter.length < 27 || shorter.length / longer < 0.60f ||
        shorter.width > 0.20f * shorter.length || aspect < 1.5f || aspect > 2.2f ||
        angle > 11 || std::abs(a.tilt - b.tilt) > 5) return false;

    int samples = cvRound(shorter.length) + 1;
    int hits = 0, gap = 0;
    for (int i = 0; i < samples; ++i) {
        cv::Point p = shorter.top + (shorter.bottom - shorter.top) * (float(i) / (samples - 1));
        if (p.y < 0 || p.y >= rawColor.rows || p.x < 1 || p.x >= rawColor.cols - 1)
            return false;
        const auto* row = rawColor.ptr<uchar>(p.y);
        if (row[p.x - 1] || row[p.x] || row[p.x + 1]) {
            ++hits;
            gap = 0;
        } else if (++gap > 2) {
            return false;
        }
    }
    return hits >= 0.85f * samples;
}

void propose(Graph& graph, const std::vector<Light>& bars, size_t u, size_t v,
             Candidate candidate, const cv::Mat& rawColor = {}) {
    bool side = !candidate.mask.empty();
    const auto& a = candidate.left;
    const auto& b = candidate.right;
    if (a.color != b.color) return;
    auto delta = b.center - a.center;
    float aspect = 2 * delta.x / (a.length + b.length);
    if (aspect < 1.25f || aspect > 2.95f) return;
    float mismatch = 1 - std::min(a.length, b.length) / std::max(a.length, b.length);
    float parallel = std::abs(a.tilt - b.tilt) / 16;
    float angle = std::abs(std::atan2(delta.y, delta.x)) * 180 / static_cast<float>(CV_PI);
    float slope = angle / (side ? 19 : 14);
    if (parallel > 1 || slope > 1) return;
    if (!compatibleLengths(a, b) &&
        (side || !clearShortLight(a, b, aspect, angle, rawColor))) return;
    if (blocked(a, b, bars, side)) return;
    float cost = std::abs(aspect - 2.4f) / 2.4f + mismatch + 0.5f * (parallel + slope);
    graph.edges.push_back({u, v, cost});
    graph.candidates.push_back(std::move(candidate));
}

// A refinement of an existing contour must consume the same matching vertex.
size_t identity(Graph& graph, const Light& light, float h) {
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        auto offset = graph.nodes[i].center - light.center;
        if (std::abs(offset.x) < 0.15f * h && std::abs(offset.y) < 0.4f * h) return i;
    }
    graph.nodes.push_back(light);
    return graph.nodes.size() - 1;
}

void proposeSides(Graph& graph, const cv::Mat& frame, Color color, const Config& cfg,
                  const std::vector<Light>& bars) {
    const size_t regular = graph.edges.size();
    for (size_t i = 0; i < bars.size(); ++i) {
        const auto& anchor = bars[i];
        float h = anchor.length;
        for (int direction : {-1, 1}) {
            // Do not search into the inter-plate gap towards a regular pair.
            bool inward = false;
            for (size_t k = 0; k < regular; ++k) {
                auto e = graph.edges[k];
                if (e.u == i || e.v == i) continue;
                auto gap = bars[direction < 0 ? e.v : e.u].center - anchor.center;
                float dx = direction * gap.x / h;
                if (dx > 3 && dx < 5.5f && std::abs(gap.y) < 2 * h) inward = true;
            }
            if (inward) continue;
            int x = cvRound(anchor.center.x + (direction < 0 ? -2.55f : 0.65f) * h);
            cv::Rect roi(x, cvRound(anchor.center.y - h), cvRound(1.9f * h), cvRound(2 * h));
            roi &= cv::Rect(0, 0, frame.cols, frame.rows);
            if (roi.empty()) continue;
            cv::Mat local;
            auto faint = extractSingleColor(frame(roi), color, cfg, local, true);
            faint.erase(std::remove_if(faint.begin(), faint.end(), [&](const Light& bar) {
                float distance = std::abs(bar.center.x + roi.x - anchor.center.x) / h;
                return distance < 1.15f || distance > 2.05f || bar.width > 0.22f * h ||
                       bar.length > 1.1f * h;
            }), faint.end());
            if (faint.size() != 1) continue;
            Light outer = faint.front();
            cv::Point2f offset(roi.tl());
            outer.center += offset;
            outer.top += offset;
            outer.bottom += offset;
            size_t j = identity(graph, outer, h);
            // A lower threshold must not rescue a rejected length ratio.
            if (j < bars.size() && !compatibleLengths(anchor, bars[j])) continue;
            size_t u = direction < 0 ? j : i, v = direction < 0 ? i : j;
            // Keep the original endpoints when the regular edge already exists.
            bool duplicate = false;
            for (size_t k = 0; k < regular; ++k)
                if (graph.edges[k].u == u && graph.edges[k].v == v) duplicate = true;
            if (duplicate) continue;
            propose(graph, bars, u, v, {u == i ? anchor : outer, v == i ? anchor : outer, roi, local});
        }
    }
}

void detectColor(const cv::Mat& bgr, Color color, const Config& cfg,
                 std::vector<Armor>& result, std::vector<Light>* allLights, cv::Mat* combinedMask) {
    cv::Mat binary, rawColor;
    auto bars = extractSingleColor(bgr, color, cfg, binary, false, &rawColor);
    Graph graph{bars, {}, {}};
    for (size_t i = 0; i < bars.size(); ++i)
        for (size_t j = i + 1; j < bars.size(); ++j)
            propose(graph, bars, i, j, {bars[i], bars[j], {}, {}}, rawColor);
    proposeSides(graph, bgr, color, cfg, bars);
    const size_t originalCount = bars.size();
    const int colorCode = (color == Color::Red) ? 1 : 2;
    for (auto id : detail::optimalMatching(graph.nodes.size(), graph.edges)) {
        const auto& edge = graph.edges[id];
        const auto& c = graph.candidates[id];
        result.push_back({{c.left.top, c.left.bottom, c.right.bottom, c.right.top}, edge.cost, colorCode});
        if (c.mask.empty()) continue;
        if (combinedMask) cv::bitwise_or(binary(c.roi), c.mask, binary(c.roi));
        if (allLights) {
            for (auto index : {edge.u, edge.v}) {
                const auto& bar = index == edge.u ? c.left : c.right;
                if (index >= originalCount) bars.push_back(bar);
                else bars[index] = bar;
            }
        }
    }
    if (combinedMask) {
        if (combinedMask->empty()) *combinedMask = binary;
        else cv::bitwise_or(*combinedMask, binary, *combinedMask);
    }
    if (allLights) {
        allLights->insert(allLights->end(), bars.begin(), bars.end());
    }
}
} // namespace

std::vector<Armor> detect(const cv::Mat& bgr, const Config& config,
                          std::vector<Light>* lights, cv::Mat* mask) {
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3);
    std::vector<Armor> result;
    std::vector<Light> collectedLights;
    cv::Mat combinedMask;
    auto* lightOut = lights ? &collectedLights : nullptr;
    auto* maskOut = mask ? &combinedMask : nullptr;

    if (config.target_color == Color::Any) {
        detectColor(bgr, Color::Red, config, result, lightOut, maskOut);
        detectColor(bgr, Color::Blue, config, result, lightOut, maskOut);
    } else {
        detectColor(bgr, config.target_color, config, result, lightOut, maskOut);
    }

    std::sort(result.begin(), result.end(), [](const Armor& a, const Armor& b) {
        return a.cost < b.cost;
    });
    if (mask) *mask = combinedMask;
    if (lights) {
        std::sort(collectedLights.begin(), collectedLights.end(), [](const Light& a, const Light& b) {
            return a.center.x < b.center.x;
        });
        *lights = std::move(collectedLights);
    }
    return result;
}
} // namespace tradition
