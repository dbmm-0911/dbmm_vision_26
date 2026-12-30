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

// Fast integer-only BGR threshold equivalent to OpenCV BGR2HSV + inRange for
// Blue (H∈[82,125], S≥45, V≥vMin), Red (H∈[0,22]∪[162,179], S≥45, V≥vMin),
// and clipped white cores (V≥230, S≤50). Skips ~99% dark pixels without division.
inline bool isTargetColorPixel(int b, int g, int r, int vmax, int delta, Color color) {
    if (delta == 0 || delta * 255 < 45 * vmax) return false;
    if (color == Color::Blue) {
        if (vmax == b) return 30 * (r - g) <= 5 * delta;
        if (vmax == g) return 30 * (b - r) >= 22 * delta;
        return false;
    }
    // Color::Red
    if (vmax != r) return false;
    if (g >= b) return 30 * (g - b) <= 22 * delta;
    return 30 * (b - g) <= 18 * delta;
}

inline bool isWhiteCorePixel(int vmax, int delta) {
    return vmax >= 230 && delta * 255 <= 50 * vmax;
}

void buildFastMasks(const cv::Mat& bgr, Color color, int vMin,
                    cv::Mat& colorMask, cv::Mat& rawFg, cv::Mat& whiteMask,
                    cv::Mat* coarseFg = nullptr) {
    const int rows = bgr.rows;
    const int cols = bgr.cols;
    colorMask.create(rows, cols, CV_8UC1);
    rawFg.create(rows, cols, CV_8UC1);
    whiteMask.create(rows, cols, CV_8UC1);
    if (coarseFg) {
        coarseFg->create((rows + 1) / 2, (cols + 1) / 2, CV_8UC1);
        coarseFg->setTo(0);
    }
    const int thresh = std::min(vMin, 230);
    for (int y = 0; y < rows; ++y) {
        const auto* src = bgr.ptr<uchar>(y);
        auto* cm = colorMask.ptr<uchar>(y);
        auto* fg = rawFg.ptr<uchar>(y);
        auto* wm = whiteMask.ptr<uchar>(y);
        uchar* cf = coarseFg ? coarseFg->ptr<uchar>(y >> 1) : nullptr;
        for (int x = 0; x < cols; ++x) {
            const int b = src[0], g = src[1], r = src[2];
            src += 3;
            const int vmax = std::max(b, std::max(g, r));
            if (vmax < thresh) {
                cm[x] = 0;
                fg[x] = 0;
                wm[x] = 0;
                continue;
            }
            const int vmin = std::min(b, std::min(g, r));
            const int delta = vmax - vmin;
            const bool is_color = (vmax >= vMin) && isTargetColorPixel(b, g, r, vmax, delta, color);
            const bool is_white = isWhiteCorePixel(vmax, delta);
            cm[x] = is_color ? 255 : 0;
            wm[x] = is_white ? 255 : 0;
            if (is_color || is_white) {
                fg[x] = 255;
                if (cf) cf[x >> 1] = 255;
            } else {
                fg[x] = 0;
            }
        }
    }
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
                                      cv::Mat& mask, bool side = false, cv::Mat* rawColor = nullptr,
                                      bool needFullMask = true) {
    cv::Mat colorMask, rawFg, whiteMask, coarseFg;
    const int vMin = side ? cfg.side_min_value : cfg.min_value;
    const bool useCoarse = !side && !needFullMask && frame.cols >= 800 && frame.rows >= 600;
    buildFastMasks(frame, color, vMin, colorMask, rawFg, whiteMask, useCoarse ? &coarseFg : nullptr);
    if (rawColor) *rawColor = colorMask;

    const float scale = useCoarse ? 2.0f : 1.0f;
    cv::Mat work;
    if (useCoarse) {
        work = coarseFg;
        cv::morphologyEx(work, work, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
        cv::morphologyEx(work, work, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {1, 3}));
        cv::dilate(work, work, cv::getStructuringElement(cv::MORPH_RECT, {2, 1}));
    } else {
        rawFg.copyTo(mask);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {3, 5}));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {1, 5}));
        cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, {3, 1}));
        work = mask;
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(work, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<Light> lights;
    const int colorCode = (color == Color::Red) ? 1 : 2;
    const cv::Rect fullBounds(0, 0, frame.cols, frame.rows);
    for (const auto& contour : contours) {
        auto box = cv::minAreaRect(contour);
        float length = std::max(box.size.width, box.size.height) * scale;
        float width = std::min(box.size.width, box.size.height) * scale;
        if (length < cfg.min_length * (useCoarse ? 0.80f : 1.0f) || width < 0.5f ||
            length / width < 0.90f || length / width > 45 ||
            cv::contourArea(contour) * (scale * scale) < 0.35f * length * width) continue;
        float tilt = box.angle - (box.size.width > box.size.height ? 90.f : 0.f);
        tilt = std::remainder(tilt, 180.f);
        const bool bloomedBox = (length / width < (useCoarse ? 1.15f : 1.42f));
        if (!bloomedBox && std::abs(tilt) > 30) continue;

        cv::Rect rect = cv::boundingRect(contour);
        if (useCoarse) {
            rect = cv::Rect(rect.x * 2 - 2, rect.y * 2 - 2, rect.width * 2 + 4, rect.height * 2 + 4) & fullBounds;
            if (rect.empty()) continue;
        }

        float rad = tilt * static_cast<float>(CV_PI) / 180.f;
        cv::Point2f axis(-std::sin(rad), std::cos(rad));
        cv::Point2f center = box.center * scale;
        auto half = axis * (length / 2.f);
        cv::Point2f top = center - half, bottom = center + half;

        // Refine endpoints from original full-resolution un-dilated pixels.
        // If a bright LED bloomed horizontally into a wide halo, fall back to
        // its saturated white core (still gated by surrounding colorMask below).
        cv::Point2f pcaCenter, pcaTop, pcaBottom;
        float pcaLen = 0.f, pcaWidth = 0.f, pcaTilt = 0.f;
        bool pcaOk = refineBarFromRaw(rawFg, rect, pcaCenter, pcaTop, pcaBottom,
                                      pcaLen, pcaWidth, pcaTilt);
        const bool rawBloomed = !pcaOk || pcaWidth < 0.5f || (pcaLen / pcaWidth < 2.2f);
        if (rawBloomed) {
            cv::Point2f cCenter, cTop, cBottom;
            float cLen = 0.f, cWidth = 0.f, cTilt = 0.f;
            if (refineBarFromRaw(whiteMask, rect, cCenter, cTop, cBottom, cLen, cWidth, cTilt) &&
                cLen >= cfg.min_length * 0.85f && cWidth >= 0.5f &&
                cLen / cWidth >= 1.6f && cLen / cWidth <= 45.f && std::abs(cTilt) <= 30.f) {
                pcaOk = true;
                pcaCenter = cCenter;
                pcaTop = cTop;
                pcaBottom = cBottom;
                pcaLen = cLen;
                pcaWidth = cWidth;
                pcaTilt = cTilt;
            }
        }
        if (useCoarse || bloomedBox) {
            if (!pcaOk || pcaLen < cfg.min_length || pcaWidth < 0.5f ||
                pcaLen / pcaWidth < 1.42f || pcaLen / pcaWidth > 45 || std::abs(pcaTilt) > 30.f) {
                continue;
            }
            center = pcaCenter;
            top = pcaTop;
            bottom = pcaBottom;
            length = pcaLen;
            width = pcaWidth;
            tilt = pcaTilt;
        } else if (pcaOk && pcaLen >= cfg.min_length * 0.85f && std::abs(pcaTilt) <= 32.f) {
            center = pcaCenter;
            top = pcaTop;
            bottom = pcaBottom;
            length = pcaLen;
            width = std::min(width, pcaWidth);
            tilt = pcaTilt;
        }
        if (cv::countNonZero(colorMask(rect)) < 0.18f * length * width) continue;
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
    if (aspect < 1.18f || aspect > 2.95f) return;
    float mismatch = 1 - std::min(a.length, b.length) / std::max(a.length, b.length);
    float parallel = std::abs(a.tilt - b.tilt) / 16;
    float angle = std::abs(std::atan2(delta.y, delta.x)) * 180 / static_cast<float>(CV_PI);
    float slope = angle / (side ? 20 : 18);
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
    auto bars = extractSingleColor(bgr, color, cfg, binary, false, &rawColor, combinedMask != nullptr);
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
