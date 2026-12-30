#include "app_config.hpp"
#include "observation_pipeline.hpp"

#include <utility>

namespace ekf {
namespace {

ObservationPipelineConfig observation_config(const AppConfig& app) {
    const auto pitch = [](const TrackerConfig& model) -> std::optional<double> {
        if (model.slots.empty()) return std::nullopt;
        return model.slots.front().mount_pitch;
    };
    return {app.detector.light_bar, app.classifier, app.fallback_target_class,
            pitch(app.tracker), app.outpost_tracker ? pitch(*app.outpost_tracker) : std::nullopt,
            app.pnp, app.gimbal.timeout_seconds, app.camera};
}

}  // namespace

ObservationPipeline::ObservationPipeline(const AppConfig& app)
    : ObservationPipeline(observation_config(app)) {}

ObservationPipeline::ObservationPipeline(const AppConfig& app, ArmorClassifier::ClassifyFn classifier)
    : ObservationPipeline(observation_config(app), std::move(classifier)) {}

}  // namespace ekf
