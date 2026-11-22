#ifndef VIEWER_HPP
#define VIEWER_HPP

#include "options.hpp"
#include "renderer.hpp"
#include "simulation.hpp"

#include <vector>

// Window configuration for the viewer's renderer.
constexpr const char* window_title = "Fluid Simulation";

// What the panel asks main to do after a frame
enum class ViewerRequest {
    NONE,
    RESTART,                        // Start over from t = 0 with the edited parameters
    RELOAD,                         // Start over from the scenario's default setup
};

// What the control panel edits besides the run choices: what to draw, how many steps a frame takes,
// and the edit flags behind the info box's mode line.
struct ViewerControls {
    ViewMode mode = ViewMode::VELOCITY_MAGNITUDE;
    int substeps_per_frame = 1;
    int arrow_spacing = 24;
    float arrow_scale = 1.0f;
    bool auto_omega = true;

    bool physics_changed = false;   // A physics slider moved since Load Defaults
    bool changed_mid_run = false;   // A physics or solver setting changed since the last restart
};

/**
 * @brief Draws a running simulation and its control panel. Main owns the simulation and steps it; the
 * viewer turns its fields into the buffers the renderer draws, lets the panel edit its settings, and
 * hands restarts back to main. The renderer stays unaware of FluidContext; this class is the only
 * place the two sides meet.
 */
class Viewer {
public:
    // Opens the panel on the given run choices; in the window, benchmark runs use the reference schemes.
    Viewer(Renderer& renderer, const RunConfig& config);

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;

    // Takes over a simulation main has just started, restarted or reloaded.
    void attach(const Simulation& sim);

    // Draws one frame and runs the panel, which may edit the simulation's settings and the run
    // choices. Returns what the panel asks main to do next.
    ViewerRequest frame(Simulation& sim);

    // The run choices for the next start, restart or reload.
    const RunConfig& config() const;

    // Simulation steps per drawn frame.
    int substeps_per_frame() const;

private:
    // Draws the bottom-right overlay with the read-only state of the run: mode, grid, physics,
    // progress, performance and the last pressure solve.
    void draw_info_overlay(const Simulation& sim);

    // Draws the ImGui panel. Returns the restart or reload it asks for.
    ViewerRequest draw_controls(Simulation& sim);

    // Uploads the field the current view mode needs, then draws.
    void present(const Simulation& sim);

    Renderer& renderer;
    RunConfig run_config;
    ViewerControls controls{};
    bool load_view_defaults = true;     // The next attach takes the scenario's visualization defaults

    // Scratch buffers for the views that need derived fields, sized with the grid.
    std::vector<real> velocity_magnitudes;
    std::vector<real> u_centered;
    std::vector<real> v_centered;

    // Float copies for the renderer: every drawn field, and the arrows in double precision
    std::vector<float> upload_field;
    std::vector<float> upload_u;
    std::vector<float> upload_v;
};

#endif // VIEWER_HPP
