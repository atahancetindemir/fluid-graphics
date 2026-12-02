#include "viewer.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>

constexpr float info_overlay_alpha = 0.75f;
constexpr ImU32 colorbar_text_color = IM_COL32(255, 255, 255, 255);
constexpr ImVec4 converged_color(0.45f, 0.85f, 0.45f, 1.0f);
constexpr ImVec4 capped_color(1.0f, 0.65f, 0.25f, 1.0f);
constexpr ImVec4 stalled_color(1.0f, 0.35f, 0.35f, 1.0f);

// Screen layout in pixels: the field and its colour bar centered on the left, and the panel and info
// overlay in a column along the right edge.
constexpr int layout_margin = 12;
constexpr int layout_gap = 10;
constexpr int colorbar_width = 90;
constexpr int colorbar_bar_width = 20;
constexpr int colorbar_slices = 64;
constexpr int colorbar_ticks = 5;
constexpr int ui_column_width = 240;
constexpr float ui_label_width = 110.0f;

// Renders a combo straight off an option table. Returns true when the selection changed.
template <typename Option, size_t N>
static bool option_combo(const char* label, int& index, const Option (&options)[N]) {
    bool changed = false;
    if (ImGui::BeginCombo(label, options[index].label)) {
        for (int i = 0; i < (int)N; ++i) {
            const bool selected = (index == i);
            if (ImGui::Selectable(options[i].label, selected)) {
                index = i;
                changed = true;
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    return changed;
}

// Field and colour bar centered left of the UI column, at the largest whole number of pixels per cell
static FieldRect layout_field(const ImVec2& display, const int width, const int height) {
    const int region_width = (int)display.x - 2 * layout_margin - layout_gap - ui_column_width;
    const int region_height = (int)display.y - 2 * layout_margin;
    const int scale = std::max(1, std::min((region_width - layout_gap - colorbar_width) / width, region_height / height));
    const int block_width = scale * width + layout_gap + colorbar_width;
    return { layout_margin + (region_width - block_width) / 2, layout_margin + (region_height - scale * height) / 2,
             scale * width, scale * height };
}

// SliderFloat for a value of the solver's floating-point type
static bool slider_real(const char* label, real* value, real min, real max, const char* format, ImGuiSliderFlags flags) {
    constexpr ImGuiDataType type = sizeof(real) == sizeof(double) ? ImGuiDataType_Double : ImGuiDataType_Float;
    return ImGui::SliderScalar(label, type, value, &min, &max, format, flags);
}

// The renderer takes floats: a float field passes through, a double field is copied into buffer
[[maybe_unused]] static const float* as_floats(const float* data, size_t, std::vector<float>&) {
    return data;
}

[[maybe_unused]] static const float* as_floats(const double* data, size_t count, std::vector<float>& buffer) {
    buffer.resize(count);
    for (size_t k = 0; k < count; k++) buffer[k] = (float)data[k];
    return buffer.data();
}

// Float copy of a field for the renderer with each solid cell set to the mean of its fluid neighbours.
// Texture filtering blends neighbouring cells, and the values inside solids are not part of the flow.
static const float* with_solids_filled(const FluidContext* ctx, const real* data, std::vector<float>& buffer) {
    buffer.resize(ctx->num_cells);
    for (size_t k = 0; k < ctx->num_cells; k++) buffer[k] = (float)data[k];
    for (size_t i = 0; i < ctx->x; i++) {
        for (size_t j = 0; j < ctx->y; j++) {
            if (!ctx->solid[i * ctx->y + j])
                continue;

            double sum = 0.0;
            int count = 0;
            for (size_t ni = (i > 0 ? i - 1 : i); ni <= i + 1 && ni < ctx->x; ni++) {
                for (size_t nj = (j > 0 ? j - 1 : j); nj <= j + 1 && nj < ctx->y; nj++) {
                    if (ctx->solid[ni * ctx->y + nj])
                        continue;
                    sum += data[ni * ctx->y + nj];
                    count++;
                }
            }
            if (count > 0)
                buffer[i * ctx->y + j] = (float)(sum / count);
        }
    }
    return buffer.data();
}

// Colour of a solve status in the info overlay
static ImVec4 status_color(const SolveStatus status) {
    return status == SOLVE_CONVERGED ? converged_color
         : status == SOLVE_CAPPED    ? capped_color
                                     : stalled_color;
}

// Same polynomial as turbo() in assets/shaders/field.frag
static ImU32 turbo_color(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    const float value2 = value * value;
    const float value3 = value2 * value;
    const float value4 = value3 * value;
    const float value5 = value4 * value;

    const float r = 0.13572138f + 4.61539260f * value - 42.66032258f * value2 + 132.13108234f * value3 - 152.94239396f * value4 + 59.28637943f * value5;
    const float g = 0.09140261f + 2.19418839f * value + 4.84296658f * value2 - 14.18503333f * value3 + 4.27729857f * value4 + 2.82956604f * value5;
    const float b = 0.10667330f + 12.64194608f * value - 60.58204836f * value2 + 110.36276771f * value3 - 89.90310912f * value4 + 27.34824973f * value5;
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, 1.0f));
}

// Vertical colour bar right of the field: title on top, max at the top of the bar, min at the bottom
static void draw_colorbar(const FieldRect& field, const float range_min, const float range_max, const char* title) {
    ImDrawList* draw_list = ImGui::GetBackgroundDrawList();
    const float font_size = ImGui::GetFontSize();
    const float left = (float)(field.x + field.width + layout_gap);
    const float right = left + (float)colorbar_bar_width;
    const float top = (float)field.y + font_size + 10.0f;
    const float bottom = (float)(field.y + field.height);

    draw_list->AddText(ImVec2(left, (float)field.y), colorbar_text_color, title);

    const float slice_height = (bottom - top) / (float)colorbar_slices;
    for (int s = 0; s < colorbar_slices; ++s) {
        const float y0 = top + (float)s * slice_height;
        const ImU32 upper = turbo_color(1.0f - (float)s / (float)colorbar_slices);
        const ImU32 lower = turbo_color(1.0f - (float)(s + 1) / (float)colorbar_slices);
        draw_list->AddRectFilledMultiColor(ImVec2(left, y0), ImVec2(right, y0 + slice_height), upper, upper, lower, lower);
    }

    for (int t = 0; t < colorbar_ticks; ++t) {
        const float fraction = (float)t / (float)(colorbar_ticks - 1);
        const float y = top + fraction * (bottom - top);
        char label[16];
        snprintf(label, sizeof(label), "%.3g", range_max - fraction * (range_max - range_min));
        draw_list->AddText(ImVec2(right + 6.0f, y - 0.5f * font_size), colorbar_text_color, label);
    }
}

Viewer::Viewer(Renderer& renderer, const RunConfig& config) : renderer(renderer), run_config(config) {
    // The headless mode can run benchmark tolerances with other schemes
    if (run_mode_options[run_config.run_mode_index].mode == RUN_BENCHMARK)
        use_benchmark_schemes(run_config);
}

void Viewer::attach(const Simulation& sim) {
    if (load_view_defaults) {
        // Visualization defaults, with the scenario's arrows
        const ViewerControls defaults{};
        controls.mode = defaults.mode;
        controls.substeps_per_frame = defaults.substeps_per_frame;
        controls.arrow_spacing = sim.setup.arrow_spacing;
        controls.arrow_scale = sim.setup.arrow_scale;
        controls.physics_changed = false;

        velocity_magnitudes.assign((size_t)sim.ctx->num_cells, 0.0f);
        u_centered.assign((size_t)sim.ctx->num_cells, 0.0f);
        v_centered.assign((size_t)sim.ctx->num_cells, 0.0f);
        load_view_defaults = false;
    }
    controls.changed_mid_run = false;
    renderer.update_solids(sim.ctx->solid, (int)sim.ctx->x, (int)sim.ctx->y);
}

ViewerRequest Viewer::frame(Simulation& sim) {
    renderer.begin_ui();
    // Esc quits unless a widget is using the keyboard
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !ImGui::GetIO().WantCaptureKeyboard)
        renderer.close();

    draw_info_overlay(sim);
    const ViewerRequest request = draw_controls(sim);
    present(sim);
    return request;
}

const RunConfig& Viewer::config() const {
    return run_config;
}

int Viewer::substeps_per_frame() const {
    return controls.substeps_per_frame;
}

void Viewer::draw_info_overlay(const Simulation& sim) {
    const FluidContext* ctx = sim.ctx;
    const ImGuiIO& io = ImGui::GetIO();
    // Pinned to the bottom-right corner at the column width; the height fits the contents.
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - layout_margin, io.DisplaySize.y - layout_margin),
                            ImGuiCond_Always, ImVec2(1.0f, 1.0f));
    ImGui::SetNextWindowSize(ImVec2((float)ui_column_width, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(info_overlay_alpha);
    ImGui::Begin("Info", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoInputs |
                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing);

    // Monospaced font: padded labels line up the values
    if (run_mode_options[run_config.run_mode_index].mode == RUN_BENCHMARK)
        ImGui::Text("%-10s Benchmark", "Mode");
    else if (controls.changed_mid_run)
        ImGui::Text("%-10s Interactive, modified", "Mode");
    else if (controls.physics_changed)
        ImGui::Text("%-10s Interactive, custom", "Mode");
    else
        ImGui::Text("%-10s Interactive, preset", "Mode");
    ImGui::Text("%-10s %d x %d", "Grid", (int)ctx->x, (int)ctx->y);
    ImGui::Text("%-10s %.2f", "Re", fluid_reynolds(ctx, sim.params));
    ImGui::Text("%-10s %.2e", "Viscosity", ctx->visc);
    ImGui::Text("%-10s %.4f", "dt", ctx->dt);
    ImGui::Text("%-10s max %.2f  mean %.2f", "Courant", ctx->courant_max, ctx->courant_mean);
    ImGui::Text("%-10s %llu", "Step", (unsigned long long)ctx->step);
    ImGui::Text("%-10s %.3f s", "Time", ctx->time);
    ImGui::Text("%-10s %.1f (%.2f ms/frame)", "FPS", io.Framerate, 1000.0f / io.Framerate);
    ImGui::Text("%-10s %d", "Threads", thread_count());
    ImGui::Text("%-10s %s", "Precision", precision_name());
    ImGui::Separator();

    ImGui::Text("%-10s %s", "Advection", advection_options[run_config.advection_index].label);
    const SolverOption& solver = solver_options[run_config.solver_index];
    if (solver.uses_preconditioner)
        ImGui::Text("%-10s %s (%s)", "p solve", solver.label, precond_options[run_config.preconditioner_index].label);
    else
        ImGui::Text("%-10s %s", "p solve", solver.label);

    if (ctx->step == 0) {
        ImGui::TextDisabled("%-10s %s", "Iter", "no solve yet");
        ImGui::End();
        return;
    }

    const SolveStats& stats = ctx->stats;
    // Fixed width keeps the status in place
    const int iter_width = 2 * snprintf(nullptr, 0, "%d", (int)ctx->tol.max_iter) + 1;
    char iter_text[32];
    snprintf(iter_text, sizeof(iter_text), "%d/%d", (int)stats.iterations, (int)ctx->tol.max_iter);
    ImGui::Text("%-10s %-*s", "Iter", iter_width, iter_text);
    ImGui::SameLine();
    ImGui::TextColored(status_color(stats.status), "%-9s", fluid_solve_status_name(stats.status));
    if (solver.uses_preconditioner)
        ImGui::TextDisabled("%-10s %d", "Restarts", (int)stats.replacements);

    ImGui::Text("%-10s %.2e", "dp", stats.delta_p);

    // Relative to the largest right-hand side term, the residual does not depend on dt or dx.
    if (stats.rhs > 0.0f) {
        ImGui::Text("%-10s %.2e / %.2e", "Residual", stats.residual / stats.rhs, ctx->tol.rtol);
        ImGui::Text("%-10s %.2e", "Initial", stats.initial_residual / stats.rhs);
    } else {
        ImGui::Text("%-10s %.2e abs", "Residual", stats.residual);
        ImGui::Text("%-10s %.2e abs", "Initial", stats.initial_residual);
    }

    ImGui::Text("%-10s %.2f ms", "Solve", stats.solve_ms);

    const DiffusionStats& diffusion = ctx->diffusion_stats;
    snprintf(iter_text, sizeof(iter_text), "%d/%d", (int)diffusion.iterations, (int)ctx->diffusion_tol.max_iter);
    ImGui::Text("%-10s %-*s", "Diffusion", iter_width, iter_text);
    ImGui::SameLine();
    ImGui::TextColored(status_color(diffusion.status), "%-9s", fluid_solve_status_name(diffusion.status));

    ImGui::Text("%-10s rms %.2e", "Continuity", ctx->continuity_rms);
    ImGui::Text("%-10s max %.2e", "", ctx->continuity_max);

    if (sim.scenario.measure_error != nullptr) {
        ImGui::Text("%-10s rms %.2e", "Exact err", ctx->exact_error_rms);
        ImGui::Text("%-10s max %.2e", "", ctx->exact_error_max);
    }

    // Coefficients on the scenario's reference length and velocity
    if (sim.setup.reports_forces) {
        const real q = 0.5f * ctx->dens * sim.params.inlet_velocity * sim.params.inlet_velocity * sim.params.length_scale;
        ImGui::Text("%-10s Cd %.3f  Cl %+.3f", "Forces", ctx->force_x / q, ctx->force_y / q);
    }

    // Net outflow per side as % of total inflow
    const MassBalance& mass = ctx->mass;
    if (mass.inflow > 0.0f) {
        ImGui::Text("%-10s imbalance %+.2e", "Mass", (mass.inflow - mass.outflow) / mass.inflow);
        ImGui::Text("%-10s L %+4.0f%%  R %+4.0f%%", "Net out",
                    100.0f * mass.left / mass.inflow, 100.0f * mass.right / mass.inflow);
        ImGui::Text("%-10s B %+4.0f%%  T %+4.0f%%", "",
                    100.0f * mass.bottom / mass.inflow, 100.0f * mass.top / mass.inflow);
    } else {
        ImGui::Text("%-10s closed", "Mass");
    }

    ImGui::End();
}

ViewerRequest Viewer::draw_controls(Simulation& sim) {
    FluidContext* ctx = sim.ctx;
    ViewerRequest request = ViewerRequest::NONE;

    // Pinned to the top-right corner at the column width; the height fits the contents.
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - layout_margin, (float)layout_margin), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2((float)ui_column_width, 0.0f), ImGuiCond_Always);
    ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove);
    // Widgets fill the width left of a fixed label column
    ImGui::PushItemWidth(-ui_label_width);

    if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
        int mode = (int)controls.mode;
        ImGui::RadioButton("Smoke", &mode, (int)ViewMode::SMOKE);
        ImGui::RadioButton("Pressure", &mode, (int)ViewMode::PRESSURE);
        ImGui::RadioButton("Velocity Mag", &mode, (int)ViewMode::VELOCITY_MAGNITUDE);
        ImGui::RadioButton("Vectors Only", &mode, (int)ViewMode::VECTORS);
        ImGui::RadioButton("Field + Vectors", &mode, (int)ViewMode::FIELD_AND_VECTORS);
        controls.mode = (ViewMode)mode;

        const bool vectors_shown = (controls.mode == ViewMode::VECTORS ||
                                    controls.mode == ViewMode::FIELD_AND_VECTORS);
        ImGui::BeginDisabled(!vectors_shown);
        ImGui::SliderInt("Arrow Spacing", &controls.arrow_spacing, 8, 64, "%d px", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Arrow Scale", &controls.arrow_scale, 0.25f, 4.0f, "%.2f",
                           ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        ImGui::SliderInt("Substeps/Frame", &controls.substeps_per_frame, 1, 50, "%d", ImGuiSliderFlags_AlwaysClamp);
    }

    if (ImGui::CollapsingHeader("Scenario##header", ImGuiTreeNodeFlags_DefaultOpen)) {
        // The scenario is held as a domain type rather than a menu index, because the
        // setup table and the solver API read it.
        int scenario_index = 0;
        for (int i = 0; i < IM_ARRAYSIZE(scenario_options); ++i) {
            if (scenario_options[i].type == run_config.scenario_type)
                scenario_index = i;
        }
        if (option_combo("Scenario", scenario_index, scenario_options)) {
            run_config.scenario_type = scenario_options[scenario_index].type;
            request = ViewerRequest::RELOAD;
        }
        if (option_combo("Mode", run_config.run_mode_index, run_mode_options)) {
            if (run_mode_options[run_config.run_mode_index].mode == RUN_BENCHMARK) {
                use_benchmark_schemes(run_config);
                controls.auto_omega = true;
            }
            request = ViewerRequest::RELOAD;
        }
    }

    const bool benchmark = run_mode_options[run_config.run_mode_index].mode == RUN_BENCHMARK;
    bool solver_edit = false;
    bool physics_edit = false;

    if (ImGui::CollapsingHeader("Solver", ImGuiTreeNodeFlags_DefaultOpen)) {
        // Benchmark runs keep the reference schemes
        ImGui::BeginDisabled(benchmark);
        if (option_combo("Advection", run_config.advection_index, advection_options)) {
            ctx->advection = advection_options[run_config.advection_index].scheme;
            solver_edit = true;
        }

        if (option_combo("Pressure Solver", run_config.solver_index, solver_options)) {
            ctx->pressure_solver = solver_options[run_config.solver_index].solve;
            solver_edit = true;
        }
        ImGui::EndDisabled();

        // Read after the combo, so a solver picked this frame already sets what is enabled below.
        const SolverOption& solver = solver_options[run_config.solver_index];
        ImGui::BeginDisabled(!solver.uses_preconditioner || benchmark);
        if (option_combo("Preconditioner", run_config.preconditioner_index, precond_options)) {
            fluid_set_preconditioner(ctx, precond_options[run_config.preconditioner_index].type);
            solver_edit = true;
        }
        ImGui::EndDisabled();

        ImGui::BeginDisabled(!solver.uses_omega || benchmark);
        if (ImGui::Checkbox("Auto Omega", &controls.auto_omega)) {
            if (controls.auto_omega)
                ctx->omega = fluid_optimal_omega(ctx);
            solver_edit = true;
        }
        if (controls.auto_omega) {
            const real formula = fluid_formula_omega(ctx);
            const bool capped = formula > ctx->omega;
            ImGui::Text("Omega: %.4f (auto%s)", ctx->omega, capped ? ", capped" : "");
            if (capped && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("Formula %.4f", formula);
        } else
            solver_edit |= slider_real("Omega", &ctx->omega, 1.0f, 1.99f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        if (!solver.uses_omega)
            ImGui::TextDisabled("%s does not use omega.", solver.label);
    }

    if (ImGui::CollapsingHeader("Parameters", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::BeginDisabled(benchmark);
        physics_edit |= slider_real("Inlet Velocity", &sim.params.inlet_velocity, 0.0f, 5.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        physics_edit |= slider_real("Reynolds", &sim.params.reynolds, sim.setup.reynolds_min, sim.setup.reynolds_max, "%.0f",
                                           ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        physics_edit |= slider_real("dt", &ctx->dt, 0.001f, 0.05f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
    }

    // The viscosity follows the Reynolds number and the inlet velocity
    if (physics_edit)
        fluid_set_reynolds(ctx, sim.params);

    if (solver_edit || physics_edit)
        controls.changed_mid_run = true;
    controls.physics_changed |= physics_edit;

    ImGui::Separator();
    // Restart keeps the edited parameters, Load Defaults takes them from the setup table
    if (ImGui::Button("Restart") && request == ViewerRequest::NONE)
        request = ViewerRequest::RESTART;
    ImGui::SameLine();
    if (ImGui::Button("Load Defaults"))
        request = ViewerRequest::RELOAD;

    ImGui::PopItemWidth();
    ImGui::End();

    if (request == ViewerRequest::RELOAD)
        load_view_defaults = true;
    return request;
}

void Viewer::present(const Simulation& sim) {
    const FluidContext* ctx = sim.ctx;
    const int width = (int)ctx->x;
    const int height = (int)ctx->y;
    const FieldRect field = layout_field(ImGui::GetIO().DisplaySize, width, height);

    float range_min = 0.0f;
    float range_max = 1.0f;
    const char* quantity = nullptr;
    switch (controls.mode) {
        case ViewMode::SMOKE:
            quantity = "Smoke";
            renderer.update_field(with_solids_filled(ctx, ctx->smoke, upload_field), width, height, range_min, range_max);
            break;
        case ViewMode::PRESSURE: {
            quantity = "p [Pa]";
            // The setup's range is in units of the dynamic pressure scale, density * U^2
            const float pressure_scale = ctx->dens * sim.params.inlet_velocity * sim.params.inlet_velocity;
            range_min = sim.setup.pressure_min * pressure_scale;
            range_max = sim.setup.pressure_max * pressure_scale;
            renderer.update_field(with_solids_filled(ctx, ctx->p, upload_field), width, height, range_min, range_max);
            break;
        }
        case ViewMode::VELOCITY_MAGNITUDE:
        case ViewMode::FIELD_AND_VECTORS:
            quantity = "|u| [m/s]";
            range_max = sim.setup.velocity_max * sim.params.inlet_velocity;
            fluid_velocity_magnitude(ctx, velocity_magnitudes.data());
            renderer.update_field(with_solids_filled(ctx, velocity_magnitudes.data(), upload_field), width, height, range_min, range_max);
            break;
        case ViewMode::VECTORS:
            break;
    }
    if (quantity != nullptr)
        draw_colorbar(field, range_min, range_max, quantity);

    if (controls.mode == ViewMode::VECTORS || controls.mode == ViewMode::FIELD_AND_VECTORS) {
        fluid_velocity_centered(ctx, u_centered.data(), v_centered.data());
        // Wall cells hold mirrored ghost velocities
        for (size_t k = 0; k < ctx->num_cells; ++k) {
            if (ctx->solid[k]) {
                u_centered[k] = 0.0f;
                v_centered[k] = 0.0f;
            }
        }

        const int cell_pixels = std::max(1, field.width / width);
        const int stride = std::max(1, (controls.arrow_spacing + cell_pixels / 2) / cell_pixels);
        const float reference_speed = sim.setup.velocity_max * sim.params.inlet_velocity;
        renderer.update_arrows(as_floats(u_centered.data(), ctx->num_cells, upload_u),
                               as_floats(v_centered.data(), ctx->num_cells, upload_v), width, height, stride,
                               reference_speed, controls.arrow_scale * (float)stride);
    }

    renderer.draw(controls.mode, field);
}
