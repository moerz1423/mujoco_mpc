// Headless planner benchmark for the A7 course project (not part of upstream
// MJPC). Based on testspeed.cc: runs one task with one planner in synchronous
// mode (the simulation waits while the planner runs), overrides planner
// settings from the command line, and logs the cost of every simulation step
// to a CSV file.
//
// Example:
//   planner_benchmark --task=Cartpole --planner=sampling --horizon=1.0 \
//       --samples=32 --seed=0 --duration=10 --out=run.csv

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/random/random.h>
#include <absl/strings/ascii.h>
#include <mujoco/mujoco.h>

#include "mjpc/agent.h"
#include "mjpc/task.h"
#include "mjpc/tasks/tasks.h"
#include "mjpc/threadpool.h"
#include "mjpc/utilities.h"

ABSL_FLAG(std::string, task, "Cartpole", "Task name, as shown in the GUI.");
ABSL_FLAG(std::string, planner, "",
          "Planner: sampling, gradient, ilqg, or an index into the planner "
          "list. Empty keeps the task's default planner.");
ABSL_FLAG(double, horizon, -1,
          "Planning horizon in seconds (agent_horizon). <= 0 keeps the "
          "task's default.");
ABSL_FLAG(int, samples, -1,
          "Number of sampled trajectories for the sampling planner "
          "(sampling_trajectories, max 128). <= 0 keeps the task's default.");
ABSL_FLAG(int, seed, 0,
          "Random seed for the sampling planner and the initial-state noise.");
ABSL_FLAG(double, init_noise, 0,
          "Std. dev. of Gaussian noise added to the initial joint velocities "
          "(0 = start exactly from the task's initial state).");
ABSL_FLAG(int, threads, 4, "Number of planner threads.");
ABSL_FLAG(int, steps_per_plan, 4,
          "Physics steps between two planning iterations.");
ABSL_FLAG(double, duration, 10, "Simulated time in seconds.");
ABSL_FLAG(std::string, out, "", "CSV output path (empty: no CSV).");

namespace {

mjpc::Task* g_task = nullptr;
void ResidualCallback(const mjModel* model, mjData* data, int stage) {
  if (stage == mjSTAGE_ACC) g_task->Residual(model, data, data->sensordata);
}

// Planner names in the order of mjpc/planners/include.cc.
const std::vector<std::string> kPlanners = {
    "sampling", "gradient", "ilqg", "ilqs",
    "robust_sampling", "cross_entropy", "sample_gradient"};

int PlannerIndex(const std::string& name) {
  std::string lower = absl::AsciiStrToLower(name);
  for (int i = 0; i < static_cast<int>(kPlanners.size()); i++) {
    if (lower == kPlanners[i] || lower == std::to_string(i)) return i;
  }
  return -1;
}

// Loads the task XML and sets (or adds) <numeric> fields before compiling.
// MJPC reads all planner settings from these fields at initialization.
mjModel* LoadModelWithOverrides(
    const std::string& xml_path,
    const std::vector<std::pair<std::string, double>>& overrides,
    std::string* error) {
  char err[1024] = "";
  mjSpec* spec = mj_parseXML(xml_path.c_str(), nullptr, err, sizeof(err));
  if (!spec) {
    *error = err;
    return nullptr;
  }
  for (const auto& [name, value] : overrides) {
    mjsNumeric* numeric = nullptr;
    for (mjsElement* el = mjs_firstElement(spec, mjOBJ_NUMERIC); el;
         el = mjs_nextElement(spec, el)) {
      mjsNumeric* candidate = mjs_asNumeric(el);
      if (candidate && name == mjs_getString(candidate->name)) {
        numeric = candidate;
        break;
      }
    }
    if (!numeric) {
      numeric = mjs_addNumeric(spec);
      mjs_setString(numeric->name, name.c_str());
    }
    mjs_setDouble(numeric->data, &value, 1);
  }
  mjModel* model = mj_compile(spec, nullptr);
  if (!model) *error = mjs_getError(spec);
  mj_deleteSpec(spec);
  return model;
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  const std::string task_name = absl::GetFlag(FLAGS_task);
  const std::string planner_flag = absl::GetFlag(FLAGS_planner);
  const double horizon = absl::GetFlag(FLAGS_horizon);
  const int samples = absl::GetFlag(FLAGS_samples);
  const int seed = absl::GetFlag(FLAGS_seed);
  const double init_noise = absl::GetFlag(FLAGS_init_noise);
  const int threads = absl::GetFlag(FLAGS_threads);
  const int steps_per_plan = absl::GetFlag(FLAGS_steps_per_plan);
  const double duration = absl::GetFlag(FLAGS_duration);
  const std::string out_path = absl::GetFlag(FLAGS_out);

  if (mjVERSION_HEADER != mj_version()) {
    mju_error("Headers and library have different versions");
  }

  // ----- find task ----- //
  mjpc::Agent agent;
  agent.SetTaskList(mjpc::GetTasks());
  agent.gui_task_id = agent.GetTaskIdByName(task_name);
  if (agent.gui_task_id == -1) {
    std::cerr << "Unknown --task '" << task_name << "'. Valid values:\n"
              << agent.GetTaskNames();
    return 1;
  }
  std::string xml_path;
  for (const auto& task : mjpc::GetTasks()) {
    if (task->Name() == task_name) xml_path = task->XmlPath();
  }

  // ----- collect overrides ----- //
  std::vector<std::pair<std::string, double>> overrides;
  if (!planner_flag.empty()) {
    int index = PlannerIndex(planner_flag);
    if (index < 0) {
      std::cerr << "Unknown --planner '" << planner_flag << "'\n";
      return 1;
    }
    overrides.emplace_back("agent_planner", index);
  }
  if (horizon > 0) overrides.emplace_back("agent_horizon", horizon);
  if (samples > 0) {
    if (samples > mjpc::kMaxTrajectory) {
      std::cerr << "--samples must be <= " << mjpc::kMaxTrajectory << "\n";
      return 1;
    }
    overrides.emplace_back("sampling_trajectories", samples);
  }
  overrides.emplace_back("sampling_seed", seed);

  std::string error;
  mjModel* model_ptr = LoadModelWithOverrides(xml_path, overrides, &error);
  if (!model_ptr) {
    std::cerr << "Failed to load " << xml_path << ": " << error << "\n";
    return 1;
  }
  agent.OverrideModel({model_ptr, mj_deleteModel});
  mjpc::Agent::LoadModelResult load = agent.LoadModel();
  mjModel* model = load.model.get();
  if (!model) {
    std::cerr << load.error << "\n";
    return 1;
  }
  mjData* data = mj_makeData(model);

  // ----- initial state ----- //
  int home_id = mj_name2id(model, mjOBJ_KEY, "home");
  if (home_id >= 0) mj_resetDataKeyframe(model, data, home_id);
  if (init_noise > 0) {
    std::seed_seq seq{static_cast<std::uint32_t>(seed), 0x5eedu};
    std::mt19937_64 gen(seq);
    for (int i = 0; i < model->nv; i++) {
      data->qvel[i] += absl::Gaussian<double>(gen, 0.0, init_noise);
    }
  }
  mj_forward(model, data);

  // ----- agent ----- //
  agent.estimator_enabled = false;
  agent.Initialize(model);
  agent.Allocate();
  agent.Reset(data->ctrl);
  agent.plan_enabled = true;
  g_task = agent.ActiveTask();
  mjcb_sensor = &ResidualCallback;
  mjpc::ThreadPool pool(threads);

  const int planner_index =
      static_cast<int>(mjpc::GetNumberOrDefault(0, model, "agent_planner"));
  const std::string planner_name =
      planner_index < static_cast<int>(kPlanners.size())
          ? kPlanners[planner_index] : std::to_string(planner_index);
  const double used_horizon = agent.Horizon();
  const int used_samples = static_cast<int>(
      mjpc::GetNumberOrDefault(10, model, "sampling_trajectories"));

  // ----- run ----- //
  std::ostringstream rows;
  rows << std::setprecision(9);
  const int total_steps = std::ceil(duration / model->opt.timestep);
  double total_cost = 0, total_plan_time = 0, max_plan_time = 0;
  int plan_count = 0;
  auto run_start = std::chrono::steady_clock::now();
  for (int i = 0; i < total_steps; i++) {
    agent.ActiveTask()->Transition(model, data);
    agent.state.Set(model, data);
    agent.ActivePlanner().ActionFromPolicy(data->ctrl,
                                           agent.state.state().data(),
                                           agent.state.time(),
                                           /*use_previous=*/false);
    mj_step(model, data);
    double cost = agent.ActiveTask()->CostValue(data->sensordata);
    total_cost += cost;

    double plan_ms = -1;
    if (i % steps_per_plan == 0) {
      auto plan_start = std::chrono::steady_clock::now();
      agent.PlanIteration(&pool);
      plan_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - plan_start).count();
      total_plan_time += plan_ms;
      max_plan_time = std::max(max_plan_time, plan_ms);
      plan_count++;
    }
    rows << i << "," << data->time << "," << cost << ",";
    if (plan_ms >= 0) rows << plan_ms;
    rows << "\n";
  }
  double wall_s = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - run_start).count();
  double mean_cost = total_cost / total_steps;
  double mean_plan_ms = plan_count ? total_plan_time / plan_count : 0;

  // ----- output ----- //
  if (!out_path.empty()) {
    std::ofstream csv(out_path);
    if (!csv) {
      std::cerr << "Cannot write " << out_path << "\n";
      return 1;
    }
    csv << "# task=" << task_name << "\n"
        << "# planner=" << planner_name << "\n"
        << "# horizon=" << used_horizon << "\n"
        << "# samples=" << used_samples << "\n"
        << "# seed=" << seed << "\n"
        << "# init_noise=" << init_noise << "\n"
        << "# threads=" << threads << "\n"
        << "# steps_per_plan=" << steps_per_plan << "\n"
        << "# duration=" << duration << "\n"
        << "# timestep=" << model->opt.timestep << "\n"
        << "# mujoco_version=" << mj_versionString() << "\n"
        << "# mean_cost=" << std::setprecision(9) << mean_cost << "\n"
        << "# mean_plan_ms=" << mean_plan_ms << "\n"
        << "# wall_s=" << wall_s << "\n"
        << "step,time,cost,plan_ms\n"
        << rows.str();
  }
  // One summary line in JSON for scripts.
  std::cout << std::setprecision(9) << "{\"task\": \"" << task_name
            << "\", \"planner\": \"" << planner_name
            << "\", \"horizon\": " << used_horizon
            << ", \"samples\": " << used_samples << ", \"seed\": " << seed
            << ", \"mean_cost\": " << mean_cost
            << ", \"mean_plan_ms\": " << mean_plan_ms
            << ", \"max_plan_ms\": " << max_plan_time
            << ", \"wall_s\": " << wall_s << "}\n";

  mj_deleteData(data);
  mjcb_sensor = nullptr;
  return 0;
}
