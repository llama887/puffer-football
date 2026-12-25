#ifndef _ENTITY_TRAINER
#define _ENTITY_TRAINER

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace entity_trainer {
struct Parameter {
  std::string name;
  size_t offset, size;
};

struct Blocks {
  const float* data;
  size_t size;
  const int64_t* taken;
  int count, agents;
  size_t observations, log_probabilities, actions, logprobs, values, rewards,
      terminals, bootstrap_rewards, bootstrap_terminals, bootstrap_values,
      start_hidden, start_cell;
};

struct Epoch {
  float *values, *advantages, *returns;
  float* weight;
  bool* starts;
};

struct Loss {
  float clip, value_clip, value, entropy, past_kl, uniform_kl;
};

struct Adam {
  double rate, beta1, beta2, epsilon;
  double max_norm;
};

constexpr int kStatistics = 11;

class EntityTrainer {
 public:
  EntityTrainer(int layers, int hidden, int directions, int buttons,
                int horizon, int threads);
  ~EntityTrainer();

  static bool Supports(int hidden, int horizon);

  const std::vector<Parameter>& parameters() const;
  size_t size() const;

  int64_t Read(const Blocks& blocks, double gamma, double lambda,
               const float* mean, const Epoch& epoch, double* sums,
               double* squares);

  void Update(const int64_t* segments, int steps, int count, const Loss& loss,
              const Adam& adam, int64_t taken, float* parameters,
              float* averages, float* squares, double* statistics);

  void Gradient(const int64_t* segments, int count, const Loss& loss,
                const float* parameters, float* gradient, double* statistics);

  void Scores(const int64_t* segments, int count, const float* parameters,
              float* scores);

 private:
  struct Network;
  std::unique_ptr<Network> network_;
};
}

#endif
