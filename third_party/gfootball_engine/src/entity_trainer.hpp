// PPO on the entity policy (gfootball/env/puffer_policy.py, FootballPolicy
// with network='entity' and factored actions), written out for CPU cores with
// a matrix unit (AMX): the encoder, the LSTM over whole segments, the heads,
// the loss of PpoUpdate (gfootball/examples/train_puffer.py), all their
// gradients, and Adam.  The counterpart of ppo_kernels.py for training
// without a GPU; through PyTorch the same takes some fifty times as long.

#ifndef _ENTITY_TRAINER
#define _ENTITY_TRAINER

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace entity_trainer {

// Where the trainer keeps a parameter of the policy's state_dict among its
// flat arrays of numbers.
struct Parameter {
  std::string name;
  size_t offset, size;
};

// An epoch of training segments in the matches' blocks (match_actors.py):
// segment i is agent i % agents of block taken[i / agents].  The offsets are
// those of the fields within a block, in numbers.
struct Blocks {
  const float* data;
  size_t size;
  const int64_t* taken;
  int count, agents;
  size_t observations, log_probabilities, actions, logprobs, values, rewards,
      terminals, bootstrap_rewards, bootstrap_terminals, bootstrap_values,
      start_hidden, start_cell;
};

// What Read makes of them, (segments, horizon) each.
struct Epoch {
  float *values, *advantages, *returns;
  float* weight;   // 1 for steps the learner played, else 0
  bool* starts;    // steps whose memory starts from zero
};

// The coefficients of PpoUpdate's loss.
struct Loss {
  float clip, value_clip, value, entropy, past_kl, uniform_kl;
};

struct Adam {
  double rate, beta1, beta2, epsilon;
  double max_norm;  // the gradient is clipped to this first
};

constexpr int kStatistics = 11;  // PpoUpdate.LOSS_NAMES

class EntityTrainer {
 public:
  // The network's sizes as for EntityPolicy, the length of a segment and the
  // number of threads that work on an update.
  EntityTrainer(int layers, int hidden, int directions, int buttons,
                int horizon, int threads);
  ~EntityTrainer();

  // Whether the trainer can work with these sizes, and on this CPU.
  static bool Supports(int hidden, int horizon);

  const std::vector<Parameter>& parameters() const;
  // The length of the flat arrays: more than the parameters', which start on
  // cache lines.
  size_t size() const;

  // Prepares an epoch: generalized advantages, the steps that count and those
  // that start from zero memory.  Adds up the played observations less `mean`,
  // and their squares, by feature; returns how many there were.  The blocks
  // must stay until the last Update or Scores.
  int64_t Read(const Blocks& blocks, double gamma, double lambda,
               const float* mean, const Epoch& epoch, double* sums,
               double* squares);

  // Takes `steps` optimizer steps, each on `count` of the segments, and adds
  // up their loss statistics.  `taken` counts the steps Adam took before.
  void Update(const int64_t* segments, int steps, int count, const Loss& loss,
              const Adam& adam, int64_t taken, float* parameters,
              float* averages, float* squares, double* statistics);

  // The gradient of one such step, before clipping, and its statistics.
  void Gradient(const int64_t* segments, int count, const Loss& loss,
                const float* parameters, float* gradient, double* statistics);

  // The scores of every choice and, last, the value for every step of some
  // segments: (count, horizon, choices + 1).
  void Scores(const int64_t* segments, int count, const float* parameters,
              float* scores);

 private:
  struct Network;
  std::unique_ptr<Network> network_;
};

}  // namespace entity_trainer

#endif
