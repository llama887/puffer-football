// The policy with the entity encoder (gfootball/env/puffer_policy.py,
// FootballPolicy with network='entity' and factored actions), acting for the
// agents of one match on a CPU core.
//
// Env workers act for their own matches with it, and play the frozen side of
// probe episodes.  Through PyTorch a step of 11 rows takes some 2 ms, more
// than the match itself; written out for the CPU's matrix unit (AMX) it takes
// less than a tenth of that.

#ifndef _ENTITY_POLICY
#define _ENTITY_POLICY

#include <cstddef>
#include <memory>
#include <string>

namespace entity_policy {

// Whether this CPU (and operating system) has the matrix unit EntityPolicy
// needs.  Without it, act through PyTorch.
bool Supported();

class EntityPolicy {
 public:
  // The network's sizes: transformer layers, LSTM width, and the scores of its
  // direction and button heads.  The encoder is the default one: width 64, 4
  // heads, feed-forward 128, 24 tokens.
  EntityPolicy(int layers, int hidden, int directions, int buttons);
  ~EntityPolicy();

  // Sets the parameter called `name` in the policy's state_dict; false if the
  // network has no such parameter or it has another size.
  bool Load(const std::string& name, const float* values, size_t size);

  // The loaded parameters prepared for the matrix unit take WeightsSize()
  // bytes.  Pack writes them to `weights` (aligned to 64 bytes) and acts with
  // them from there; other networks of the same sizes, in other processes too,
  // can then Use them.  Finish keeps them inside this network.  Pack and Finish
  // return false if some parameter was not loaded.
  size_t WeightsSize() const;
  bool Pack(char* weights);
  bool Finish();
  void Use(const char* weights);

  // Plays one step for `rows` rows (rows x 364 observations).
  //
  // Clears the memory (rows x hidden each) of rows whose `restart` is set (null:
  // none) and advances it; rows that are all zero keep theirs.  Then draws a
  // direction and a button for every row, each from its own softmax, with two
  // numbers from [0, 1) per row in `uniform`: the action is direction * buttons
  // + button.  Also writes the log-probabilities of every direction and every
  // button (rows x (directions + buttons)), the action's log-probability and
  // the critic's value.  The matrix products are bfloat16 with float32 sums,
  // everything else is float32.
  void Act(const float* observations, int rows, const bool* restart,
           float* hidden, float* cell, const double* uniform, int* actions,
           float* log_probabilities, float* chosen, float* values);

  int hidden() const;
  int directions() const;
  int buttons() const;

 private:
  struct Network;
  std::unique_ptr<Network> network_;
};

}  // namespace entity_policy

#endif
