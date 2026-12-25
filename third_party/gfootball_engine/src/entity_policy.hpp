#ifndef _ENTITY_POLICY
#define _ENTITY_POLICY

#include <cstddef>
#include <memory>
#include <string>

namespace entity_policy {
bool Supported();

class EntityPolicy {
 public:
  EntityPolicy(int layers, int hidden, int directions, int buttons);
  ~EntityPolicy();

  bool Load(const std::string& name, const float* values, size_t size);

  size_t WeightsSize() const;
  bool Pack(char* weights);
  bool Finish();
  void Use(const char* weights);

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
}

#endif
