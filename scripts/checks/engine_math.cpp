#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#include "base/math/bluntmath.hpp"

namespace {
void Need(bool holds, const char* what, double value) {
  if (holds) return;
  std::printf("%s: %.9g\n", what, value);
  std::exit(1);
}

void ArcTangentIsCloseToTheLibrarys() {
  double worst = 0.0;
  for (int i = 0; i < 4000000; i++) {
    const double angle = (i / 2000000.0 - 1.0) * 3.14159265358979;
    const float length = i % 3 ? 1.0f : i % 2 ? 1e-3f : 50.0f;
    const float x = length * std::cos(angle), y = length * std::sin(angle);
    double apart = std::fabs(blunted::ArcTangent(y, x) -
                             std::atan2(double(y), double(x)));
    if (apart > 6.0) apart = std::fabs(apart - 2 * 3.14159265358979);
    worst = std::fmax(worst, apart);
  }
  Need(worst < 4e-7, "ArcTangent is off by", worst);
  Need(blunted::ArcTangent(0.0f, 0.0f) == 0.0f, "ArcTangent(0, 0)",
       blunted::ArcTangent(0.0f, 0.0f));
  for (float y : {0.0f, -0.0f, 1.0f, -1.0f}) {
    for (float x : {1.0f, -1.0f}) {
      Need(std::signbit(blunted::ArcTangent(y, x)) == std::signbit(y),
           "ArcTangent has the wrong sign for", y);
    }
  }
}

__attribute__((noinline)) float ProductThenSum(volatile float* x) {
  return x[0] * x[1] + x[2];
}

void ProductsAreRoundedBeforeTheyAreAdded() {
  volatile float x[3] = {4097.0f / 4096, 4097.0f / 4096, -2049.0f / 2048};
  Need(ProductThenSum(x) == 0.0f, "a fused multiply-add gives",
       ProductThenSum(x));
}
}

int main() {
  ArcTangentIsCloseToTheLibrarys();
  ProductsAreRoundedBeforeTheyAreAdded();
  std::puts("engine math: ok");
}
