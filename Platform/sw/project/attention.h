#ifndef PLATFORM_SW_PROJECT_ATTENTION_H_
#define PLATFORM_SW_PROJECT_ATTENTION_H_

#include "tflm_ops.h"

#ifndef ATTENTION_FIXED
#define ATTENTION_FIXED 0
#endif
#ifndef ATTENTION_LUT
#define ATTENTION_LUT 0
#endif
#ifndef ATTENTION_TAIL
#define ATTENTION_TAIL 0
#endif

namespace attention {
// Install only for the course runner's single, immutable model.
void install(ProjectOpResolver* resolver);
#if ATTENTION_AUDIT
// Host observer only. The fast paths never consume diagnostic state.
enum Path { Original, Removed, ReduceV, FirstRow, Broadcast, Lookup, CopyWeights };
Path observed(int op);
bool installed();
#endif
}  // namespace attention
#endif
