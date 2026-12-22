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
#ifndef ATTENTION_LAYOUT
#define ATTENTION_LAYOUT 0
#endif
#ifndef ATTENTION_NORM
#define ATTENTION_NORM 0
#endif
#ifndef ATTENTION_EMBED
#define ATTENTION_EMBED 0
#endif
#if ATTENTION_QK && !ATTENTION_LAYOUT
#error "ATTENTION_QK needs the packed attention layout"
#endif
#if ATTENTION_EMBED && !ATTENTION_NORM
#error "ATTENTION_EMBED requires ATTENTION_NORM=1"
#endif
#if ATTENTION_LAYOUT && !ATTENTION_LUT
#error "ATTENTION_LAYOUT requires ATTENTION_LUT=1"
#endif

namespace attention {
// Install only for the course runner's single, immutable model.
void install(ProjectOpResolver* resolver);
#if ATTENTION_AUDIT
// Host observer only. The fast paths never consume diagnostic state.
enum Path { Original, Removed, ReduceV, FirstRow, Broadcast, Lookup, CopyWeights,
            PackedWeights, MixV, MergeHeads, NormStep, NormEnd, BoundedScores };
Path observed(int op);
bool installed();
#endif
}  // namespace attention
#endif
